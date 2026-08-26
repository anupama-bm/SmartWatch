"""
modules/email_notification_service.py

Phase 1 — Email Alert Notification Module for SmartWatch AI Surveillance.

Sends a Gmail SMTP email (with screenshot + video clip attached) whenever
a violence incident is confirmed. Designed to be called with the incident
dict shape produced by evidence_manager.py's metadata.json / 
incident_manager.py's create_incident() / get_incident():

    {
        "incident_id": "event_004",
        "camera_id": "cam_dfcc25d3",
        "prediction": "Violence",
        "confidence_score": 0.93,
        "timestamp": 1731657600.0,            # unix epoch (float)
        "severity": "HIGH",                    # always present - db.create_incident() auto-derives it
        "evidence": {
            "screenshot_path": "events/event_004/screenshot.jpg",
            "video_clip_path": "events/event_004/violence_clip.mp4",
        },
    }

This is exactly the shape returned by IncidentManager.get_incident(incident_id)
/ Database.get_full_incident(incident_id) in your real modules/database.py.
(Flat top-level screenshot_path/video_path keys are also accepted as a
fallback, in case you ever call this with evidence_manager.py's raw
metadata.json dict instead.)

This module does NOT modify notifier.py, incident_manager.py, or
evidence_manager.py. It's a standalone, importable service — wire it in
by calling EmailNotificationService().send_violence_alert(incident) from
wherever your pipeline confirms a violence incident (e.g. right after
evidence_manager.trigger() / incident_manager.create_incident() in your
orchestrator — see the integration note at the bottom of this file).

Config (reuses existing core/config.py conventions and .env vars):
    notifications.email.enabled           <- also settable via config.yaml
    notifications.email.sender            <- SMTP_SENDER env var
    notifications.email.password          <- SMTP_PASSWORD env var (Gmail App Password)
    notifications.email.recipient         <- SMTP_RECIPIENT env var
    notifications.email.smtp_host         <- optional, defaults to smtp.gmail.com
    notifications.email.smtp_port         <- optional, defaults to 587
    notifications.email.max_attachment_mb <- optional, defaults to 20 (Gmail hard cap is 25MB total)
"""

from __future__ import annotations

import logging
import mimetypes
import os
import smtplib
import time
from datetime import datetime
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email import encoders
from pathlib import Path
from typing import Optional

logger = logging.getLogger("smartwatch.email_notification_service")


# --------------------------------------------------------------------------- #
# Defaults — used only when config.yaml / env vars don't specify a value.
# --------------------------------------------------------------------------- #

DEFAULT_SMTP_HOST = "smtp.gmail.com"
DEFAULT_SMTP_PORT = 587
DEFAULT_MAX_ATTACHMENT_MB = 20  # Gmail's hard cap is 25MB for the whole message
DEFAULT_SEVERITY_THRESHOLDS = {"high": 0.85, "medium": 0.60}  # else LOW


class EmailNotificationService:
    """
    Usage:
        from modules.email_notification_service import EmailNotificationService

        email_service = EmailNotificationService()

        # After evidence + incident are created/finalized:
        incident = incident_mgr.get_incident(incident_id)
        email_service.send_violence_alert(incident)
    """

    def __init__(self, config: Optional[dict] = None):
        """
        config: optional dict shaped like get_config()["notifications"]["email"].
                If not provided, this pulls from core.config.get_config() the
                same way notifier.py does, so it stays in sync with your
                existing .env / config.yaml setup.
        """
        self._cfg = config if config is not None else self._load_config_from_core()

    # ------------------------------------------------------------------ #
    # Config loading
    # ------------------------------------------------------------------ #

    def _load_config_from_core(self) -> dict:
        try:
            from core.config import get_config
            return get_config().get("notifications", {}).get("email", {})
        except Exception:
            logger.warning(
                "Could not load core.config.get_config(); falling back to "
                "raw environment variables for email settings."
            )
            return {
                "enabled": True,
                "sender": os.getenv("SMTP_SENDER", ""),
                "password": os.getenv("SMTP_PASSWORD", ""),
                "recipient": os.getenv("SMTP_RECIPIENT", ""),
            }

    def is_enabled(self) -> bool:
        """
        Enable/disable support, per Phase 1 requirements. Respects
        notifications.email.enabled in config.yaml (same flag notifier.py
        already checks), and also requires sender/password/recipient to be set.
        """
        if not self._cfg.get("enabled", True):
            return False
        if not self._cfg.get("sender") or not self._cfg.get("password") or not self._cfg.get("recipient"):
            logger.warning(
                "Email notifications enabled but sender/password/recipient "
                "not fully configured — check SMTP_SENDER, SMTP_PASSWORD, "
                "SMTP_RECIPIENT in your .env file."
            )
            return False
        return True

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def send_violence_alert(self, incident: dict) -> bool:
        """
        Sends the violence alert email for a single confirmed incident.
        Returns True on successful send, False otherwise (never raises —
        a failed email should never crash the detection pipeline).
        """
        if not self.is_enabled():
            logger.info("Email notifications disabled — skipping send for %s",
                        incident.get("incident_id", "unknown"))
            return False

        try:
            msg = self._build_message(incident)
        except Exception:
            logger.exception("Failed to build email message for incident %s",
                              incident.get("incident_id", "unknown"))
            return False

        return self._send(msg, incident)

    # ------------------------------------------------------------------ #
    # Message construction
    # ------------------------------------------------------------------ #

    def _build_message(self, incident: dict) -> MIMEMultipart:
        incident_id = incident.get("incident_id", "UNKNOWN")
        camera_id = incident.get("camera_id", "UNKNOWN")
        prediction = incident.get("final_prediction") or incident.get("prediction", "Violence")
        confidence = float(incident.get("confidence_score", 0.0))
        severity = incident.get("severity") or self._derive_severity(confidence)
        timestamp_str = self._format_timestamp(incident.get("timestamp"))

        msg = MIMEMultipart()
        msg["From"] = self._cfg["sender"]
        msg["To"] = self._cfg["recipient"]
        msg["Subject"] = "VIOLENCE DETECTED - SMARTWATCH AI SURVEILLANCE SYSTEM"

        body = (
            f"Incident ID : {incident_id}\n"
            f"Camera ID   : {camera_id}\n"
            f"Prediction  : {prediction}\n"
            f"Confidence  : {confidence * 100:.0f}%\n"
            f"Timestamp   : {timestamp_str}\n"
            f"Severity    : {severity}\n\n"
            f"The detected violence evidence has been attached.\n"
        )
        msg.attach(MIMEText(body, "plain"))

        max_size_bytes = self._cfg.get("max_attachment_mb", DEFAULT_MAX_ATTACHMENT_MB) * 1024 * 1024
        attached_names = []

        # Evidence paths live under incident["evidence"] in the real schema
        # (modules/database.py's get_full_incident() nests them there), but
        # we also accept top-level keys as a fallback for callers that pass
        # a flatter dict (e.g. evidence_manager.py's raw metadata.json).
        evidence = incident.get("evidence") or {}
        screenshot_path = evidence.get("screenshot_path") or incident.get("screenshot_path")
        video_path = evidence.get("video_clip_path") or incident.get("video_clip_path") or incident.get("video_path")

        for label, path_str in [("screenshot", screenshot_path), ("video clip", video_path)]:
            if not path_str:
                logger.info("[%s] No %s path in incident data — skipping attachment.",
                            incident_id, label)
                continue
            ok, reason = self._attach_file(msg, path_str, max_size_bytes)
            if ok:
                attached_names.append(Path(path_str).name)
            else:
                logger.warning("[%s] Skipped %s attachment: %s", incident_id, label, reason)

        if attached_names:
            note = f"\nAttachments:\n" + "\n".join(f"- {name}" for name in attached_names)
            msg.attach(MIMEText(note, "plain"))

        return msg

    def _derive_severity(self, confidence: float) -> str:
        thresholds = self._cfg.get("severity_thresholds", DEFAULT_SEVERITY_THRESHOLDS)
        if confidence >= thresholds.get("high", DEFAULT_SEVERITY_THRESHOLDS["high"]):
            return "HIGH"
        if confidence >= thresholds.get("medium", DEFAULT_SEVERITY_THRESHOLDS["medium"]):
            return "MEDIUM"
        return "LOW"

    def _format_timestamp(self, ts) -> str:
        if ts is None:
            return datetime.now().strftime("%I:%M %p")
        if isinstance(ts, (int, float)):
            return datetime.fromtimestamp(ts).strftime("%I:%M %p")
        return str(ts)  # already an ISO/string timestamp

    # ------------------------------------------------------------------ #
    # Attachment handling with size validation
    # ------------------------------------------------------------------ #

    def _attach_file(self, msg: MIMEMultipart, path_str: str, max_size_bytes: int) -> tuple[bool, str]:
        path = Path(path_str)
        if not path.exists():
            return False, f"file not found: {path}"

        size = path.stat().st_size
        if size == 0:
            return False, f"file is empty (0 bytes): {path}"
        if size > max_size_bytes:
            return False, (
                f"file too large ({size / 1024 / 1024:.1f}MB > "
                f"{max_size_bytes / 1024 / 1024:.0f}MB limit): {path}"
            )

        try:
            ctype, encoding = mimetypes.guess_type(str(path))
            if ctype is None or encoding is not None:
                ctype = "application/octet-stream"
            maintype, subtype = ctype.split("/", 1)

            with open(path, "rb") as f:
                part = MIMEBase(maintype, subtype)
                part.set_payload(f.read())
            encoders.encode_base64(part)
            part.add_header("Content-Disposition", f'attachment; filename="{path.name}"')
            msg.attach(part)
            return True, "ok"
        except Exception as e:
            return False, f"error reading/attaching file: {e}"

    # ------------------------------------------------------------------ #
    # SMTP send
    # ------------------------------------------------------------------ #

    def _send(self, msg: MIMEMultipart, incident: dict) -> bool:
        host = self._cfg.get("smtp_host", DEFAULT_SMTP_HOST)
        port = self._cfg.get("smtp_port", DEFAULT_SMTP_PORT)

        try:
            with smtplib.SMTP(host, port, timeout=30) as server:
                server.starttls()
                server.login(self._cfg["sender"], self._cfg["password"])
                server.sendmail(self._cfg["sender"], self._cfg["recipient"], msg.as_string())
            logger.info("Violence alert email sent for incident %s",
                        incident.get("incident_id", "unknown"))
            return True
        except smtplib.SMTPAuthenticationError:
            logger.error(
                "SMTP authentication failed — for Gmail, SMTP_PASSWORD must "
                "be a 16-character App Password (not your normal Gmail "
                "password). Generate one at myaccount.google.com/apppasswords "
                "(requires 2-Step Verification enabled on the account)."
            )
            return False
        except smtplib.SMTPException as e:
            logger.error("SMTP error sending violence alert for incident %s: %s",
                         incident.get("incident_id", "unknown"), e)
            return False
        except Exception:
            logger.exception("Unexpected error sending violence alert for incident %s",
                             incident.get("incident_id", "unknown"))
            return False

    # ------------------------------------------------------------------ #
    # Test alert (mirrors notifier.py's send_test_alert convenience method)
    # ------------------------------------------------------------------ #

    def send_test_alert(self) -> dict:
        """Sends a test email using dummy incident data, no attachments required."""
        test_incident = {
            "incident_id": "TEST-0000",
            "camera_id": "CAM-TEST",
            "final_prediction": "Violence",
            "confidence_score": 0.96,
            "timestamp": time.time(),
            "severity": "HIGH",
        }
        sent = self.send_violence_alert(test_incident)
        return {
            "status": "sent" if sent else "failed",
            "message": "Test alert sent" if sent else "Test alert failed — check logs",
        }


# Singleton, matching notifier.py's get_notifier() pattern
_email_service: Optional[EmailNotificationService] = None


def get_email_service() -> EmailNotificationService:
    global _email_service
    if _email_service is None:
        _email_service = EmailNotificationService()
    return _email_service


# --------------------------------------------------------------------------- #
# Example / manual smoke test (does NOT send a real email — dry-run only,
# since it validates message construction without calling smtplib.SMTP)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO)

    fake_config = {
        "enabled": True,
        "sender": "test@example.com",
        "password": "fake-app-password",
        "recipient": "receiver@example.com",
        "max_attachment_mb": 20,
    }
    service = EmailNotificationService(config=fake_config)

    # Build a fake screenshot + clip so attachment logic can be exercised.
    tmp_dir = Path(tempfile.mkdtemp())
    screenshot = tmp_dir / "screenshot.jpg"
    screenshot.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 1024)  # fake JPEG bytes
    clip = tmp_dir / "violence_clip.mp4"
    clip.write_bytes(b"0" * 2048)

    incident = {
        "incident_id": "event_004",
        "camera_id": "CAM-03",
        "prediction": "Violence",
        "confidence_score": 0.96,
        "timestamp": time.time(),
        "severity": "HIGH",
        "evidence": {
            "screenshot_path": str(screenshot),
            "video_clip_path": str(clip),
        },
    }

    msg = service._build_message(incident)
    print("=== Built email (not sent) ===")
    print("Subject:", msg["Subject"])
    print("Attachments:", [
        part.get_filename() for part in msg.walk() if part.get_filename()
    ])
    print("\nBody:\n", msg.get_payload(0).get_payload())

    print("\n=== Oversized attachment test ===")
    huge = tmp_dir / "huge.mp4"
    with open(huge, "wb") as f:
        f.seek(25 * 1024 * 1024)
        f.write(b"0")
    ok, reason = service._attach_file(MIMEMultipart(), str(huge), 20 * 1024 * 1024)
    print("Oversized file rejected:", not ok, "-", reason)

    import shutil
    shutil.rmtree(tmp_dir)
    print("\nALL SMOKE TESTS COMPLETED (dry-run, no email actually sent)")