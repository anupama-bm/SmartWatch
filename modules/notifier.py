"""
SmartWatch Notifier
Telegram + Gmail SMTP with exponential backoff retry queue
"""

import asyncio
import threading
import time
import json
from typing import Optional, List
from datetime import datetime, timezone
from loguru import logger

from core.config import get_config
from db.schema import get_db_sync


class RetryQueue:
    """Exponential backoff retry queue for notifications."""

    def __init__(self, max_retries: int = 5, backoff_base: float = 2.0):
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._pending: List[dict] = []
        self._lock = threading.Lock()

    def add(self, notification: dict) -> None:
        with self._lock:
            self._pending.append({**notification, "retries": 0, "next_retry": time.time()})

    def get_ready(self) -> List[dict]:
        now = time.time()
        with self._lock:
            ready = [n for n in self._pending if n["next_retry"] <= now]
            for n in ready:
                self._pending.remove(n)
            return ready

    def requeue(self, notification: dict, error: str) -> None:
        retries = notification.get("retries", 0) + 1
        if retries >= self.max_retries:
            logger.warning(f"Notification dropped after {retries} retries: {error}")
            return
        delay = self.backoff_base ** retries
        with self._lock:
            self._pending.append({
                **notification,
                "retries": retries,
                "next_retry": time.time() + delay,
                "last_error": error,
            })


class Notifier:
    """Handles all outbound notifications."""

    def __init__(self):
        self.config = get_config().get("notifications", {})
        self._retry_queue = RetryQueue(
            max_retries=self.config.get("telegram", {}).get("retry_max", 5),
            backoff_base=self.config.get("telegram", {}).get("retry_backoff_base", 2),
        )
        self._tg_bot = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._retry_loop, daemon=True, name="NotifierRetry")
        self._thread.start()
        logger.info("Notifier retry queue started")

    def stop(self) -> None:
        self._running = False

    def _retry_loop(self) -> None:
        while self._running:
            try:
                ready = self._retry_queue.get_ready()
                for notification in ready:
                    channel = notification.get("channel", "telegram")
                    if channel == "telegram":
                        self._send_telegram_sync(notification)
                    elif channel == "email":
                        self._send_email_sync(notification)
            except Exception as e:
                logger.error(f"Retry loop error: {e}")
            time.sleep(1.0)

    def notify_event(self, event: dict) -> None:
        """Queue notification for event based on severity."""
        severity = event.get("severity", "LOW")
        severity_levels = self.config.get("severity_levels", ["CRITICAL"])

        if severity not in severity_levels:
            return

        notification = {
            "event": event,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        tg_cfg = self.config.get("telegram", {})
        if tg_cfg.get("enabled") and tg_cfg.get("bot_token"):
            self._retry_queue.add({**notification, "channel": "telegram"})

        email_cfg = self.config.get("email", {})
        if email_cfg.get("enabled") and email_cfg.get("sender"):
            self._retry_queue.add({**notification, "channel": "email"})

    def _send_telegram_sync(self, notification: dict) -> None:
        """Send Telegram message with event details."""
        tg_cfg = self.config.get("telegram", {})
        bot_token = tg_cfg.get("bot_token", "")
        chat_id = tg_cfg.get("chat_id", "")

        if not bot_token or not chat_id:
            return

        event = notification.get("event", {})
        message = self._format_telegram_message(event)

        try:
            import requests
            url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
            payload = {
                "chat_id": chat_id,
                "text": message,
                "parse_mode": "HTML",
            }
            resp = requests.post(url, json=payload, timeout=10)
            if resp.status_code == 200:
                self._log_notification(event.get("id"), "telegram", "delivered")
                logger.info(f"Telegram notification sent for event {event.get('id')}")
            else:
                raise Exception(f"HTTP {resp.status_code}: {resp.text}")

            # Send clip URL if available
            clip_url = event.get("clip_url")
            if clip_url:
                requests.post(
                    f"https://api.telegram.org/bot{bot_token}/sendMessage",
                    json={"chat_id": chat_id, "text": f"🎬 Clip: {clip_url}"},
                    timeout=10,
                )
        except Exception as e:
            logger.warning(f"Telegram send failed: {e}")
            self._retry_queue.requeue(notification, str(e))
            self._log_notification(event.get("id"), "telegram", "failed", str(e))

    def _send_email_sync(self, notification: dict) -> None:
        """Send email notification."""
        email_cfg = self.config.get("email", {})
        event = notification.get("event", {})

        try:
            import smtplib
            from email.mime.text import MIMEText
            from email.mime.multipart import MIMEMultipart

            msg = MIMEMultipart()
            msg["From"] = email_cfg["sender"]
            msg["To"] = email_cfg["recipient"]
            msg["Subject"] = f"🚨 SmartWatch Alert: {event.get('event_type', 'Unknown')} [{event.get('severity', 'LOW')}]"

            body = self._format_email_body(event)
            msg.attach(MIMEText(body, "html"))

            with smtplib.SMTP(email_cfg.get("smtp_host", "smtp.gmail.com"),
                              email_cfg.get("smtp_port", 587)) as server:
                server.starttls()
                server.login(email_cfg["sender"], email_cfg["password"])
                server.sendmail(email_cfg["sender"], email_cfg["recipient"], msg.as_string())

            self._log_notification(event.get("id"), "email", "delivered")
        except Exception as e:
            logger.warning(f"Email send failed: {e}")
            self._retry_queue.requeue(notification, str(e))

    def _format_telegram_message(self, event: dict) -> str:
        severity_emoji = {"CRITICAL": "🚨", "HIGH": "⚠️", "MEDIUM": "🔶", "LOW": "ℹ️"}
        emoji = severity_emoji.get(event.get("severity", "LOW"), "ℹ️")
        lines = [
            f"{emoji} <b>SmartWatch Alert</b>",
            f"Event: <b>{event.get('event_type', 'Unknown')}</b>",
            f"Severity: <b>{event.get('severity', 'LOW')}</b>",
            f"Camera: {event.get('cam_id', 'Unknown')}",
        ]
        if event.get("zone_name"):
            lines.append(f"Zone: {event['zone_name']}")
        if event.get("entity_label"):
            lines.append(f"Person: {event['entity_label']}")
        if event.get("risk_score"):
            lines.append(f"Risk Score: {event['risk_score']:.1f}/100")
        lines.append(f"Time: {event.get('timestamp', 'Unknown')}")
        if event.get("p1_score"):
            lines.append(f"Violence P1: {event['p1_score']:.2f} | P2: {event.get('p2_indicators', 0)} | P3: {event.get('p3_score', 0):.2f}")
        return "\n".join(lines)

    def _format_email_body(self, event: dict) -> str:
        return f"""
        <html><body>
        <h2>SmartWatch Security Alert</h2>
        <table border="1" cellpadding="8" style="border-collapse:collapse">
        <tr><th>Field</th><th>Value</th></tr>
        <tr><td>Event Type</td><td><strong>{event.get('event_type', '')}</strong></td></tr>
        <tr><td>Severity</td><td>{event.get('severity', '')}</td></tr>
        <tr><td>Camera</td><td>{event.get('cam_id', '')}</td></tr>
        <tr><td>Zone</td><td>{event.get('zone_name', 'N/A')}</td></tr>
        <tr><td>Person</td><td>{event.get('entity_label', 'Unknown')}</td></tr>
        <tr><td>Risk Score</td><td>{event.get('risk_score', 0):.1f}/100</td></tr>
        <tr><td>Timestamp</td><td>{event.get('timestamp', '')}</td></tr>
        </table>
        {f'<p><a href="{event["clip_url"]}">View Clip</a></p>' if event.get('clip_url') else ''}
        </body></html>
        """

    def _log_notification(
        self,
        event_id: Optional[int],
        channel: str,
        status: str,
        error: str = None,
    ) -> None:
        try:
            conn = get_db_sync()
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """INSERT INTO notification_log (event_id, channel, delivered_at, status, last_error)
                   VALUES (?, ?, ?, ?, ?)""",
                (event_id, channel, now if status == "delivered" else None, status, error),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to log notification: {e}")

    def get_retry_queue_status(self) -> List[dict]:
        with self._retry_queue._lock:
            return [
                {
                    "channel": n.get("channel"),
                    "event_type": n.get("event", {}).get("event_type"),
                    "retries": n.get("retries", 0),
                    "next_retry": n.get("next_retry"),
                    "last_error": n.get("last_error"),
                }
                for n in self._retry_queue._pending
            ]

    def send_test_alert(self) -> dict:
        """Send a test alert to verify configuration."""
        test_event = {
            "id": -1,
            "event_type": "test_alert",
            "severity": "CRITICAL",
            "cam_id": "cam_01",
            "zone_name": "test_zone",
            "entity_label": "Test Person",
            "risk_score": 75.0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "clip_url": None,
        }
        self.notify_event(test_event)
        return {"status": "queued", "message": "Test alert queued for delivery"}


# Singleton
_notifier: Optional[Notifier] = None


def get_notifier() -> Notifier:
    global _notifier
    if _notifier is None:
        _notifier = Notifier()
    return _notifier
