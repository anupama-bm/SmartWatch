"""
database.py

Database Integration layer for SmartWatch AI Surveillance System.

Phase 2 additions (Evidence Viewer support), clearly marked below:
    - search_incidents() gained: incident_id (substring search),
      sort_by, sort_order — all optional, all default to the exact
      previous behaviour, so nothing that already calls this method
      breaks.

Everything else in this file is byte-for-byte your original
Phase 5 database.py — only the two methods marked "PHASE 2" changed.
"""

from __future__ import annotations

import logging
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Iterator

logger = logging.getLogger("smartwatch.database")


# --------------------------------------------------------------------------- #
# Data models
# --------------------------------------------------------------------------- #

@dataclass
class Camera:
    camera_id: str
    camera_name: str
    camera_status: str = "active"   # active | inactive | offline
    camera_type: str = "fixed"      # fixed | ptz | live_stream, etc.


@dataclass
class Incident:
    incident_id: str
    timestamp: float
    camera_id: str
    prediction: str
    confidence_score: float
    severity: str


@dataclass
class Evidence:
    incident_id: str
    screenshot_path: Optional[str]
    video_clip_path: Optional[str]


@dataclass
class Alert:
    alert_id: str
    incident_id: str
    alert_status: str   # pending | sent | acknowledged | failed
    alert_time: float


def _severity_from_confidence(confidence: float) -> str:
    if confidence >= 0.85:
        return "HIGH"
    if confidence >= 0.60:
        return "MEDIUM"
    return "LOW"


# Whitelist for ORDER BY — never interpolate user input directly into SQL.
_SORTABLE_COLUMNS = {
    "timestamp": "timestamp",
    "confidence_score": "confidence_score",
    "confidence": "confidence_score",  # alias, matches frontend naming
    "severity": "severity",
    "camera_id": "camera_id",
    "incident_id": "incident_id",
}


# --------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------- #

class Database:
    """
    Usage:
        db = Database(db_path="smartwatch.db")

        db.register_camera("cam_dfcc25d3", "Front Gate", camera_type="live_stream")

        incident_id = db.create_incident(
            camera_id="cam_dfcc25d3", prediction="Violence", confidence_score=0.93,
        )
        db.store_evidence(incident_id,
                           screenshot_path="events/event_001/screenshot.jpg",
                           video_clip_path="events/event_001/violence_clip.mp4")
        db.create_alert(incident_id, alert_status="sent")

        history = db.get_incident_history(limit=20)
        results = db.search_incidents(camera_id="cam_dfcc25d3", min_confidence=0.8)
    """

    def __init__(self, db_path: str = "smartwatch.db"):
        self.db_path = db_path
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cameras (
                    camera_id     TEXT PRIMARY KEY,
                    camera_name   TEXT NOT NULL,
                    camera_status TEXT NOT NULL DEFAULT 'active',
                    camera_type   TEXT NOT NULL DEFAULT 'fixed'
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id      TEXT PRIMARY KEY,
                    timestamp        REAL NOT NULL,
                    camera_id        TEXT NOT NULL,
                    prediction       TEXT NOT NULL,
                    confidence_score REAL NOT NULL,
                    severity         TEXT NOT NULL,
                    FOREIGN KEY (camera_id) REFERENCES cameras(camera_id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS evidence (
                    incident_id      TEXT PRIMARY KEY,
                    screenshot_path  TEXT,
                    video_clip_path  TEXT,
                    FOREIGN KEY (incident_id) REFERENCES incidents(incident_id) ON DELETE CASCADE
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id     TEXT PRIMARY KEY,
                    incident_id  TEXT NOT NULL,
                    alert_status TEXT NOT NULL DEFAULT 'pending',
                    alert_time   REAL NOT NULL,
                    FOREIGN KEY (incident_id) REFERENCES incidents(incident_id) ON DELETE CASCADE
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_incidents_camera ON incidents(camera_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_incidents_timestamp ON incidents(timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_incident ON alerts(incident_id)")

    # ------------------------------------------------------------------ #
    # Cameras
    # ------------------------------------------------------------------ #

    def register_camera(self, camera_id: str, camera_name: str,
                         camera_status: str = "active", camera_type: str = "fixed") -> Camera:
        cam = Camera(camera_id, camera_name, camera_status, camera_type)
        with self._connect() as conn:
            conn.execute("""
                INSERT INTO cameras (camera_id, camera_name, camera_status, camera_type)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(camera_id) DO UPDATE SET
                    camera_name=excluded.camera_name,
                    camera_status=excluded.camera_status,
                    camera_type=excluded.camera_type
            """, (cam.camera_id, cam.camera_name, cam.camera_status, cam.camera_type))
        return cam

    def get_camera(self, camera_id: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM cameras WHERE camera_id = ?", (camera_id,)).fetchone()
        return dict(row) if row else None

    def list_cameras(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM cameras").fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # Incidents
    # ------------------------------------------------------------------ #

    def create_incident(self, camera_id: str, prediction: str, confidence_score: float,
                         incident_id: Optional[str] = None,
                         timestamp: Optional[float] = None,
                         severity: Optional[str] = None) -> str:
        incident_id = incident_id or f"inc_{uuid.uuid4().hex[:10]}"
        timestamp = timestamp if timestamp is not None else time.time()
        severity = severity or _severity_from_confidence(confidence_score)

        with self._connect() as conn:
            conn.execute("""
                INSERT INTO incidents
                (incident_id, timestamp, camera_id, prediction, confidence_score, severity)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (incident_id, timestamp, camera_id, prediction, confidence_score, severity))

        logger.info("Incident created: %s (camera=%s, severity=%s)",
                    incident_id, camera_id, severity)
        return incident_id

    def update_incident(self, incident_id: str, **fields) -> bool:
        allowed = {"camera_id", "prediction", "confidence_score", "severity"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return False
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [incident_id]
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE incidents SET {set_clause} WHERE incident_id = ?", values
            )
            return cursor.rowcount > 0

    def delete_incident(self, incident_id: str) -> bool:
        """Deletes the incident and cascades to its evidence + alerts rows."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM incidents WHERE incident_id = ?", (incident_id,))
            deleted = cursor.rowcount > 0
        if deleted:
            logger.info("Incident deleted: %s", incident_id)
        return deleted

    def get_incident(self, incident_id: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM incidents WHERE incident_id = ?", (incident_id,)
            ).fetchone()
        return dict(row) if row else None

    def search_incidents(self, camera_id: Optional[str] = None,
                          prediction: Optional[str] = None,
                          min_confidence: Optional[float] = None,
                          severity: Optional[str] = None,
                          start_date: Optional[float] = None,
                          end_date: Optional[float] = None,
                          incident_id: Optional[str] = None,       # PHASE 2: substring search
                          sort_by: str = "timestamp",              # PHASE 2
                          sort_order: str = "desc",                # PHASE 2
                          limit: int = 100, offset: int = 0) -> list[dict]:
        clauses, params = [], []
        if camera_id:
            clauses.append("camera_id = ?"); params.append(camera_id)
        if prediction:
            clauses.append("prediction = ?"); params.append(prediction)
        if min_confidence is not None:
            clauses.append("confidence_score >= ?"); params.append(min_confidence)
        if severity:
            clauses.append("severity = ?"); params.append(severity)
        if start_date is not None:
            clauses.append("timestamp >= ?"); params.append(start_date)
        if end_date is not None:
            clauses.append("timestamp <= ?"); params.append(end_date)
        if incident_id:  # PHASE 2: substring / partial match, e.g. "event_00" or "004"
            clauses.append("incident_id LIKE ?"); params.append(f"%{incident_id}%")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        # PHASE 2: sort column/direction, whitelisted to prevent SQL injection
        # (sort_by/sort_order come from an API query string, so never
        # interpolate them directly).
        sort_column = _SORTABLE_COLUMNS.get(sort_by, "timestamp")
        sort_direction = "ASC" if str(sort_order).lower() == "asc" else "DESC"

        query = (
            f"SELECT * FROM incidents {where} "
            f"ORDER BY {sort_column} {sort_direction} LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_incident_history(self, limit: int = 50, offset: int = 0) -> list[dict]:
        return self.search_incidents(limit=limit, offset=offset)

    # ------------------------------------------------------------------ #
    # Evidence
    # ------------------------------------------------------------------ #

    def store_evidence(self, incident_id: str, screenshot_path: Optional[str] = None,
                        video_clip_path: Optional[str] = None) -> None:
        with self._connect() as conn:
            conn.execute("""
                INSERT INTO evidence (incident_id, screenshot_path, video_clip_path)
                VALUES (?, ?, ?)
                ON CONFLICT(incident_id) DO UPDATE SET
                    screenshot_path=COALESCE(excluded.screenshot_path, evidence.screenshot_path),
                    video_clip_path=COALESCE(excluded.video_clip_path, evidence.video_clip_path)
            """, (incident_id, screenshot_path, video_clip_path))

    def retrieve_evidence(self, incident_id: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM evidence WHERE incident_id = ?", (incident_id,)
            ).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------ #
    # Alerts
    # ------------------------------------------------------------------ #

    def create_alert(self, incident_id: str, alert_status: str = "pending",
                      alert_id: Optional[str] = None,
                      alert_time: Optional[float] = None) -> str:
        alert_id = alert_id or f"alert_{uuid.uuid4().hex[:10]}"
        alert_time = alert_time if alert_time is not None else time.time()
        with self._connect() as conn:
            conn.execute("""
                INSERT INTO alerts (alert_id, incident_id, alert_status, alert_time)
                VALUES (?, ?, ?, ?)
            """, (alert_id, incident_id, alert_status, alert_time))
        return alert_id

    def update_alert_status(self, alert_id: str, alert_status: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE alerts SET alert_status = ? WHERE alert_id = ?",
                (alert_status, alert_id),
            )
            return cursor.rowcount > 0

    def get_alerts_for_incident(self, incident_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM alerts WHERE incident_id = ? ORDER BY alert_time DESC",
                (incident_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # Combined view: incident + its evidence + its alerts in one call
    # ------------------------------------------------------------------ #

    def get_full_incident(self, incident_id: str) -> Optional[dict]:
        incident = self.get_incident(incident_id)
        if not incident:
            return None
        incident["evidence"] = self.retrieve_evidence(incident_id)
        incident["alerts"] = self.get_alerts_for_incident(incident_id)
        incident["camera"] = self.get_camera(incident["camera_id"])
        return incident