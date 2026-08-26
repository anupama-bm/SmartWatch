"""
event_logger.py — logs every P2 prediction to SQLite (vpd_tuning_log table,
auto-created on first use).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Optional

from .detector_p2 import P2Prediction

DEFAULT_DB_PATH = "data/smartwatch.db"


class VPDEventLogger:
    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self._ensure_table()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _ensure_table(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vpd_tuning_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cam_id TEXT,
                    zone_name TEXT,
                    pathway TEXT NOT NULL DEFAULT 'P2',
                    threshold_used REAL,
                    fpss_checks TEXT,
                    vote_result TEXT NOT NULL,
                    violence_score INTEGER,
                    confidence REAL,
                    persons INTEGER,
                    frame_number INTEGER,
                    reason TEXT,
                    timestamp TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log(
        self,
        prediction: P2Prediction,
        cam_id: Optional[str] = None,
        zone_name: Optional[str] = None,
        threshold_used: Optional[float] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vpd_tuning_log
                    (cam_id, zone_name, pathway, threshold_used, fpss_checks,
                     vote_result, violence_score, confidence, persons,
                     frame_number, reason, timestamp)
                VALUES (?, ?, 'P2', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cam_id,
                    zone_name,
                    threshold_used,
                    "suppressed" if prediction.fpss_suppressed else "passed",
                    prediction.prediction,
                    prediction.violence_score,
                    prediction.confidence,
                    prediction.persons,
                    prediction.frame_number,
                    "; ".join(prediction.reason),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()