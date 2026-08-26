"""
SmartWatch Event Logger
Async SQLite event persistence + FAISS semantic index
"""

import json
import asyncio
import threading
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone
from loguru import logger

from db.schema import DB_PATH


class EventLogger:
    """Thread-safe async event logger to SQLite."""

    def __init__(self):
        self._queue: asyncio.Queue = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._sync_lock = threading.Lock()

    def log_sync(self, event: dict) -> Optional[int]:
        """Synchronous event logging for background threads."""
        from db.schema import get_db_sync
        try:
            conn = get_db_sync()
            cur = conn.execute(
                """INSERT INTO events
                   (timestamp, cam_id, event_type, object_class, zone_name,
                    severity, risk_score, risk_reason, authorised, frame_index,
                    clip_url, track_id, entity_label, p1_score, p2_indicators,
                    p3_score, fpss_checks_passed, metadata)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    event.get("timestamp", datetime.now(timezone.utc).isoformat()),
                    event.get("cam_id", ""),
                    event.get("event_type", ""),
                    event.get("object_class", "person"),
                    event.get("zone_name"),
                    event.get("severity", "LOW"),
                    event.get("risk_score", 0.0),
                    event.get("risk_reason"),
                    int(event.get("authorised", False)),
                    event.get("frame_index"),
                    event.get("clip_url"),
                    event.get("track_id"),
                    event.get("entity_label"),
                    event.get("p1_score"),
                    event.get("p2_indicators"),
                    event.get("p3_score"),
                    json.dumps(event.get("fpss_checks_passed", [])),
                    json.dumps(event.get("metadata", {})),
                ),
            )
            event_id = cur.lastrowid
            conn.commit()
            conn.close()
            return event_id
        except Exception as e:
            logger.error(f"Failed to log event: {e}")
            return None

    def log_heatmap_sync(self, cam_id: str, x_norm: float, y_norm: float, grid_size: int = 50) -> None:
        """Update heatmap grid cell count."""
        from db.schema import get_db_sync
        from datetime import datetime
        hour_bin = datetime.now().hour
        x_cell = int(x_norm * grid_size)
        y_cell = int(y_norm * grid_size)
        try:
            conn = get_db_sync()
            conn.execute(
                """INSERT INTO heatmap_data (cam_id, hour_bin, x_cell, y_cell, count)
                   VALUES (?, ?, ?, ?, 1)
                   ON CONFLICT(cam_id, hour_bin, x_cell, y_cell) DO UPDATE SET count=count+1""",
                (cam_id, hour_bin, x_cell, y_cell),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Heatmap log error: {e}")

    def get_recent_events(
        self,
        limit: int = 100,
        cam_id: Optional[str] = None,
        severity: Optional[str] = None,
        event_type: Optional[str] = None,
        offset: int = 0,
    ) -> List[dict]:
        from db.schema import get_db_sync
        conditions = []
        params = []
        if cam_id:
            conditions.append("cam_id = ?")
            params.append(cam_id)
        if severity:
            conditions.append("severity = ?")
            params.append(severity)
        if event_type:
            conditions.append("event_type = ?")
            params.append(event_type)

        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        try:
            conn = get_db_sync()
            cur = conn.execute(
                f"SELECT * FROM events {where} ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                params + [limit, offset],
            )
            rows = cur.fetchall()
            conn.close()
            return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"Failed to get events: {e}")
            return []

    def get_event_count(self, **filters) -> int:
        from db.schema import get_db_sync
        conditions = []
        params = []
        for k, v in filters.items():
            if v is not None:
                conditions.append(f"{k} = ?")
                params.append(v)
        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        try:
            conn = get_db_sync()
            cur = conn.execute(f"SELECT COUNT(*) FROM events {where}", params)
            count = cur.fetchone()[0]
            conn.close()
            return count
        except Exception:
            return 0

    def get_heatmap_data(self, cam_id: str, hour_bin: Optional[int] = None) -> List[dict]:
        from db.schema import get_db_sync
        params = [cam_id]
        where = "WHERE cam_id = ?"
        if hour_bin is not None:
            where += " AND hour_bin = ?"
            params.append(hour_bin)
        try:
            conn = get_db_sync()
            cur = conn.execute(
                f"SELECT x_cell, y_cell, SUM(count) as count FROM heatmap_data {where} GROUP BY x_cell, y_cell",
                params,
            )
            rows = cur.fetchall()
            conn.close()
            return [{"x": r["x_cell"], "y": r["y_cell"], "count": r["count"]} for r in rows]
        except Exception:
            return []

    def get_stats_summary(self) -> dict:
        from db.schema import get_db_sync
        try:
            conn = get_db_sync()
            total = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            critical = conn.execute("SELECT COUNT(*) FROM events WHERE severity='CRITICAL'").fetchone()[0]
            today = conn.execute(
                "SELECT COUNT(*) FROM events WHERE date(timestamp) = date('now')"
            ).fetchone()[0]
            violence = conn.execute(
                "SELECT COUNT(*) FROM events WHERE event_type='violent_pose_detected'"
            ).fetchone()[0]
            conn.close()
            return {
                "total_events": total,
                "critical_events": critical,
                "today_events": today,
                "violence_events": violence,
            }
        except Exception:
            return {}


# Singleton
_event_logger: Optional[EventLogger] = None


def get_event_logger() -> EventLogger:
    global _event_logger
    if _event_logger is None:
        _event_logger = EventLogger()
    return _event_logger
