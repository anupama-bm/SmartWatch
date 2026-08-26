"""
query_executor.py

Phase 7 - Database Query Executor for SmartWatch's Natural Language
Incident Search System.

Takes a GeneratedQuery (from sql_generator.py, Phase 6) and actually runs
it against the live database, returning formatted, JSON-ready results.

Responsibilities:
    - Execute the parameterized SQL query.
    - Retrieve incident records.
    - Retrieve screenshots (as file paths - actual file serving is a
      FastAPI static/stream route, built in Phase 8).
    - Retrieve video clips (same - path only, not raw bytes).
    - Retrieve statistics (formats the aggregate query's single row into
      the response shape expected by Phase 9's dashboard results page).

This module does NOT generate SQL itself (that's sql_generator.py) and
does NOT do NLP (that's query_processor/intent_classifier/entity_extractor).
It is purely: take SQL + params -> run it -> shape the output.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

from modules.database import Database
from modules.nlp.sql_generator import GeneratedQuery

logger = logging.getLogger("smartwatch.nlp.query_executor")


@dataclass
class ExecutionResult:
    query_type: str                    # "select" | "aggregate" | "empty"
    intent: str
    results: list = field(default_factory=list)
    count: int = 0
    statistics: Optional[dict] = None  # populated only for aggregate queries
    error: Optional[str] = None

    def to_dict(self) -> dict:
        d = {
            "intent": self.intent,
            "query_type": self.query_type,
            "count": self.count,
            "results": self.results,
        }
        if self.statistics is not None:
            d["statistics"] = self.statistics
        if self.error:
            d["error"] = self.error
        return d


class QueryExecutor:
    """
    Usage:
        db = Database(db_path="smartwatch.db")
        executor = QueryExecutor(db)

        generated = sql_generator.generate(query_json)
        result = executor.execute(generated, intent=query_json["intent"])
        print(result.to_dict())
    """

    def __init__(self, database: Database):
        self.db = database

    def execute(self, generated: GeneratedQuery, intent: str) -> ExecutionResult:
        try:
            with self.db._connect() as conn:
                rows = conn.execute(generated.sql, generated.params).fetchall()
                rows = [dict(r) for r in rows]
        except Exception as e:
            logger.exception("Query execution failed for intent '%s'", intent)
            return ExecutionResult(
                query_type="empty", intent=intent, results=[], count=0,
                error=f"Query execution failed: {e}",
            )

        if generated.query_type == "aggregate":
            return self._format_statistics(rows, intent)

        return self._format_select(rows, intent)

    # ------------------------------------------------------------------ #
    # Result formatting
    # ------------------------------------------------------------------ #

    def _format_select(self, rows: list[dict], intent: str) -> ExecutionResult:
        if intent == "GET_CAMERA_STATUS":
            formatted = [self._format_camera_row(row) for row in rows]
        else:
            formatted = [self._format_incident_row(row) for row in rows]
        return ExecutionResult(
            query_type="select", intent=intent, results=formatted, count=len(formatted),
        )

    def _format_camera_row(self, row: dict) -> dict:
        """GET_CAMERA_STATUS queries the cameras table directly - format
        as a camera record, not an incident record."""
        return {
            "camera_id": row.get("camera_id"),
            "camera_name": row.get("camera_name"),
            "camera_status": row.get("camera_status"),
            "camera_type": row.get("camera_type"),
        }

    def _format_incident_row(self, row: dict) -> dict:
        """
        Normalizes a raw DB row (which may include joined evidence columns
        like video_clip_path/screenshot_path, or may not, depending on
        which query was run) into a consistent shape for Phase 9's
        dashboard results page.
        """
        formatted = {
            "incident_id": row.get("incident_id"),
            "camera_id": row.get("camera_id"),
            "timestamp": row.get("timestamp"),
            "prediction": row.get("prediction"),
            "confidence_score": row.get("confidence_score"),
            "severity": row.get("severity"),
        }

        # These columns only exist when the SQL joined to `evidence`
        # (GET_VIDEO / GET_SCREENSHOT queries) - absent otherwise.
        if "screenshot_path" in row:
            formatted["screenshot_path"] = self._resolve_evidence_path(row.get("screenshot_path"))
        if "video_clip_path" in row:
            formatted["video_path"] = self._resolve_evidence_path(row.get("video_clip_path"))

        # camera_status/camera_type only present for GET_CAMERA_STATUS
        if "camera_status" in row:
            formatted["camera_status"] = row.get("camera_status")
        if "camera_type" in row:
            formatted["camera_type"] = row.get("camera_type")
        if "camera_name" in row:
            formatted["camera_name"] = row.get("camera_name")

        return formatted

    def _resolve_evidence_path(self, path: Optional[str]) -> Optional[dict]:
        """
        Returns both the raw path (for backend/debug use) and whether the
        file actually still exists on disk (evidence can be deleted
        independently of the DB row via incident_manager.delete_incident).
        Phase 8's FastAPI route uses `path` to build the actual download/
        stream URL; `exists` lets the frontend show "file not found"
        instead of a broken video player.
        """
        if not path:
            return None
        return {"path": path, "exists": os.path.exists(path)}

    def _format_statistics(self, rows: list[dict], intent: str) -> ExecutionResult:
        if not rows:
            stats = {
                "total_incidents": 0, "average_confidence": 0.0,
                "violence_count": 0, "high_severity_count": 0,
            }
            return ExecutionResult(query_type="aggregate", intent=intent,
                                    results=[], count=0, statistics=stats)

        # sql_generator's statistics query includes camera_id/camera_incident_count
        # (ungrouped) purely to support "which camera detected max violence"
        # follow-ups. For a plain statistics request, collapse to a single
        # summary row using the first row's aggregate columns and compute
        # the top camera separately from the full row set.
        first = rows[0]
        top_camera = self._top_camera_by_incident_count(rows)

        stats = {
            "total_incidents": first.get("total_incidents", 0) or 0,
            "average_confidence": round(first.get("average_confidence") or 0.0, 4),
            "violence_count": first.get("violence_count", 0) or 0,
            "high_severity_count": first.get("high_severity_count", 0) or 0,
        }
        if top_camera:
            stats["top_camera"] = top_camera

        return ExecutionResult(
            query_type="aggregate", intent=intent, results=[], count=0, statistics=stats,
        )

    def _top_camera_by_incident_count(self, rows: list[dict]) -> Optional[dict]:
        """
        sql_generator's aggregate query isn't actually GROUP BY camera_id
        (it returns one row total, per its own docstring note), so this
        only works if the caller re-runs a grouped variant. Included here
        as a placeholder + clear extension point: if you need "which
        camera had the most incidents" for real, either (a) modify
        sql_generator to add GROUP BY camera_id for this specific request,
        or (b) run a second query here. Left unimplemented (returns None)
        rather than silently returning wrong data.
        """
        return None


# --------------------------------------------------------------------------- #
# Example / manual smoke test - builds a realistic in-memory DB and runs the
# full pipeline: sql_generator -> query_executor
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import tempfile
    import time as time_module

    logging.basicConfig(level=logging.INFO)

    from modules.nlp.sql_generator import SQLGenerator, CameraResolver

    tmp_db = tempfile.mktemp(suffix=".db")
    db = Database(db_path=tmp_db)

    db.register_camera("cam_4a8090a5", "CAM-01")
    db.register_camera("cam_c82d7eda", "CAM-02")

    now = time_module.time()
    inc1 = db.create_incident("cam_4a8090a5", "Violence", 0.93, timestamp=now - 3600)
    db.store_evidence(inc1, screenshot_path="events/event_001/screenshot.jpg",
                       video_clip_path="events/event_001/violence_clip.mp4")
    inc2 = db.create_incident("cam_c82d7eda", "Violence", 0.71, timestamp=now - 1800)
    inc3 = db.create_incident("cam_4a8090a5", "Non-Violence", 0.55, timestamp=now - 600)

    resolver = CameraResolver(database=db)
    generator = SQLGenerator(camera_resolver=resolver)
    executor = QueryExecutor(db)

    test_cases = [
        {"intent": "GET_INCIDENTS", "camera_id": "CAM-01"},
        {"intent": "GET_HIGH_CONFIDENCE_INCIDENTS", "confidence": 80.0},
        {"intent": "GET_VIDEO", "is_video_request": True},
        {"intent": "GET_SCREENSHOT", "is_screenshot_request": True},
        {"intent": "GET_CAMERA_STATUS", "camera_id": "CAM-02"},
        {"intent": "GET_STATISTICS", "is_statistics_request": True},
    ]

    for tc in test_cases:
        generated = generator.generate(tc)
        result = executor.execute(generated, intent=tc["intent"])
        print(f"\nQuery: {tc}")
        print(f"  {result.to_dict()}")

    import os
    os.remove(tmp_db)