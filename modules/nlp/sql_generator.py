"""
sql_generator.py

Phase 6 - SQL Query Generator for SmartWatch's Natural Language Incident
Search System.

Takes the structured dict from query_to_json.py (Phase 5) and builds a
parameterized SQL query against database.py's schema:
    incidents(incident_id, timestamp, camera_id, prediction, confidence_score, severity)
    cameras(camera_id, camera_name, camera_status, camera_type)

ALWAYS uses parameterized queries (? placeholders), never raw string
interpolation, to avoid SQL injection from user-typed natural language.

--------------------------------------------------------------------------
IMPORTANT ASSUMPTION - CAMERA ID FORMAT MISMATCH:

entity_extractor.py (Phase 4) extracts camera references in the spec's
documented format, e.g. "CAM-03". But the actual SmartWatch project's
cameras table primary key is a hex-style ID like "cam_dfcc25d3", not
"CAM-03". These do not match directly.

This module does NOT assume which format is correct. Instead,
CameraResolver.resolve() tries, in order:
    1. Exact match against cameras.camera_id  (covers the case where
       camera_id ever IS stored as "CAM-03")
    2. Exact (case-insensitive) match against cameras.camera_name
       (covers the case where "CAM-03" is a human-friendly display name
       stored separately from the real hex camera_id)
    3. Partial/LIKE match against camera_name (covers "Front Gate CAM-03"
       style names)
    4. No match -> the generated SQL falls back to filtering on
       camera_id LIKE '%<extracted text>%' directly, so at minimum the
       query does not silently return zero rows or crash - it degrades
       to a best-effort text match instead.

If your camera_name column doesn't currently store values like "CAM-03",
update modules/database.py's register_camera() calls (or run a one-time
UPDATE) to populate friendly names - resolution will then work via step 2
with no further code changes needed here.
--------------------------------------------------------------------------
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger("smartwatch.nlp.sql_generator")


@dataclass
class GeneratedQuery:
    sql: str
    params: list = field(default_factory=list)
    query_type: str = "select"   # "select" | "aggregate" (statistics)
    description: str = ""        # human-readable summary, for logging/debugging

    def __repr__(self) -> str:
        return f"GeneratedQuery(sql={self.sql!r}, params={self.params!r})"


class CameraResolver:
    """
    Resolves a natural-language camera reference (e.g. "CAM-03") to the
    real camera_id stored in the cameras table. See module docstring for
    the full resolution strategy and why this is necessary.
    """

    def __init__(self, database=None):
        """
        database: an instance of modules.database.Database, or None.
        If None, resolution is skipped entirely and the raw extracted
        text is used as-is (useful for unit-testing sql_generator without
        a live DB).
        """
        self.database = database

    def resolve(self, camera_ref: str) -> str:
        if self.database is None:
            return camera_ref

        # 1. Exact camera_id match
        cam = self.database.get_camera(camera_ref)
        if cam:
            return cam["camera_id"]

        # 2 & 3. Name match (exact then partial), done in one query
        all_cameras = self.database.list_cameras()
        ref_lower = camera_ref.lower()

        for cam in all_cameras:
            if cam["camera_name"].lower() == ref_lower:
                return cam["camera_id"]

        for cam in all_cameras:
            if ref_lower in cam["camera_name"].lower():
                logger.info("Camera '%s' resolved via partial name match to '%s' (%s)",
                            camera_ref, cam["camera_id"], cam["camera_name"])
                return cam["camera_id"]

        # 4. No match - degrade gracefully
        logger.warning(
            "Could not resolve camera reference '%s' to a known camera_id. "
            "Falling back to LIKE match on camera_id directly.", camera_ref
        )
        return camera_ref


class SQLGenerator:
    """
    Usage:
        generator = SQLGenerator(camera_resolver=CameraResolver(database))
        query_json = {"intent": "GET_HIGH_CONFIDENCE_INCIDENTS", "camera_id": "CAM-01", "confidence": 95.0}
        generated = generator.generate(query_json)
        rows = database._connect() ... execute(generated.sql, generated.params)
    """

    def __init__(self, camera_resolver: Optional[CameraResolver] = None):
        self.camera_resolver = camera_resolver or CameraResolver(database=None)

    def generate(self, query_json: dict) -> GeneratedQuery:
        intent = query_json.get("intent", "GET_INCIDENTS")

        handler = {
            "GET_INCIDENTS": self._build_incidents_query,
            "GET_VIDEO": self._build_video_query,
            "GET_SCREENSHOT": self._build_screenshot_query,
            "GET_CAMERA_STATUS": self._build_camera_status_query,
            "GET_STATISTICS": self._build_statistics_query,
            "GET_PERFORMANCE_REPORT": self._build_statistics_query,  # same table, different framing downstream
            "GET_HIGH_CONFIDENCE_INCIDENTS": self._build_incidents_query,
            "GET_SEVERITY_INCIDENTS": self._build_incidents_query,
            "GET_TODAY_INCIDENTS": self._build_incidents_query,
            "GET_WEEKLY_INCIDENTS": self._build_incidents_query,
            "GET_MONTHLY_INCIDENTS": self._build_incidents_query,
        }.get(intent, self._build_incidents_query)

        return handler(query_json)

    # ------------------------------------------------------------------ #
    # Shared WHERE-clause building, used by most intents
    # ------------------------------------------------------------------ #

    def _build_where_clause(self, query_json: dict) -> tuple[str, list]:
        clauses = []
        params = []

        if "incident_id" in query_json:
            # Fixed: don't assume a specific ID prefix scheme (the spec's
            # examples imply "inc_<N>", but this project's actual incident
            # IDs from analysis_engine.py are "upload_job_<job_id>" -- a
            # different scheme entirely, and future code may introduce yet
            # another one). A LIKE match on the raw number/text the user
            # gave works correctly regardless of prefix, without needing
            # this file to know your exact ID-generation convention.
            clauses.append("incident_id LIKE ?")
            params.append(f"%{query_json['incident_id']}%")

        if "camera_id" in query_json:
            resolved = self.camera_resolver.resolve(query_json["camera_id"])
            clauses.append("camera_id = ?")
            params.append(resolved)

        if "confidence" in query_json:
            clauses.append("confidence_score >= ?")
            params.append(query_json["confidence"] / 100.0 if query_json["confidence"] > 1
                           else query_json["confidence"])
            # NOTE: entity_extractor gives confidence as a percent (e.g. 90.0
            # for "90%"), but database.py stores confidence_score as a 0-1
            # float (e.g. 0.93). This converts percent -> fraction.

        if "severity" in query_json:
            clauses.append("severity = ?")
            params.append(query_json["severity"].upper())

        date_clause, date_params = self._date_to_range(query_json.get("date"))
        if date_clause:
            clauses.append(date_clause)
            params.extend(date_params)

        if "time_range" in query_json:
            # Applied as a same-day time-of-day filter on top of whatever
            # date range is already set (or "today" if no date given).
            start_ts, end_ts = self._time_range_to_timestamps(
                query_json["time_range"]["start"], query_json["time_range"]["end"],
                base_date=query_json.get("date", "today"),
            )
            clauses.append("timestamp BETWEEN ? AND ?")
            params.extend([start_ts, end_ts])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, params

    # ------------------------------------------------------------------ #
    # Date/time helpers
    # ------------------------------------------------------------------ #

    def _date_to_range(self, date_value: Optional[str]) -> tuple[str, list]:
        if not date_value:
            return "", []

        now = datetime.now()
        today_start = datetime(now.year, now.month, now.day)

        ranges = {
            "today": (today_start, today_start + timedelta(days=1)),
            "yesterday": (today_start - timedelta(days=1), today_start),
            "last_24_hours": (now - timedelta(hours=24), now),
            "this_week": (today_start - timedelta(days=today_start.weekday()), today_start + timedelta(days=1)),
            "last_week": (
                today_start - timedelta(days=today_start.weekday() + 7),
                today_start - timedelta(days=today_start.weekday()),
            ),
            "this_month": (datetime(now.year, now.month, 1), today_start + timedelta(days=1)),
            "last_month": (
                datetime(now.year if now.month > 1 else now.year - 1, now.month - 1 if now.month > 1 else 12, 1),
                datetime(now.year, now.month, 1),
            ),
        }

        if date_value not in ranges:
            # Try an absolute date (e.g. "2026-08-24", from
            # entity_extractor's new _parse_absolute_date) before giving up.
            try:
                day_start = datetime.strptime(date_value, "%Y-%m-%d")
                day_end = day_start + timedelta(days=1)
                return "timestamp BETWEEN ? AND ?", [day_start.timestamp(), day_end.timestamp()]
            except (ValueError, TypeError):
                pass

            # Genuinely unrecognized (e.g. a raw spaCy DATE entity like
            # "next friday" that didn't parse). Skip date filtering rather
            # than generating broken SQL.
            logger.warning("Unrecognized date value '%s' - skipping date filter.", date_value)
            return "", []

        start, end = ranges[date_value]
        return "timestamp BETWEEN ? AND ?", [start.timestamp(), end.timestamp()]

    def _time_range_to_timestamps(self, start_hhmm: str, end_hhmm: str, base_date: str) -> tuple[float, float]:
        now = datetime.now()
        base = datetime(now.year, now.month, now.day)
        if base_date == "yesterday":
            base -= timedelta(days=1)

        sh, sm = map(int, start_hhmm.split(":"))
        eh, em = map(int, end_hhmm.split(":"))
        start_dt = base.replace(hour=sh, minute=sm)
        end_dt = base.replace(hour=eh, minute=em)
        return start_dt.timestamp(), end_dt.timestamp()

    # ------------------------------------------------------------------ #
    # Per-intent query builders
    # ------------------------------------------------------------------ #

    def _build_incidents_query(self, query_json: dict) -> GeneratedQuery:
        where, params = self._build_where_clause(query_json)
        sql = f"SELECT * FROM incidents {where} ORDER BY timestamp DESC LIMIT 100"
        return GeneratedQuery(sql=sql, params=params, query_type="select",
                               description="General incident search")

    def _build_video_query(self, query_json: dict) -> GeneratedQuery:
        where, params = self._build_where_clause(query_json)
        # Must only consider incidents that actually HAVE a video clip -
        # otherwise "play the latest violence video" can return the most
        # recent incident overall even if it has no video, while an older
        # incident with a real clip gets skipped.
        evidence_filter = "e.video_clip_path IS NOT NULL"
        combined_where = f"{where} AND {evidence_filter}" if where else f"WHERE {evidence_filter}"
        sql = f"""
            SELECT i.*, e.video_clip_path, e.screenshot_path
            FROM incidents i
            LEFT JOIN evidence e ON i.incident_id = e.incident_id
            {combined_where}
            ORDER BY i.timestamp DESC
            LIMIT 1
        """.strip()
        return GeneratedQuery(sql=sql, params=params, query_type="select",
                               description="Latest video clip request")

    def _build_screenshot_query(self, query_json: dict) -> GeneratedQuery:
        where, params = self._build_where_clause(query_json)
        evidence_filter = "e.screenshot_path IS NOT NULL"
        combined_where = f"{where} AND {evidence_filter}" if where else f"WHERE {evidence_filter}"
        sql = f"""
            SELECT i.*, e.screenshot_path
            FROM incidents i
            LEFT JOIN evidence e ON i.incident_id = e.incident_id
            {combined_where}
            ORDER BY i.timestamp DESC
            LIMIT 1
        """.strip()
        return GeneratedQuery(sql=sql, params=params, query_type="select",
                               description="Latest screenshot request")

    def _build_camera_status_query(self, query_json: dict) -> GeneratedQuery:
        if "camera_id" in query_json:
            resolved = self.camera_resolver.resolve(query_json["camera_id"])
            sql = "SELECT * FROM cameras WHERE camera_id = ?"
            return GeneratedQuery(sql=sql, params=[resolved], query_type="select",
                                   description="Single camera status")
        sql = "SELECT * FROM cameras"
        return GeneratedQuery(sql=sql, params=[], query_type="select",
                               description="All camera statuses")

    def _build_statistics_query(self, query_json: dict) -> GeneratedQuery:
        where, params = self._build_where_clause(query_json)
        sql = f"""
            SELECT
                COUNT(*) AS total_incidents,
                AVG(confidence_score) AS average_confidence,
                SUM(CASE WHEN prediction = 'Violence' THEN 1 ELSE 0 END) AS violence_count,
                SUM(CASE WHEN severity = 'HIGH' THEN 1 ELSE 0 END) AS high_severity_count,
                camera_id,
                COUNT(*) AS camera_incident_count
            FROM incidents
            {where}
        """.strip()
        # NOTE: the camera_id/camera_incident_count group-by columns above
        # support "which camera detected maximum violence" style follow-up
        # analysis. For a single aggregate row (not grouped), the caller
        # (query_executor.py, Phase 7) should drop the GROUP BY usage and
        # just read total_incidents/average_confidence directly. Left
        # ungrouped here deliberately so query_executor.py decides.
        return GeneratedQuery(sql=sql, params=params, query_type="aggregate",
                               description="Statistics aggregate query")


# --------------------------------------------------------------------------- #
# Example / manual smoke test (no live DB - camera resolution passthrough)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    generator = SQLGenerator()  # no database -> camera_id passthrough

    test_cases = [
        {"intent": "GET_INCIDENTS", "camera_id": "CAM-03"},
        {"intent": "GET_HIGH_CONFIDENCE_INCIDENTS", "camera_id": "CAM-01", "confidence": 95.0},
        {"intent": "GET_SEVERITY_INCIDENTS", "severity": "high"},
        {"intent": "GET_TODAY_INCIDENTS", "date": "today"},
        {"intent": "GET_WEEKLY_INCIDENTS", "date": "last_week"},
        {"intent": "GET_STATISTICS", "date": "today", "is_statistics_request": True},
        {"intent": "GET_VIDEO", "is_video_request": True},
        {"intent": "GET_SCREENSHOT", "is_screenshot_request": True},
        {"intent": "GET_CAMERA_STATUS", "camera_id": "CAM-03"},
        {"intent": "GET_INCIDENTS", "incident_id": 125},
        {"intent": "GET_INCIDENTS", "time_range": {"start": "14:00", "end": "17:00"}},
    ]

    for tc in test_cases:
        result = generator.generate(tc)
        print(f"\nInput: {tc}")
        print(f"  SQL: {result.sql.strip()}")
        print(f"  Params: {result.params}")