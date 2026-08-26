"""
incident_manager.py  (v2 - consolidated on top of database.py)

Incident Management System for SmartWatch AI Surveillance System.

This version does NOT maintain its own database table. Instead, it is a
thin business-logic layer on top of database.py's Database class, which is
the single source of truth for incidents/evidence/alerts/cameras.

Why this refactor:
    The original v1 of this file created its own flat "incidents" table in
    a separate incidents.db. That meant incident data could live in three
    different places (db/schema.py's `events` table, this file's old
    incidents.db, and database.py's normalized tables). This version
    removes that duplication: IncidentManager now wraps a Database
    instance and adds convenience methods (metadata.json ingestion,
    export, evidence-linking) on top of it.

Responsibilities (Phase 4, re-implemented on the Phase 5 schema):
    - Create / update / delete incidents.
    - Search incidents (by camera, date range, prediction, confidence, severity).
    - Get incident history (paginated).
    - Export incidents (JSON / CSV).
    - View saved evidence.
    - Ingest evidence_manager.py's metadata.json files directly.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Optional

from modules.database import Database

logger = logging.getLogger("smartwatch.incident_manager")


class IncidentManager:
    """
    Usage:
        db = Database(db_path="smartwatch.db")
        incident_mgr = IncidentManager(db)

        # After evidence_manager.trigger():
        incident_mgr.ingest_from_metadata("events/event_004/metadata.json")

        # Search / history / export same as before:
        results = incident_mgr.search_incidents(camera_id="cam_dfcc25d3", min_confidence=0.8)
        recent = incident_mgr.get_incident_history(limit=20)
        incident_mgr.export_incidents("report.csv", format="csv")
    """

    def __init__(self, database: Database):
        self.db = database

    # ------------------------------------------------------------------ #
    # Create (incident + evidence in one call, matching evidence_manager output)
    # ------------------------------------------------------------------ #

    def create_incident(self, incident_id: str, camera_id: str, prediction: str,
                         confidence: float, timestamp: Optional[float] = None,
                         screenshot_path: Optional[str] = None,
                         video_path: Optional[str] = None) -> dict:
        """
        Creates (or updates, if incident_id already exists) an incident and
        its evidence row together. Auto-registers the camera_id if it
        hasn't been seen before, so this never fails due to a missing FK.
        """
        if not self.db.get_camera(camera_id):
            self.db.register_camera(camera_id, camera_name=camera_id)

        existing = self.db.get_incident(incident_id)
        if existing:
            self.db.update_incident(incident_id, prediction=prediction,
                                     confidence_score=confidence)
        else:
            self.db.create_incident(
                camera_id=camera_id, prediction=prediction, confidence_score=confidence,
                incident_id=incident_id, timestamp=timestamp,
            )

        if screenshot_path or video_path:
            self.db.store_evidence(incident_id, screenshot_path=screenshot_path,
                                    video_clip_path=video_path)

        logger.info("Incident upserted: %s (camera=%s)", incident_id, camera_id)
        return self.db.get_full_incident(incident_id)

    def ingest_from_metadata(self, metadata_path: str) -> Optional[dict]:
        """
        Reads a metadata.json file produced by evidence_manager.py and
        creates/updates the matching incident + evidence rows. Safe to call
        twice for the same incident (upserts).
        """
        path = Path(metadata_path)
        if not path.exists():
            logger.warning("metadata.json not found: %s", metadata_path)
            return None

        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        return self.create_incident(
            incident_id=meta["incident_id"],
            camera_id=meta["camera_id"],
            prediction=meta["final_prediction"],
            confidence=meta["confidence_score"],
            timestamp=meta["timestamp"],
            screenshot_path=meta.get("screenshot_path"),
            video_path=meta.get("video_path"),
        )

    def ingest_directory(self, events_dir: str = "events") -> int:
        """Bulk-imports every events/event_XXX/metadata.json found on disk."""
        count = 0
        base = Path(events_dir)
        if not base.exists():
            return 0
        for metadata_file in sorted(base.glob("event_*/metadata.json")):
            if self.ingest_from_metadata(str(metadata_file)):
                count += 1
        logger.info("Ingested %d incidents from %s", count, events_dir)
        return count

    # ------------------------------------------------------------------ #
    # Update / Delete
    # ------------------------------------------------------------------ #

    def update_incident(self, incident_id: str, **fields) -> bool:
        return self.db.update_incident(incident_id, **fields)

    def update_status(self, incident_id: str, alert_status: str) -> bool:
        """
        Convenience for the common case of just changing review status.
        Status lives on the ALERT row (per your Phase 5 schema), so this
        updates the most recent alert for the incident. If no alert exists
        yet, one is created.
        """
        alerts = self.db.get_alerts_for_incident(incident_id)
        if alerts:
            return self.db.update_alert_status(alerts[0]["alert_id"], alert_status)
        self.db.create_alert(incident_id, alert_status=alert_status)
        return True

    def delete_incident(self, incident_id: str, delete_files: bool = False,
                         events_dir: str = "events") -> bool:
        """Deletes the incident (cascades to evidence + alerts in the DB)."""
        deleted = self.db.delete_incident(incident_id)
        if deleted and delete_files:
            incident_dir = Path(events_dir) / incident_id
            if incident_dir.exists():
                import shutil
                shutil.rmtree(incident_dir)
                logger.info("Deleted evidence files for %s", incident_id)
        return deleted

    # ------------------------------------------------------------------ #
    # Read / Search
    # ------------------------------------------------------------------ #

    def get_incident(self, incident_id: str) -> Optional[dict]:
        return self.db.get_full_incident(incident_id)

    def view_evidence(self, incident_id: str) -> Optional[dict]:
        return self.db.retrieve_evidence(incident_id)

    def search_incidents(self, camera_id: Optional[str] = None,
                          prediction: Optional[str] = None,
                          min_confidence: Optional[float] = None,
                          severity: Optional[str] = None,
                          start_date: Optional[float] = None,
                          end_date: Optional[float] = None,
                          limit: int = 100, offset: int = 0) -> list[dict]:
        return self.db.search_incidents(
            camera_id=camera_id, prediction=prediction, min_confidence=min_confidence,
            severity=severity, start_date=start_date, end_date=end_date,
            limit=limit, offset=offset,
        )

    def get_incident_history(self, limit: int = 50, offset: int = 0) -> list[dict]:
        return self.db.get_incident_history(limit=limit, offset=offset)

    def filter_by_camera(self, camera_id: str, limit: int = 100) -> list[dict]:
        return self.search_incidents(camera_id=camera_id, limit=limit)

    def filter_by_date(self, start_date: float, end_date: float, limit: int = 100) -> list[dict]:
        return self.search_incidents(start_date=start_date, end_date=end_date, limit=limit)

    def count_incidents(self, **filters) -> int:
        return len(self.search_incidents(limit=10_000_000, **filters))

    # ------------------------------------------------------------------ #
    # Export
    # ------------------------------------------------------------------ #

    def export_incidents(self, filepath: str, format: str = "json", **filters) -> str:
        incidents = self.search_incidents(limit=10_000_000, **filters)

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        if format == "json":
            with open(path, "w", encoding="utf-8") as f:
                json.dump(incidents, f, indent=2)
        elif format == "csv":
            fieldnames = list(incidents[0].keys()) if incidents else [
                "incident_id", "timestamp", "camera_id", "prediction",
                "confidence_score", "severity",
            ]
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(incidents)
        else:
            raise ValueError(f"Unsupported export format: {format}")

        logger.info("Exported %d incidents to %s (%s)", len(incidents), path, format)
        return str(path)


# --------------------------------------------------------------------------- #
# Example / manual smoke test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import tempfile, os

    logging.basicConfig(level=logging.INFO)

    tmp_db = tempfile.mktemp(suffix=".db")
    database = Database(db_path=tmp_db)
    mgr = IncidentManager(database)

    now = time.time()
    mgr.create_incident("event_001", "cam_dfcc25d3", "Violence", 0.93, timestamp=now - 3600,
                         screenshot_path="events/event_001/screenshot.jpg",
                         video_path="events/event_001/violence_clip.mp4")
    mgr.create_incident("event_002", "cam_b253d158", "Violence", 0.71, timestamp=now - 1800)
    mgr.create_incident("event_003", "cam_dfcc25d3", "Non-Violence", 0.55, timestamp=now - 600)

    print("=== History ===")
    for row in mgr.get_incident_history():
        print(row)

    print()
    print("=== Search: camera=cam_dfcc25d3, min_confidence=0.8 ===")
    for row in mgr.search_incidents(camera_id="cam_dfcc25d3", min_confidence=0.8):
        print(row)

    print()
    print("=== Update status (writes to alerts table) ===")
    mgr.update_status("event_002", "reviewed")
    print(mgr.get_incident("event_002"))

    print()
    print("=== View evidence ===")
    print(mgr.view_evidence("event_001"))

    print()
    print("=== Export ===")
    json_path = tempfile.mktemp(suffix=".json")
    mgr.export_incidents(json_path, format="json")
    print("JSON export exists:", os.path.exists(json_path))

    print()
    print("=== Delete ===")
    print("Deleted:", mgr.delete_incident("event_003"))
    print("Remaining count:", mgr.count_incidents())

    os.remove(tmp_db)
    os.remove(json_path)
    print()
    print("ALL SMOKE TESTS COMPLETED")