"""Incidents REST API Router

PHASE 2 changes (marked below):
    - list_incidents() gained incident_id, sort_by, sort_order query params
      for the Evidence Viewer page's search/sort UI.
    - export_incidents() gained the same incident_id filter, for consistency.
    - New GET /incidents/cameras/list endpoint, so the Evidence Viewer's
      camera filter dropdown can be populated without a separate router.
Everything else is unchanged from what you gave me.
"""

from typing import Optional
from fastapi import APIRouter, Query, HTTPException
from fastapi.responses import FileResponse

from modules.database import Database
from modules.incident_manager import IncidentManager

router = APIRouter()

_db: Optional[Database] = None
_incident_mgr: Optional[IncidentManager] = None


def get_incident_manager() -> IncidentManager:
    """
    Lazy singleton, same pattern as modules.event_logger.get_event_logger().
    NOTE: if your app already creates a shared Database instance somewhere
    (e.g. in main.py at startup), reuse that instead of the db_path below
    so incidents.py isn't opening a second connection to a different file.
    """
    global _db, _incident_mgr
    if _incident_mgr is None:
        _db = Database(db_path="smartwatch.db")
        _incident_mgr = IncidentManager(_db)
    return _incident_mgr


@router.get("/incidents")
async def list_incidents(
    camera_id: Optional[str] = Query(None),
    prediction: Optional[str] = Query(None),
    min_confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    severity: Optional[str] = Query(None),
    start_date: Optional[float] = Query(None),
    end_date: Optional[float] = Query(None),
    incident_id: Optional[str] = Query(None, description="Substring search on incident ID"),  # PHASE 2
    sort_by: str = Query("timestamp", pattern="^(timestamp|confidence_score|confidence|severity|camera_id|incident_id)$"),  # PHASE 2
    sort_order: str = Query("desc", pattern="^(asc|desc)$"),  # PHASE 2
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    mgr = get_incident_manager()
    incidents = mgr.search_incidents(
        camera_id=camera_id,
        prediction=prediction,
        min_confidence=min_confidence,
        severity=severity,
        start_date=start_date,
        end_date=end_date,
        incident_id=incident_id,
        sort_by=sort_by,
        sort_order=sort_order,
        limit=limit,
        offset=offset,
    )
    total = mgr.count_incidents(
        camera_id=camera_id,
        prediction=prediction,
        min_confidence=min_confidence,
        severity=severity,
        start_date=start_date,
        end_date=end_date,
        incident_id=incident_id,
    )
    return {"incidents": incidents, "total": total, "limit": limit, "offset": offset}


# NOTE: this route must stay ABOVE /incidents/{incident_id} below,
# otherwise FastAPI will try to match "export" as an incident_id.
@router.get("/incidents/export")
async def export_incidents(
    format: str = Query("json", pattern="^(json|csv)$"),
    camera_id: Optional[str] = Query(None),
    prediction: Optional[str] = Query(None),
    min_confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    severity: Optional[str] = Query(None),
    start_date: Optional[float] = Query(None),
    end_date: Optional[float] = Query(None),
    incident_id: Optional[str] = Query(None),  # PHASE 2
):
    mgr = get_incident_manager()
    filepath = f"exports/incidents_export.{format}"
    mgr.export_incidents(
        filepath,
        format=format,
        camera_id=camera_id,
        prediction=prediction,
        min_confidence=min_confidence,
        severity=severity,
        start_date=start_date,
        end_date=end_date,
        incident_id=incident_id,
    )
    return FileResponse(
        filepath,
        filename=f"incidents.{format}",
        media_type="application/json" if format == "json" else "text/csv",
    )


# NOTE: also must stay ABOVE /incidents/{incident_id} for the same reason.
@router.get("/incidents/cameras/list")
async def list_incident_cameras():
    """
    PHASE 2: returns the distinct cameras that have ever produced an
    incident, so the Evidence Viewer's camera filter dropdown has real
    options instead of a free-text box. Uses Database.list_cameras()
    directly (already exists in database.py) rather than adding a new
    query method.
    """
    mgr = get_incident_manager()
    return {"cameras": mgr.db.list_cameras()}


@router.get("/incidents/{incident_id}")
async def get_incident(incident_id: str):
    mgr = get_incident_manager()
    incident = mgr.get_incident(incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return incident


@router.delete("/incidents/{incident_id}")
async def delete_incident(incident_id: str, delete_files: bool = Query(False)):
    mgr = get_incident_manager()
    deleted = mgr.delete_incident(incident_id, delete_files=delete_files)
    if not deleted:
        raise HTTPException(status_code=404, detail="Incident not found")
    return {"deleted": True, "incident_id": incident_id}


@router.get("/incidents/{incident_id}/evidence/screenshot")
async def get_incident_screenshot(incident_id: str):
    mgr = get_incident_manager()
    evidence = mgr.view_evidence(incident_id)
    if not evidence or not evidence.get("screenshot_path"):
        raise HTTPException(status_code=404, detail="Screenshot not found for this incident")
    return FileResponse(evidence["screenshot_path"], media_type="image/jpeg")


@router.get("/incidents/{incident_id}/evidence/video")
async def get_incident_video(incident_id: str):
    mgr = get_incident_manager()
    evidence = mgr.view_evidence(incident_id)
    if not evidence or not evidence.get("video_clip_path"):
        raise HTTPException(status_code=404, detail="Video clip not found for this incident")
    return FileResponse(evidence["video_clip_path"], media_type="video/mp4")