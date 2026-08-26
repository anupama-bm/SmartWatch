"""Events REST API Router"""

from typing import Optional, List
from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel

from modules.event_logger import get_event_logger

router = APIRouter()


class EventFilter(BaseModel):
    cam_id: Optional[str] = None
    severity: Optional[str] = None
    event_type: Optional[str] = None
    limit: int = 100
    offset: int = 0


@router.get("/events")
async def list_events(
    cam_id: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    event_type: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    logger = get_event_logger()
    events = logger.get_recent_events(
        limit=limit,
        cam_id=cam_id,
        severity=severity,
        event_type=event_type,
        offset=offset,
    )
    total = logger.get_event_count(cam_id=cam_id, severity=severity, event_type=event_type)
    return {"events": events, "total": total, "limit": limit, "offset": offset}


@router.get("/events/summary")
async def events_summary():
    logger = get_event_logger()
    return logger.get_stats_summary()


@router.get("/events/{event_id}")
async def get_event(event_id: int):
    from db.schema import get_db_sync
    conn = get_db_sync()
    cur = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,))
    row = cur.fetchone()
    conn.close()
    if row is None:
        raise HTTPException(status_code=404, detail="Event not found")
    return dict(row)


@router.get("/heatmap/{cam_id}")
async def get_heatmap(cam_id: str, hour_bin: Optional[int] = Query(None)):
    logger = get_event_logger()
    data = logger.get_heatmap_data(cam_id, hour_bin)
    return {"cam_id": cam_id, "data": data}


@router.get("/violations")
async def list_violations(
    cam_id: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    logger = get_event_logger()
    events = logger.get_recent_events(
        limit=limit,
        cam_id=cam_id,
        event_type="unauthorized_zone_entry",
        offset=offset,
    )
    return {"violations": events, "total": len(events)}


@router.get("/violence-events")
async def list_violence_events(
    cam_id: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
):
    from db.schema import get_db_sync
    conn = get_db_sync()
    params = []
    where_parts = ["event_type = 'violent_pose_detected'"]
    if cam_id:
        where_parts.append("cam_id = ?")
        params.append(cam_id)
    where = "WHERE " + " AND ".join(where_parts)
    cur = conn.execute(
        f"SELECT * FROM events {where} ORDER BY timestamp DESC LIMIT ?",
        params + [limit],
    )
    rows = cur.fetchall()
    conn.close()
    return {"events": [dict(r) for r in rows]}


@router.get("/vpd-tuning-log")
async def get_vpd_log(limit: int = Query(200)):
    from db.schema import get_db_sync
    conn = get_db_sync()
    cur = conn.execute(
        "SELECT * FROM vpd_tuning_log ORDER BY timestamp DESC LIMIT ?", (limit,)
    )
    rows = cur.fetchall()
    conn.close()
    return {"logs": [dict(r) for r in rows]}
