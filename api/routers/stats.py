"""System Stats REST API Router"""
from fastapi import APIRouter
from modules.event_logger import get_event_logger
from api.ws_manager import get_ws_manager

router = APIRouter()


@router.get("/stats")
async def system_stats():
    from modules.video_manager import get_video_manager
    vm = get_video_manager()
    el = get_event_logger()
    ws = get_ws_manager()

    cam_stats = vm.get_stats()
    event_summary = el.get_stats_summary()
    ws_conns = ws.get_connection_count()

    # Flag cameras with >20% drop rate
    for cam_id, s in cam_stats.items():
        s["high_drop_warning"] = s["drop_rate"] > 0.20

    return {
        "cameras": cam_stats,
        "events": event_summary,
        "websocket": ws_conns,
    }


@router.get("/stats/cameras")
async def camera_stats():
    from modules.video_manager import get_video_manager
    vm = get_video_manager()
    return {"cameras": vm.get_stats()}
