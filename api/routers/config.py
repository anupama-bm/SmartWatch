"""Config REST API Router"""
from fastapi import APIRouter
from typing import Any, Dict

router = APIRouter()


@router.get("/config")
async def get_config_api():
    from core.config import get_config
    cfg = get_config()
    safe = {k: v for k, v in cfg.items()}
    if "notifications" in safe:
        n = safe["notifications"]
        if "telegram" in n:
            n["telegram"] = {k: ("***" if k in ["bot_token"] else v)
                            for k, v in n["telegram"].items()}
        if "email" in n:
            n["email"] = {k: ("***" if k == "password" else v)
                         for k, v in n["email"].items()}
    return safe


@router.get("/config/cameras")
async def get_cameras():
    """
    Returns cameras from BOTH config.yaml AND the managed camera registry.
    LiveMonitor uses this to discover all active cameras.
    """
    from core.config import get_config
    from modules.camera_manager import get_camera_registry

    # Static cameras from config.yaml
    static_cams = get_config().get("cameras", [])

    # Dynamic cameras from DB
    try:
        reg = get_camera_registry()
        db_cams = reg.list_cameras()
        # Normalize to match config.yaml structure expected by frontend
        for c in db_cams:
            c.setdefault("fps_limit", 15)
            c.setdefault("resolution", [1280, 720])
            c["source"] = c.get("source_uri") or c["id"]
    except Exception:
        db_cams = []

    # Merge: DB cameras take precedence; no duplicates by id
    static_ids = {c["id"] for c in static_cams}
    merged = list(static_cams)
    for dc in db_cams:
        if dc["id"] not in static_ids:
            merged.append(dc)

    return {"cameras": merged}


@router.get("/system/dry-run-status")
async def dry_run_status():
    from db.schema import get_db_sync
    conn = get_db_sync()
    try:
        cur = conn.execute(
            "SELECT key, value FROM system_config WHERE key IN ('dry_run_active','live_mode','dry_run_completed')"
        )
        rows = {r["key"]: r["value"] for r in cur.fetchall()}
    except Exception:
        rows = {}
    conn.close()
    return rows


@router.post("/system/go-live")
async def go_live(pin: str):
    from fastapi import HTTPException
    if pin != "1234":
        raise HTTPException(status_code=403, detail="Invalid operator PIN")
    from db.schema import get_db_sync
    from datetime import datetime, timezone
    conn = get_db_sync()
    now = datetime.now(timezone.utc).isoformat()
    conn.execute("UPDATE system_config SET value='true', updated_at=? WHERE key='live_mode'", (now,))
    conn.execute("UPDATE system_config SET value='false', updated_at=? WHERE key='dry_run_active'", (now,))
    conn.commit()
    conn.close()
    return {"success": True, "live_mode": True}
