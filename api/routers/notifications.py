"""Notifications REST API Router"""
from fastapi import APIRouter
from modules.notifier import get_notifier

router = APIRouter()


@router.get("/notifications/queue")
async def notification_queue():
    notifier = get_notifier()
    return {"queue": notifier.get_retry_queue_status()}


@router.post("/notifications/test")
async def send_test_notification():
    notifier = get_notifier()
    return notifier.send_test_alert()


@router.get("/notifications/log")
async def notification_log(limit: int = 100):
    from db.schema import get_db_sync
    conn = get_db_sync()
    cur = conn.execute(
        "SELECT * FROM notification_log ORDER BY id DESC LIMIT ?", (limit,)
    )
    rows = cur.fetchall()
    conn.close()
    return {"logs": [dict(r) for r in rows]}
