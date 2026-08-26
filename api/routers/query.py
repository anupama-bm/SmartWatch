"""Query REST API Router"""

import tempfile, os
from typing import Optional
from fastapi import APIRouter, Query, UploadFile, File
from pydantic import BaseModel

from modules.query_engine import get_query_engine, get_voice_handler, get_rule_parser

router = APIRouter()


class RuleCreate(BaseModel):
    raw_text: str


@router.get("/query")
async def search_events(
    q: str = Query(..., min_length=1),
    cam_id: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    event_type: Optional[str] = Query(None),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    limit: int = Query(20, ge=1, le=200),
):
    qe = get_query_engine()
    return qe.search(
        query=q,
        limit=limit,
        cam_id=cam_id,
        severity=severity,
        event_type=event_type,
        date_from=date_from,
        date_to=date_to,
    )


@router.post("/query/voice")
async def voice_query(audio: UploadFile = File(...)):
    audio_bytes = await audio.read()
    vh = get_voice_handler()
    text = vh.transcribe_bytes(audio_bytes)
    if text is None:
        return {"error": "Transcription failed", "text": None, "results": []}
    qe = get_query_engine()
    results = qe.search(text)
    return {"text": text, **results}


@router.get("/rules")
async def list_rules():
    rp = get_rule_parser()
    return {"rules": rp.get_rules()}


@router.post("/rules")
async def create_rule(rule: RuleCreate):
    rp = get_rule_parser()
    parsed = rp.parse(rule.raw_text)
    rule_id = rp.save_rule(parsed)
    return {"success": True, "rule_id": rule_id, "parsed": parsed}


@router.post("/rules/parse-preview")
async def preview_rule(rule: RuleCreate):
    rp = get_rule_parser()
    parsed = rp.parse(rule.raw_text)
    return {"parsed": parsed}


@router.patch("/rules/{rule_id}/toggle")
async def toggle_rule(rule_id: int, enabled: bool = Query(...)):
    rp = get_rule_parser()
    rp.toggle_rule(rule_id, enabled)
    return {"success": True, "rule_id": rule_id, "enabled": enabled}


@router.delete("/rules/{rule_id}")
async def delete_rule(rule_id: int):
    rp = get_rule_parser()
    rp.delete_rule(rule_id)
    return {"success": True}
