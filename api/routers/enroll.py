"""Enrollment REST API Router - iPhone Face ID style"""

from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from modules.enrollment import get_enrollment_manager

router = APIRouter()


class EnrollFrameRequest(BaseModel):
    session_id: str
    jpeg_b64: str


class FinalizeEnrollRequest(BaseModel):
    session_id: str
    label: str
    role: str = "visitor"


@router.post("/enroll/face/start")
async def start_enrollment():
    manager = get_enrollment_manager()
    session_id = manager.create_session()
    return {
        "session_id": session_id,
        "angles_required": 8,
        "instructions": "Position your face in the oval to begin",
    }


@router.post("/enroll/face/frame")
async def process_frame(req: EnrollFrameRequest):
    """
    Receives base64 JPEG WebRTC frames.
    Returns liveness/angle guidance within 30ms.
    """
    manager = get_enrollment_manager()
    result = manager.process_frame(req.session_id, req.jpeg_b64)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@router.get("/enroll/face/session/{session_id}")
async def get_session(session_id: str):
    manager = get_enrollment_manager()
    state = manager.get_session_state(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return state


@router.post("/enroll/face/finalize")
async def finalize_enrollment(req: FinalizeEnrollRequest):
    manager = get_enrollment_manager()
    success, msg, entity_id = manager.finalize_enrollment(
        req.session_id, req.label, req.role
    )
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    return {
        "success": True,
        "entity_id": entity_id,
        "label": req.label,
        "role": req.role,
        "message": msg,
    }


@router.delete("/enroll/face/session/{session_id}")
async def cancel_enrollment(session_id: str):
    manager = get_enrollment_manager()
    manager.cleanup_stale_sessions(max_age_secs=0)  # Force cleanup
    return {"success": True, "session_id": session_id}
