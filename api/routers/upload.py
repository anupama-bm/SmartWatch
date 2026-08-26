"""
api/routers/upload.py — Video upload violence analysis.
Runs PoseViolenceDetector directly. No pipeline dependency.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from loguru import logger

router = APIRouter(tags=["upload"])

_ALLOWED_TYPES = {
    "video/mp4", "video/avi", "video/x-msvideo",
    "video/quicktime", "video/x-matroska", "video/webm",
    "video/mpeg", "video/3gpp",
}
_MAX_FILE_MB = 500

# Load detector once at module level
_detector = None

def _get_detector():
    global _detector
    if _detector is None:
        from modules.pose_violence_detector import PoseViolenceDetector
        _detector = PoseViolenceDetector(
            model_path="yolov8n-pose.pt",
            threshold=0.40,   # lower = more sensitive, raise if too many false alerts
            temporal_window=8,
        )
        logger.info("PoseViolenceDetector loaded for upload analysis")
    return _detector


@router.post("/api/analyse-upload")
async def analyse_upload(file: UploadFile = File(...)) -> JSONResponse:
    """Analyse an uploaded video file for violence and push result to WebSocket."""

    # Validate type
    content_type = file.content_type or ""
    if content_type not in _ALLOWED_TYPES:
        # Also allow if filename ends in a known extension (some browsers send wrong MIME)
        ext = Path(file.filename or "").suffix.lower()
        if ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".3gp"}:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type '{content_type}'. Upload mp4, avi, mov, mkv, or webm.",
            )

    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > _MAX_FILE_MB:
        raise HTTPException(status_code=413, detail=f"File too large ({size_mb:.1f} MB).")

    logger.info("Upload received: {} ({:.1f} MB)", file.filename, size_mb)

    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    tmp_path = None

    try:
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False, prefix="sw_upload_") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        t_start = time.time()
        detector = _get_detector()
        detector.reset()
        result = detector.detect_video(tmp_path, sample_fps=6)
        elapsed = round(time.time() - t_start, 2)

        payload = {
            "violence_detected": result.violence_detected,
            "confidence": round(result.confidence, 4),
            "arm_extension_score": round(result.arm_extension, 4),
            "wrist_velocity_score": round(result.wrist_velocity, 4),
            "proximity_score": round(result.proximity, 4),
            "torso_lean_score": round(result.torso_lean, 4),
            "elbow_raise_score": round(result.elbow_raise, 4),
            "n_persons_detected": result.n_persons,
            "frames_analysed": len(result.frame_scores),
            "peak_frame_score": round(max(result.frame_scores), 4) if result.frame_scores else 0.0,
            "analysis_time_secs": elapsed,
            "source_file": file.filename,
            "event_type": "video_upload_analysis",
            "severity": "CRITICAL" if result.violence_detected else "INFO",
            "timestamp": time.time(),
            "detector": "pose_violence_detector_v1",
        }

        # Push to WebSocket so frontend sees it in real time
        try:
            from api.ws_manager import push_event_to_ws
            push_event_to_ws(payload)
        except Exception as ws_exc:
            logger.warning("WebSocket push failed (result still returned): {}", ws_exc)

        # Log to DB
        if result.violence_detected:
            try:
                from modules.event_logger import get_event_logger
                el = get_event_logger()
                el.log_sync({
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "cam_id": "upload",
                    "event_type": "violent_pose_detected",
                    "object_class": "person",
                    "zone_name": None,
                    "severity": "CRITICAL",
                    "risk_score": round(result.confidence * 100, 2),
                    "risk_reason": (
                        f"Upload: arm_ext={result.arm_extension:.2f} "
                        f"wrist_vel={result.wrist_velocity:.2f} "
                        f"proximity={result.proximity:.2f} "
                        f"persons={result.n_persons}"
                    ),
                    "authorised": False,
                    "track_id": None,
                })
            except Exception as db_exc:
                logger.warning("DB log failed (result still returned): {}", db_exc)

        logger.info(
            "Analysis done: violence={} confidence={:.3f} persons={} time={}s file={}",
            result.violence_detected,
            result.confidence,
            result.n_persons,
            elapsed,
            file.filename,
        )

        return JSONResponse(content=payload)

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Upload analysis failed: {}", exc)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass