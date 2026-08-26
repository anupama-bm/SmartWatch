"""
analyze_upload.py — Violence analysis for uploaded video files.

This module is called by main.py when a user uploads a video through
the frontend. It runs PoseViolenceDetector on the uploaded file and
returns a result dict that main.py can broadcast via WebSocket.

Integration into main.py
------------------------
Find where uploaded videos are handled (look for upload route or
file-save logic) and call:

    from analyze_upload import analyze_uploaded_video
    result = analyze_uploaded_video(saved_file_path, camera_id="upload")
    # then broadcast result via your existing WebSocket emit

The result dict matches the existing alert payload schema exactly.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Path to your pose weights — adjust if not in project root
_DEFAULT_MODEL_PATH = "yolov8n-pose.pt"

# Singleton detector (loaded once, reused for every upload)
_detector = None


def _get_detector(model_path: str = _DEFAULT_MODEL_PATH):
    """Return cached PoseViolenceDetector, loading on first call."""
    global _detector
    if _detector is None:
        from modules.pose_violence_detector import PoseViolenceDetector
        logger.info("Loading PoseViolenceDetector from %s …", model_path)
        _detector = PoseViolenceDetector(
            model_path=model_path,
            threshold=0.45,
            temporal_window=8,
        )
        logger.info("PoseViolenceDetector ready.")
    return _detector


def analyze_uploaded_video(
    video_path: str | Path,
    camera_id: str = "upload",
    model_path: str = _DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Analyse an uploaded video file for violence.

    Args:
        video_path:  Path to the saved video file.
        camera_id:   Identifier to include in the alert payload.
        model_path:  Path to yolov8n-pose.pt weights.

    Returns:
        Alert payload dict compatible with the existing WebSocket schema.
        Always returns a dict even on error (violence_detected=False).
    """
    video_path = Path(video_path)
    t_start = time.time()

    if not video_path.exists():
        logger.error("analyze_uploaded_video: file not found: %s", video_path)
        return _error_payload(camera_id, "File not found")

    try:
        detector = _get_detector(model_path)
        detector.reset()   # clear temporal state between uploads
        result = detector.detect_video(str(video_path), sample_fps=8)
    except Exception as exc:
        logger.exception("analyze_uploaded_video: inference failed: %s", exc)
        return _error_payload(camera_id, str(exc))

    elapsed = round(time.time() - t_start, 2)
    payload = result.to_alert_payload()
    payload.update({
        "camera_id": camera_id,
        "source_file": video_path.name,
        "analysis_time_secs": elapsed,
        "timestamp": time.time(),
    })

    level = "CRITICAL" if result.violence_detected else "INFO"
    logger.log(
        logging.CRITICAL if result.violence_detected else logging.INFO,
        "Violence analysis: %s | confidence=%.3f | persons=%d | file=%s | %.1fs",
        "VIOLENCE DETECTED" if result.violence_detected else "No violence",
        result.confidence,
        result.n_persons,
        video_path.name,
        elapsed,
    )

    return payload


def _error_payload(camera_id: str, reason: str) -> dict[str, Any]:
    return {
        "violence_detected": False,
        "confidence": 0.0,
        "camera_id": camera_id,
        "timestamp": time.time(),
        "error": reason,
        "detector": "pose_violence_detector_v1",
    }