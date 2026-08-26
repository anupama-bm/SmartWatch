"""
api/routers/predict_pose.py — POST /predict_pose, accepts an uploaded video,
returns the frame with the highest violence_score.
"""

from __future__ import annotations

import os
import tempfile
from typing import Optional

import cv2
from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import JSONResponse

from modules.violence import P2Detector

router = APIRouter(tags=["violence-p2"])


@router.post("/predict_pose")
async def predict_pose(
    file: UploadFile = File(...),
    zone_name: Optional[str] = Query(default=None),
    cam_id: Optional[str] = Query(default=None),
):
    if not file.filename.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        return JSONResponse(status_code=400, content={"error": "Unsupported file type. Use mp4, avi, mov, or mkv."})

    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return JSONResponse(status_code=400, content={"error": "Could not open video file."})

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        detector = P2Detector(zone_name=zone_name, fps=fps)

        best_result = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = detector.predict_frame(frame)
            if best_result is None or result.violence_score > best_result.violence_score:
                best_result = result

        cap.release()

        if best_result is None:
            return JSONResponse(status_code=400, content={"error": "No readable frames in video."})

        return JSONResponse(content=best_result.to_dict())

    finally:
        os.remove(tmp_path)