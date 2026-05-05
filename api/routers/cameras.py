"""Cameras & Video REST API Router"""

import os
from typing import Optional
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from modules.camera_manager import get_camera_registry
from modules.analysis_engine import get_analysis_pipeline

router = APIRouter()

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))


class CameraCreate(BaseModel):
    name: str
    source_type: str = "upload"  # upload | rtsp | webcam
    source_uri: Optional[str] = None
    camera_id: Optional[str] = None


class CameraUpdate(BaseModel):
    name: Optional[str] = None
    enabled: Optional[bool] = None


# ─── Camera CRUD ────────────────────────────────────────────────────────────

@router.get("/cameras")
async def list_cameras():
    reg = get_camera_registry()
    return {"cameras": reg.list_cameras()}


@router.post("/cameras")
async def create_camera(body: CameraCreate):
    reg = get_camera_registry()
    success, msg, cam = reg.create_camera(
        name=body.name,
        source_type=body.source_type,
        source_uri=body.source_uri,
        camera_id=body.camera_id,
    )
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    return {"success": True, "camera": cam}


@router.get("/cameras/{cam_id}")
async def get_camera(cam_id: str):
    reg = get_camera_registry()
    cam = reg.get_camera(cam_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    return cam


@router.patch("/cameras/{cam_id}")
async def update_camera(cam_id: str, body: CameraUpdate):
    reg = get_camera_registry()
    if not reg.get_camera(cam_id):
        raise HTTPException(status_code=404, detail="Camera not found")
    reg.update_camera(cam_id, name=body.name, enabled=body.enabled)
    return {"success": True}


@router.delete("/cameras/{cam_id}")
async def delete_camera(cam_id: str):
    reg = get_camera_registry()
    if not reg.get_camera(cam_id):
        raise HTTPException(status_code=404, detail="Camera not found")
    ok, msg = reg.delete_camera(cam_id)
    return {"success": ok, "message": msg}


# ─── Video Upload ────────────────────────────────────────────────────────────

@router.post("/cameras/{cam_id}/videos")
async def upload_video(cam_id: str, file: UploadFile = File(...)):
    """Upload a video file for a camera. Triggers automatic analysis."""
    reg = get_camera_registry()
    if not reg.get_camera(cam_id):
        raise HTTPException(status_code=404, detail="Camera not found")

    # Read file into memory (chunked)
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Max: {MAX_UPLOAD_MB} MB"
        )

    ok, msg, video = reg.save_video(cam_id, content, file.filename or "upload.mp4")
    if not ok:
        raise HTTPException(status_code=400, detail=msg)

    # Auto-trigger analysis
    pipeline = get_analysis_pipeline()
    job_id = pipeline.submit_video(video["id"], cam_id, video["file_path"])

    return {
        "success": True,
        "video": video,
        "analysis_job_id": job_id,
        "message": f"Video uploaded and analysis queued (job #{job_id})",
    }


@router.get("/cameras/{cam_id}/videos")
async def list_camera_videos(cam_id: str):
    reg = get_camera_registry()
    if not reg.get_camera(cam_id):
        raise HTTPException(status_code=404, detail="Camera not found")
    return {"videos": reg.list_videos(cam_id)}


@router.delete("/cameras/{cam_id}/videos/{video_id}")
async def delete_video(cam_id: str, video_id: int):
    reg = get_camera_registry()
    ok, msg = reg.delete_video(video_id)
    if not ok:
        raise HTTPException(status_code=404, detail=msg)
    return {"success": True}


# ─── Video Streaming (zero-lag looping) ──────────────────────────────────────

@router.get("/cameras/{cam_id}/videos/{video_id}/stream")
async def stream_video(cam_id: str, video_id: int, request: Request = None):
    """
    HTTP Range-aware video streaming.
    Range support is REQUIRED for browser loop=true to work:
    when video ends, browser sends Range: bytes=0- to restart — 
    without range support it gets a plain 200 and cannot seek back to 0.
    """
    reg = get_camera_registry()
    path = reg.get_video_path(video_id)
    if not path:
        raise HTTPException(status_code=404, detail="Video not found or file missing")

    file_path = Path(path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Video file missing from disk")

    file_size = file_path.stat().st_size
    ext = file_path.suffix.lower().lstrip(".")
    content_type_map = {
        "mp4": "video/mp4",
        "avi": "video/x-msvideo",
        "mkv": "video/x-matroska",
        "mov": "video/quicktime",
        "webm": "video/webm",
        "m4v": "video/mp4",
    }
    content_type = content_type_map.get(ext, "video/mp4")

    # Parse Range header (e.g. "bytes=0-", "bytes=1024-2047")
    range_header = request.headers.get("range") if request else None

    if range_header:
        try:
            ranges = range_header.replace("bytes=", "").split("-")
            start = int(ranges[0]) if ranges[0] else 0
            end = int(ranges[1]) if len(ranges) > 1 and ranges[1] else file_size - 1
        except (ValueError, IndexError):
            start, end = 0, file_size - 1
    else:
        start, end = 0, file_size - 1

    end = min(end, file_size - 1)
    chunk_size = end - start + 1

    def iter_file(s: int, e: int):
        with open(file_path, "rb") as f:
            f.seek(s)
            remaining = e - s + 1
            while remaining > 0:
                read_size = min(65536, remaining)  # 64KB chunks
                data = f.read(read_size)
                if not data:
                    break
                yield data
                remaining -= len(data)

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_size),
        "Content-Type": content_type,
        "Cache-Control": "no-cache",
        "Content-Disposition": "inline",
    }

    status_code = 206 if range_header else 200
    return StreamingResponse(
        iter_file(start, end),
        status_code=status_code,
        headers=headers,
        media_type=content_type,
    )


@router.get("/cameras/{cam_id}/videos/{video_id}/download")
async def download_video(cam_id: str, video_id: int):
    reg = get_camera_registry()
    video = reg.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    path = reg.get_video_path(video_id)
    if not path:
        raise HTTPException(status_code=404, detail="File not found on disk")
    return FileResponse(
        path=path,
        filename=video["original_name"],
        media_type="application/octet-stream",
    )


# ─── Analysis ────────────────────────────────────────────────────────────────

@router.post("/cameras/{cam_id}/videos/{video_id}/analyze")
async def trigger_analysis(cam_id: str, video_id: int):
    """Manually trigger analysis of an already-uploaded video."""
    reg = get_camera_registry()
    path = reg.get_video_path(video_id)
    if not path:
        raise HTTPException(status_code=404, detail="Video not found")
    pipeline = get_analysis_pipeline()
    job_id = pipeline.submit_video(video_id, cam_id, path)
    return {"success": True, "analysis_job_id": job_id}


@router.get("/analysis/jobs/{job_id}")
async def get_analysis_job(job_id: int):
    pipeline = get_analysis_pipeline()
    job = pipeline.get_job_status(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/analysis/jobs/{job_id}/results")
async def get_analysis_results(job_id: int, limit: int = Query(200, le=1000)):
    pipeline = get_analysis_pipeline()
    results = pipeline.get_results(job_id, limit)
    return {"job_id": job_id, "results": results, "count": len(results)}


@router.get("/analysis/jobs")
async def list_analysis_jobs(cam_id: Optional[str] = Query(None), limit: int = Query(50)):
    from db.schema import get_db_sync
    conn = get_db_sync()
    if cam_id:
        rows = conn.execute(
            "SELECT * FROM analysis_jobs WHERE cam_id = ? ORDER BY id DESC LIMIT ?",
            (cam_id, limit)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM analysis_jobs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    conn.close()
    return {"jobs": [dict(r) for r in rows]}