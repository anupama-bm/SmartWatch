"""
SmartWatch Camera Manager (Feature 1)
Manages logical camera entries and associated uploaded video files.
Supports: upload | rtsp | webcam source types
Video formats: mp4, avi, mkv, mov, webm
"""

import os
import uuid
import json
import shutil
import threading
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from datetime import datetime, timezone
from loguru import logger

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "data/videos")
ALLOWED_FORMATS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}
MAX_FILE_SIZE_MB = 2048  # 2 GB


def _ensure_upload_dir():
    Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)


def _probe_video(file_path: str) -> dict:
    """Extract video metadata using cv2 (no ffprobe needed)."""
    try:
        import cv2
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            return {}
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        duration = frame_count / fps if fps > 0 else 0
        return {
            "fps": round(fps, 2),
            "width": width,
            "height": height,
            "duration_secs": round(duration, 2),
            "frame_count": int(frame_count),
        }
    except Exception as e:
        logger.warning(f"Video probe failed: {e}")
        return {}


class CameraRegistry:
    """CRUD operations for cameras and their associated videos."""

    def __init__(self):
        _ensure_upload_dir()

    # ─── Camera CRUD ──────────────────────────────────────────────────

    def create_camera(
        self,
        name: str,
        source_type: str = "upload",
        source_uri: Optional[str] = None,
        camera_id: Optional[str] = None,
    ) -> Tuple[bool, str, Optional[dict]]:
        """Create a new logical camera entry."""
        from db.schema import get_db_sync
        cam_id = camera_id or f"cam_{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()
        conn = get_db_sync()
        try:
            conn.execute(
                "INSERT INTO cameras (id, name, source_type, source_uri, enabled, created_at) VALUES (?, ?, ?, ?, 1, ?)",
                (cam_id, name.strip(), source_type, source_uri, now)
            )
            conn.commit()
            conn.close()
            logger.info(f"Camera created: {cam_id} ({name})")
            return True, "Camera created", self.get_camera(cam_id)
        except Exception as e:
            conn.close()
            if "UNIQUE" in str(e):
                return False, f"Camera ID '{cam_id}' already exists", None
            return False, str(e), None

    def get_camera(self, cam_id: str) -> Optional[dict]:
        from db.schema import get_db_sync
        conn = get_db_sync()
        row = conn.execute("SELECT * FROM cameras WHERE id = ?", (cam_id,)).fetchone()
        conn.close()
        if not row:
            return None
        d = dict(row)
        d["video_count"] = self._count_videos(cam_id)
        d["latest_video"] = self._get_latest_video(cam_id)
        return d

    def list_cameras(self) -> List[dict]:
        from db.schema import get_db_sync
        conn = get_db_sync()
        rows = conn.execute("SELECT * FROM cameras ORDER BY created_at DESC").fetchall()
        conn.close()
        result = []
        for row in rows:
            d = dict(row)
            d["video_count"] = self._count_videos(d["id"])
            d["latest_video"] = self._get_latest_video(d["id"])
            result.append(d)
        return result

    def update_camera(self, cam_id: str, name: str = None, enabled: bool = None) -> bool:
        from db.schema import get_db_sync
        conn = get_db_sync()
        updates = []
        params = []
        if name is not None:
            updates.append("name = ?"); params.append(name)
        if enabled is not None:
            updates.append("enabled = ?"); params.append(int(enabled))
        if not updates:
            conn.close()
            return True
        params.append(cam_id)
        conn.execute(f"UPDATE cameras SET {', '.join(updates)} WHERE id = ?", params)
        conn.commit()
        conn.close()
        return True

    def delete_camera(self, cam_id: str) -> Tuple[bool, str]:
        from db.schema import get_db_sync
        # Remove video files
        cam_dir = Path(UPLOAD_DIR) / cam_id
        if cam_dir.exists():
            shutil.rmtree(cam_dir, ignore_errors=True)
        conn = get_db_sync()
        conn.execute("DELETE FROM cameras WHERE id = ?", (cam_id,))
        conn.commit()
        conn.close()
        return True, "Camera deleted"

    # ─── Video management ─────────────────────────────────────────────

    def save_video(
        self,
        cam_id: str,
        filename_bytes: bytes,
        original_name: str,
    ) -> Tuple[bool, str, Optional[dict]]:
        """Save uploaded video bytes to disk and register in DB."""
        from db.schema import get_db_sync

        # Validate extension
        ext = Path(original_name).suffix.lower()
        if ext not in ALLOWED_FORMATS:
            return False, f"Unsupported format '{ext}'. Allowed: {', '.join(ALLOWED_FORMATS)}", None

        # Validate camera exists
        if not self.get_camera(cam_id):
            return False, f"Camera '{cam_id}' not found", None

        # Save file
        cam_dir = Path(UPLOAD_DIR) / cam_id
        cam_dir.mkdir(parents=True, exist_ok=True)
        unique_name = f"{uuid.uuid4().hex}{ext}"
        file_path = cam_dir / unique_name

        try:
            file_path.write_bytes(filename_bytes)
        except Exception as e:
            return False, f"Failed to save file: {e}", None

        file_size = len(filename_bytes)
        now = datetime.now(timezone.utc).isoformat()

        # Probe metadata
        meta = _probe_video(str(file_path))

        conn = get_db_sync()
        try:
            cur = conn.execute(
                """INSERT INTO uploaded_videos
                   (cam_id, filename, original_name, file_path, file_size,
                    duration_secs, format, width, height, fps, uploaded_at, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ready')""",
                (
                    cam_id, unique_name, original_name, str(file_path),
                    file_size, meta.get("duration_secs"), ext.lstrip("."),
                    meta.get("width"), meta.get("height"), meta.get("fps"), now,
                )
            )
            video_id = cur.lastrowid
            conn.commit()
            conn.close()
        except Exception as e:
            conn.close()
            file_path.unlink(missing_ok=True)
            return False, str(e), None

        logger.info(f"Video saved: {cam_id}/{unique_name} ({file_size / 1024:.1f} KB)")
        return True, "Video uploaded", {
            "id": video_id,
            "cam_id": cam_id,
            "filename": unique_name,
            "original_name": original_name,
            "file_path": str(file_path),
            "file_size": file_size,
            **meta,
        }

    def list_videos(self, cam_id: Optional[str] = None) -> List[dict]:
        from db.schema import get_db_sync
        conn = get_db_sync()
        if cam_id:
            rows = conn.execute(
                "SELECT * FROM uploaded_videos WHERE cam_id = ? ORDER BY uploaded_at DESC",
                (cam_id,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM uploaded_videos ORDER BY uploaded_at DESC"
            ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_video(self, video_id: int) -> Optional[dict]:
        from db.schema import get_db_sync
        conn = get_db_sync()
        row = conn.execute(
            "SELECT * FROM uploaded_videos WHERE id = ?", (video_id,)
        ).fetchone()
        conn.close()
        return dict(row) if row else None

    def delete_video(self, video_id: int) -> Tuple[bool, str]:
        from db.schema import get_db_sync
        video = self.get_video(video_id)
        if not video:
            return False, "Video not found"
        try:
            Path(video["file_path"]).unlink(missing_ok=True)
        except Exception:
            pass
        conn = get_db_sync()
        conn.execute("DELETE FROM uploaded_videos WHERE id = ?", (video_id,))
        conn.commit()
        conn.close()
        return True, "Video deleted"

    def get_video_path(self, video_id: int) -> Optional[str]:
        v = self.get_video(video_id)
        if v and Path(v["file_path"]).exists():
            return v["file_path"]
        return None

    def _count_videos(self, cam_id: str) -> int:
        from db.schema import get_db_sync
        conn = get_db_sync()
        n = conn.execute(
            "SELECT COUNT(*) FROM uploaded_videos WHERE cam_id = ?", (cam_id,)
        ).fetchone()[0]
        conn.close()
        return n

    def _get_latest_video(self, cam_id: str) -> Optional[dict]:
        from db.schema import get_db_sync
        conn = get_db_sync()
        row = conn.execute(
            "SELECT id, original_name, uploaded_at, status FROM uploaded_videos WHERE cam_id = ? ORDER BY uploaded_at DESC LIMIT 1",
            (cam_id,)
        ).fetchone()
        conn.close()
        return dict(row) if row else None


# Singleton
_registry: Optional[CameraRegistry] = None


def get_camera_registry() -> CameraRegistry:
    global _registry
    if _registry is None:
        _registry = CameraRegistry()
    return _registry
