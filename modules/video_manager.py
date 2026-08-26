"""
SmartWatch Video Manager
Multi-threaded camera ingestion with per-camera FrameQueue
"""

import threading
import time
import queue
from typing import Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import cv2
import numpy as np
from loguru import logger

from core.config import get_config


@dataclass
class Frame:
    cam_id: str
    frame: np.ndarray
    timestamp: float
    frame_index: int


@dataclass
class CameraStats:
    cam_id: str
    fps: float = 0.0
    drop_rate: float = 0.0
    uptime_secs: float = 0.0
    is_connected: bool = False
    last_frame_at: float = 0.0
    frames_captured: int = 0
    frames_dropped: int = 0


class FrameQueue:
    """Thread-safe bounded queue with oldest-frame-drop policy."""

    def __init__(self, cam_id: str, maxsize: int = 4):
        self.cam_id = cam_id
        self.maxsize = maxsize
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self.dropped = 0

    def put(self, frame: Frame) -> bool:
        """Put frame, dropping oldest if full."""
        try:
            self._queue.put_nowait(frame)
            return True
        except queue.Full:
            try:
                self._queue.get_nowait()  # Drop oldest
                self.dropped += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(frame)
                return True
            except queue.Full:
                self.dropped += 1
                return False

    def get(self, timeout: float = 0.1) -> Optional[Frame]:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def qsize(self) -> int:
        return self._queue.qsize()


class CaptureThread(threading.Thread):
    """Per-camera capture thread."""

    def __init__(self, cam_config: dict, frame_queue: FrameQueue, stats: CameraStats):
        super().__init__(daemon=True, name=f"Capture-{cam_config['id']}")
        self.cam_id = cam_config["id"]
        self.source = cam_config["source"]
        self.fps_limit = cam_config.get("fps_limit", 15)
        self.resolution = tuple(cam_config.get("resolution", [1280, 720]))
        self.frame_queue = frame_queue
        self.stats = stats
        self._stop_event = threading.Event()
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_index = 0

    def run(self) -> None:
        self.stats.uptime_secs = 0
        start_time = time.time()
        reconnect_delay = 1.0

        while not self._stop_event.is_set():
            self._cap = self._open_capture()
            if self._cap is None or not self._cap.isOpened():
                logger.warning(f"[{self.cam_id}] Cannot open source {self.source}. Retry in {reconnect_delay}s")
                self.stats.is_connected = False
                time.sleep(reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, 30.0)
                continue

            self.stats.is_connected = True
            reconnect_delay = 1.0
            frame_interval = 1.0 / self.fps_limit
            last_frame_time = 0.0

            logger.info(f"[{self.cam_id}] Capture started from {self.source}")

            while not self._stop_event.is_set():
                now = time.time()
                elapsed = now - last_frame_time
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
                    continue

                ret, raw_frame = self._cap.read()
                if not ret:
                    logger.warning(f"[{self.cam_id}] Frame read failed — reconnecting")
                    break

                # Resize to target resolution
                if raw_frame.shape[1] != self.resolution[0] or raw_frame.shape[0] != self.resolution[1]:
                    raw_frame = cv2.resize(raw_frame, self.resolution)

                frame = Frame(
                    cam_id=self.cam_id,
                    frame=raw_frame,
                    timestamp=now,
                    frame_index=self._frame_index,
                )
                self.frame_queue.put(frame)
                self._frame_index += 1
                self.stats.frames_captured += 1
                self.stats.last_frame_at = now
                last_frame_time = now

                # Update stats
                total_time = now - start_time
                self.stats.uptime_secs = total_time
                if total_time > 0:
                    total_frames = self.stats.frames_captured + self.frame_queue.dropped
                    self.stats.fps = self.stats.frames_captured / total_time
                    self.stats.drop_rate = (
                        self.frame_queue.dropped / total_frames if total_frames > 0 else 0.0
                    )

            if self._cap:
                self._cap.release()
                self._cap = None

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        source = self.source
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        try:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                return None
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        except Exception as e:
            logger.error(f"[{self.cam_id}] Failed to open capture: {e}")
            return None

    def stop(self) -> None:
        self._stop_event.set()
        if self._cap:
            self._cap.release()

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Get current frame directly for HLS/MJPEG streaming."""
        if self._cap and self._cap.isOpened():
            ret, frame = self._cap.read()
            if ret:
                return frame
        return None


class VideoManager:
    """Manages all camera capture threads and frame queues."""

    def __init__(self):
        self.config = get_config()
        self.frame_queues: Dict[str, FrameQueue] = {}
        self.capture_threads: Dict[str, CaptureThread] = {}
        self.camera_stats: Dict[str, CameraStats] = {}
        self._initialized = False

    def initialize(self) -> None:
        cameras = self.config.get("cameras", [])
        for cam in cameras:
            if not cam.get("enabled", True):
                continue
            cam_id = cam["id"]
            fq = FrameQueue(cam_id, maxsize=4)
            stats = CameraStats(cam_id=cam_id)
            thread = CaptureThread(cam, fq, stats)
            self.frame_queues[cam_id] = fq
            self.capture_threads[cam_id] = thread
            self.camera_stats[cam_id] = stats
            logger.info(f"Registered camera: {cam_id} ({cam['name']})")

        self._initialized = True

    def start_all(self) -> None:
        if not self._initialized:
            self.initialize()
        for cam_id, thread in self.capture_threads.items():
            thread.start()
            logger.info(f"Started capture thread for {cam_id}")

    def stop_all(self) -> None:
        for cam_id, thread in self.capture_threads.items():
            thread.stop()
            logger.info(f"Stopped capture thread for {cam_id}")

    def get_frame_queue(self, cam_id: str) -> Optional[FrameQueue]:
        return self.frame_queues.get(cam_id)

    def get_all_queues(self) -> Dict[str, FrameQueue]:
        return self.frame_queues

    def get_stats(self) -> Dict[str, dict]:
        result = {}
        for cam_id, stats in self.camera_stats.items():
            drop_rate = 0.0
            if cam_id in self.frame_queues:
                total = stats.frames_captured + self.frame_queues[cam_id].dropped
                if total > 0:
                    drop_rate = self.frame_queues[cam_id].dropped / total

            result[cam_id] = {
                "cam_id": cam_id,
                "fps": round(stats.fps, 1),
                "drop_rate": round(drop_rate, 3),
                "uptime_secs": round(stats.uptime_secs, 1),
                "is_connected": stats.is_connected,
                "frames_captured": stats.frames_captured,
                "frames_dropped": self.frame_queues[cam_id].dropped if cam_id in self.frame_queues else 0,
            }
        return result

    def get_latest_jpeg(self, cam_id: str) -> Optional[bytes]:
        """Get JPEG-encoded latest frame for MJPEG streaming."""
        thread = self.capture_threads.get(cam_id)
        if thread and thread._cap and thread._cap.isOpened():
            ret, frame = thread._cap.read()
            if ret:
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                return buf.tobytes()
        return None


# Singleton
_video_manager: Optional[VideoManager] = None


def get_video_manager() -> VideoManager:
    global _video_manager
    if _video_manager is None:
        _video_manager = VideoManager()
    return _video_manager
