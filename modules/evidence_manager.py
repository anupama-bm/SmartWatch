"""
evidence_manager.py

Evidence Collection System for SmartWatch AI Surveillance System.

Responsibilities (Phase 3):
    - On violence alert: automatically save a screenshot, a video clip
      spanning 10s BEFORE and 10s AFTER the detection moment, a timestamp,
      camera ID, and prediction confidence.
    - Store everything under events/event_XXX/ as:
          screenshot.jpg
          violence_clip.mp4
          metadata.json

Design notes:
    This module is self-contained and includes its own rolling per-camera
    frame buffer (FrameRingBuffer). If your camera loop / video_manager.py
    already buffers frames elsewhere, you can skip FrameRingBuffer and feed
    EvidenceManager.trigger() a list of frames directly instead — the two
    entry points (register_frame + trigger) are independent of each other.

    Capturing "10s after" requires continuing to collect frames AFTER the
    alert fires, which happens in real time as your camera loop keeps
    calling register_frame(). EvidenceManager tracks "pending" captures
    internally and finalizes (writes video + metadata) once enough
    post-alert frames have arrived.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Optional

import cv2
import numpy as np

logger = logging.getLogger("smartwatch.evidence_manager")


# --------------------------------------------------------------------------- #
# Frame buffering
# --------------------------------------------------------------------------- #

@dataclass
class TimestampedFrame:
    timestamp: float          # time.time() when frame was captured
    frame: np.ndarray         # BGR frame (as OpenCV provides)


class FrameRingBuffer:
    """
    Rolling buffer of recent frames for ONE camera, used to reconstruct the
    "10 seconds before" portion of an evidence clip.

    Sized by estimated fps * pre_seconds. If your camera's real fps varies,
    this is approximate — the buffer trims by wall-clock timestamp as well,
    so it self-corrects even if fps estimation is imperfect.
    """

    def __init__(self, camera_id: str, pre_seconds: int = 10, assumed_fps: int = 15):
        self.camera_id = camera_id
        self.pre_seconds = pre_seconds
        self._buffer: Deque[TimestampedFrame] = deque(maxlen=assumed_fps * pre_seconds * 2)
        self._lock = threading.Lock()

    def push(self, frame: np.ndarray, timestamp: Optional[float] = None) -> None:
        ts = timestamp if timestamp is not None else time.time()
        with self._lock:
            self._buffer.append(TimestampedFrame(timestamp=ts, frame=frame))
            self._trim_old(ts)

    def _trim_old(self, now: float) -> None:
        cutoff = now - self.pre_seconds
        while self._buffer and self._buffer[0].timestamp < cutoff:
            self._buffer.popleft()

    def snapshot(self) -> list[TimestampedFrame]:
        """Returns a COPY of the current buffer contents (does not clear it)."""
        with self._lock:
            return list(self._buffer)

    def latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._buffer[-1].frame if self._buffer else None


# --------------------------------------------------------------------------- #
# Pending capture (tracks post-alert frame collection in progress)
# --------------------------------------------------------------------------- #

@dataclass
class PendingCapture:
    incident_id: str
    camera_id: str
    triggered_at: float
    confidence: float
    prediction: str
    pre_frames: list[TimestampedFrame]
    post_seconds: int
    post_frames: list[TimestampedFrame] = field(default_factory=list)
    finalized: bool = False

    def is_ready_to_finalize(self, now: float) -> bool:
        return not self.finalized and (now - self.triggered_at) >= self.post_seconds


# --------------------------------------------------------------------------- #
# Evidence Manager
# --------------------------------------------------------------------------- #

class EvidenceManager:
    """
    Usage:
        evidence_mgr = EvidenceManager(base_dir="events")

        # In your camera read loop, for every frame:
        evidence_mgr.register_frame(camera_id, frame)

        # When FPSS fires an alert:
        incident_id = evidence_mgr.trigger(
            camera_id=camera_id,
            confidence=result.final_confidence,
            prediction=result.final_decision,
        )

        # Periodically (e.g. once per loop iteration, or on a background
        # timer), call this to finalize any captures whose 10s-after window
        # has completed:
        evidence_mgr.finalize_ready_captures()
    """

    def __init__(self, base_dir: str = "events", pre_seconds: int = 10,
                 post_seconds: int = 10, assumed_fps: int = 15,
                 video_fourcc: str = "mp4v"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.pre_seconds = pre_seconds
        self.post_seconds = post_seconds
        self.assumed_fps = assumed_fps
        self.video_fourcc = video_fourcc

        self._buffers: dict[str, FrameRingBuffer] = {}
        self._pending: dict[str, PendingCapture] = {}  # incident_id -> PendingCapture
        self._lock = threading.Lock()
        self._incident_counter = self._recover_incident_counter()

    # ------------------------------------------------------------------ #
    # Incident ID management
    # ------------------------------------------------------------------ #

    def _recover_incident_counter(self) -> int:
        """
        On startup, scan existing events/event_XXX folders so incident
        numbering continues correctly instead of restarting from 0 and
        potentially overwriting old evidence.
        """
        max_n = 0
        if self.base_dir.exists():
            for child in self.base_dir.iterdir():
                if child.is_dir() and child.name.startswith("event_"):
                    suffix = child.name.replace("event_", "")
                    if suffix.isdigit():
                        max_n = max(max_n, int(suffix))
        return max_n

    def _next_incident_id(self) -> str:
        with self._lock:
            self._incident_counter += 1
            return f"event_{self._incident_counter:03d}"

    # ------------------------------------------------------------------ #
    # Frame ingestion
    # ------------------------------------------------------------------ #

    def register_frame(self, camera_id: str, frame: np.ndarray,
                        timestamp: Optional[float] = None) -> None:
        """Call this for every frame read from a camera, regardless of prediction."""
        ts = timestamp if timestamp is not None else time.time()

        if camera_id not in self._buffers:
            self._buffers[camera_id] = FrameRingBuffer(
                camera_id, pre_seconds=self.pre_seconds, assumed_fps=self.assumed_fps
            )
        self._buffers[camera_id].push(frame, ts)

        # Feed any in-progress post-alert captures for this camera.
        with self._lock:
            for capture in self._pending.values():
                if capture.camera_id == camera_id and not capture.finalized:
                    capture.post_frames.append(TimestampedFrame(timestamp=ts, frame=frame))

    # ------------------------------------------------------------------ #
    # Trigger (called when FPSS fires an alert)
    # ------------------------------------------------------------------ #

    def trigger(self, camera_id: str, confidence: float, prediction: str,
                extra_metadata: Optional[dict] = None) -> str:
        """
        Starts evidence capture for a new incident. Saves the screenshot
        immediately (using the most recent frame). The video clip is
        finalized later, once post_seconds have elapsed — call
        finalize_ready_captures() periodically to complete it.

        Returns the incident_id (e.g. "event_004") immediately, so callers
        (e.g. incident_manager.py) can create a DB record right away even
        though the video file isn't written yet.
        """
        now = time.time()
        incident_id = self._next_incident_id()

        buffer = self._buffers.get(camera_id)
        pre_frames = buffer.snapshot() if buffer else []
        latest_frame = buffer.latest_frame() if buffer else None

        incident_dir = self.base_dir / incident_id
        incident_dir.mkdir(parents=True, exist_ok=True)

        # --- Screenshot: save immediately, don't wait for post-frames ---
        screenshot_path = incident_dir / "screenshot.jpg"
        if latest_frame is not None:
            cv2.imwrite(str(screenshot_path), latest_frame)
        else:
            logger.warning(
                "[%s] No frames available in buffer for camera %s at trigger time; "
                "screenshot will be missing.", incident_id, camera_id,
            )

        capture = PendingCapture(
            incident_id=incident_id,
            camera_id=camera_id,
            triggered_at=now,
            confidence=confidence,
            prediction=prediction,
            pre_frames=pre_frames,
            post_seconds=self.post_seconds,
        )

        with self._lock:
            self._pending[incident_id] = capture

        # Write a provisional metadata.json immediately too, so incident_manager.py
        # has something to read even before the video finishes capturing.
        self._write_metadata(capture, video_ready=False, extra_metadata=extra_metadata)

        logger.info(
            "[%s] Evidence capture triggered for camera=%s confidence=%.3f prediction=%s",
            incident_id, camera_id, confidence, prediction,
        )
        return incident_id

    # ------------------------------------------------------------------ #
    # Finalization (writes the actual video clip once post-window elapses)
    # ------------------------------------------------------------------ #

    def finalize_ready_captures(self) -> list[str]:
        """
        Call this periodically (e.g. once per main-loop iteration, or every
        1-2 seconds from a background thread/timer). Any pending capture
        whose post_seconds window has elapsed gets its video clip written
        and metadata.json updated.

        Returns the list of incident_ids that were finalized in this call.
        """
        now = time.time()
        finalized_ids = []

        with self._lock:
            ready = [c for c in self._pending.values() if c.is_ready_to_finalize(now)]

        for capture in ready:
            try:
                self._finalize_one(capture)
                finalized_ids.append(capture.incident_id)
            except Exception:
                logger.exception("[%s] Failed to finalize evidence capture", capture.incident_id)
            finally:
                capture.finalized = True
                with self._lock:
                    self._pending.pop(capture.incident_id, None)

        return finalized_ids

    def _finalize_one(self, capture: PendingCapture) -> None:
        incident_dir = self.base_dir / capture.incident_id
        all_frames = sorted(capture.pre_frames + capture.post_frames, key=lambda f: f.timestamp)

        if not all_frames:
            logger.warning("[%s] No frames available to write evidence clip.", capture.incident_id)
            self._write_metadata(capture, video_ready=False)
            return

        video_path = incident_dir / "violence_clip.mp4"
        height, width = all_frames[0].frame.shape[:2]

        # Estimate real fps from actual frame timestamps rather than assuming.
        span = all_frames[-1].timestamp - all_frames[0].timestamp
        estimated_fps = len(all_frames) / span if span > 0 else self.assumed_fps
        estimated_fps = max(1.0, min(estimated_fps, 60.0))  # sanity clamp

        fourcc = cv2.VideoWriter_fourcc(*self.video_fourcc)
        writer = cv2.VideoWriter(str(video_path), fourcc, estimated_fps, (width, height))
        try:
            for tf in all_frames:
                f = tf.frame
                if f.shape[1] != width or f.shape[0] != height:
                    f = cv2.resize(f, (width, height))
                writer.write(f)
        finally:
            writer.release()

        logger.info(
            "[%s] Evidence clip written: %d frames (%.1fs pre, %.1fs post) at ~%.1f fps -> %s",
            capture.incident_id, len(all_frames), self.pre_seconds, self.post_seconds,
            estimated_fps, video_path,
        )
        self._write_metadata(capture, video_ready=True)

    # ------------------------------------------------------------------ #
    # Metadata
    # ------------------------------------------------------------------ #

    def _write_metadata(self, capture: PendingCapture, video_ready: bool,
                         extra_metadata: Optional[dict] = None) -> None:
        incident_dir = self.base_dir / capture.incident_id
        metadata = {
            "incident_id": capture.incident_id,
            "camera_id": capture.camera_id,
            "timestamp": capture.triggered_at,
            "timestamp_iso": time.strftime(
                "%Y-%m-%dT%H:%M:%S", time.localtime(capture.triggered_at)
            ),
            "confidence_score": round(capture.confidence, 4),
            "final_prediction": capture.prediction,
            "screenshot_path": str(incident_dir / "screenshot.jpg"),
            "video_path": str(incident_dir / "violence_clip.mp4") if video_ready else None,
            "video_ready": video_ready,
            "pre_seconds": self.pre_seconds,
            "post_seconds": self.post_seconds,
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        with open(incident_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)


# --------------------------------------------------------------------------- #
# Example / manual smoke test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import shutil
    import tempfile

    logging.basicConfig(level=logging.INFO)

    test_dir = tempfile.mkdtemp(prefix="evidence_test_")
    print(f"Using temp dir: {test_dir}")

    evidence_mgr = EvidenceManager(
        base_dir=test_dir, pre_seconds=2, post_seconds=2, assumed_fps=10
    )

    camera_id = "cam_test"
    dummy_frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)

    # Simulate 2s of "before" frames
    for i in range(20):
        evidence_mgr.register_frame(camera_id, dummy_frame.copy())
        time.sleep(0.05)

    # Fire the alert
    incident_id = evidence_mgr.trigger(camera_id, confidence=0.93, prediction="Violence")
    print(f"Triggered incident: {incident_id}")

    # Simulate 2.5s of "after" frames while waiting to finalize (must exceed post_seconds=2)
    for i in range(50):
        evidence_mgr.register_frame(camera_id, dummy_frame.copy())
        time.sleep(0.05)
        evidence_mgr.finalize_ready_captures()

    incident_dir = Path(test_dir) / incident_id
    print("Files created:", list(incident_dir.iterdir()))

    with open(incident_dir / "metadata.json") as f:
        print("metadata.json contents:")
        print(json.dumps(json.load(f), indent=2))

    shutil.rmtree(test_dir)
    print("Test cleanup done.")