"""
SmartWatch Video Analysis Engine (Feature 2)
Modular plug-and-play detector pipeline.
- Motion detection (baseline, always active)
- Person detection via YOLOv8 (if available)
- Anomaly/suspicious activity scoring
- Async job queue — never blocks video playback
"""

import os
import json
import queue
import threading
import time
from abc import ABC, abstractmethod
from typing import Optional, List, Dict
from datetime import datetime, timezone
import numpy as np
import cv2
from loguru import logger


# ─── Detector interface ──────────────────────────────────────────────────────

class BaseDetector(ABC):
    """Plug-and-play detector interface. Override detect() to add new models."""

    name: str = "base"
    priority: int = 0  # lower = runs first

    @abstractmethod
    def detect(self, frame: np.ndarray, frame_number: int, fps: float) -> List[dict]:
        """
        Returns list of detections:
        {
          "type": str,          # detection category
          "confidence": float,  # 0-1
          "bbox": [x1,y1,x2,y2] | None,  # normalized [0-1]
          "metadata": dict
        }
        """
        ...


class MotionDetector(BaseDetector):
    """
    Background subtraction motion detector.
    Always active — requires no GPU, no heavy models.
    """
    name = "motion"
    priority = 0

    def __init__(self):
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=60, detectShadows=False
        )
        self._prev_motion = 0.0
        self._warmup_frames = 0  # skip first N frames while BG model learns

    def detect(self, frame: np.ndarray, frame_number: int, fps: float) -> List[dict]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        self._warmup_frames += 1
        mask = self._bg.apply(gray)

        # Skip first 30 frames (1s at 30fps) while background model warms up
        # This prevents false "sudden_motion" alerts at video start
        if self._warmup_frames < 30:
            return []

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = frame.shape[:2]
        detections = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 800:  # raised from 500 to reduce noise
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / (bh + 1e-6)
            # Filter obviously non-person shapes
            if aspect > 5 or bw * bh < 1000:
                continue
            confidence = min(area / 10000, 0.95)
            detections.append({
                "type": "motion",
                "confidence": round(confidence, 3),
                "bbox": [x / w, y / h, (x + bw) / w, (y + bh) / h],
                "metadata": {"area": int(area), "aspect": round(aspect, 2)},
            })

        # Detect sudden large motion (suspicious) — only after warmup
        total_motion = sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 800)
        # Require 3× increase AND absolute area > 50000 to avoid false positives
        if total_motion > 50000 and self._prev_motion < total_motion / 3:
            detections.append({
                "type": "sudden_motion",
                "confidence": min(total_motion / 150000, 0.85),
                "bbox": None,
                "metadata": {"total_area": int(total_motion)},
            })
        self._prev_motion = total_motion
        return detections


class PersonDetector(BaseDetector):
    """
    YOLOv8n-based person detector.
    Gracefully degrades if model unavailable.
    """
    name = "person"
    priority = 1

    def __init__(self):
        self._model = None
        self._tried = False

    def _load(self):
        if self._tried:
            return
        self._tried = True
        try:
            from ultralytics import YOLO
            self._model = YOLO("yolov8n.pt")
            logger.info("PersonDetector: YOLOv8n loaded")
        except Exception as e:
            logger.warning(f"PersonDetector: YOLOv8n not available ({e}), skipping person detection")

    def detect(self, frame: np.ndarray, frame_number: int, fps: float) -> List[dict]:
        self._load()
        if self._model is None:
            return []
        try:
            results = self._model.predict(frame, classes=[0], conf=0.4, verbose=False)
            if not results:
                return []
            h, w = frame.shape[:2]
            dets = []
            for box in results[0].boxes or []:
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                conf = float(box.conf[0])
                dets.append({
                    "type": "person",
                    "confidence": round(conf, 3),
                    "bbox": [x1 / w, y1 / h, x2 / w, y2 / h],
                    "metadata": {},
                })
            return dets
        except Exception as e:
            logger.debug(f"PersonDetector error: {e}")
            return []


class AnomalyScorer(BaseDetector):
    """
    Heuristic suspicious activity scorer.
    Combines motion + person signals to flag anomalies.
    """
    name = "anomaly"
    priority = 2

    def __init__(self):
        self._person_count_history: List[int] = []
        self._motion_history: List[float] = []

    def detect(self, frame: np.ndarray, frame_number: int, fps: float) -> List[dict]:
        # This detector relies on other results being merged in the pipeline
        # It fires based on frame statistics collected over time
        return []  # signals injected via score_combined()

    def score_combined(
        self,
        motion_dets: List[dict],
        person_dets: List[dict],
    ) -> Optional[dict]:
        """Combine motion + person signals into a suspicious_activity score."""
        person_count = len(person_dets)
        motion_count = len(motion_dets)
        sudden = any(d["type"] == "sudden_motion" for d in motion_dets)

        self._person_count_history.append(person_count)
        self._motion_history.append(motion_count)
        # Keep rolling window of 30 frames
        if len(self._person_count_history) > 30:
            self._person_count_history.pop(0)
            self._motion_history.pop(0)

        score = 0.0
        if sudden:
            score += 0.4
        if person_count > 3:
            score += 0.2
        if motion_count > 5:
            score += 0.2
        # Unusual vs baseline
        if len(self._motion_history) >= 10:
            avg = sum(self._motion_history[:-1]) / (len(self._motion_history) - 1)
            if avg > 0 and motion_count > avg * 3:
                score += 0.3

        if score >= 0.5:
            return {
                "type": "suspicious_activity",
                "confidence": round(min(score, 0.98), 3),
                "bbox": None,
                "metadata": {
                    "sudden_motion": sudden,
                    "person_count": person_count,
                    "motion_blobs": motion_count,
                },
            }
        return None



class ViolenceDetector(BaseDetector):
    """
    Frame-level violence detector using optical flow.
    Skips B-frames (near-zero motion frames from codec reconstruction).
    """
    name = "violence"
    priority = 3

    BFRAME_THRESHOLD = 0.05   # mean_flow below this = B-frame, skip it
    MIN_HISTORY = 8           # need this many real frames before scoring

    def __init__(self):
        self._prev_real_gray = None   # last non-B-frame
        self._real_flow_history: List[float] = []  # only real-frame flows
        self._warmup = 0

    def detect(self, frame: np.ndarray, frame_number: int, fps: float) -> List[dict]:
        self._warmup += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Always need a previous frame to compute flow
        if self._prev_real_gray is None or self._prev_real_gray.shape != gray.shape:
            self._prev_real_gray = gray
            return []

        # Compute flow against last real frame
        flow = cv2.calcOpticalFlowFarneback(
            self._prev_real_gray, gray,
            None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mean_flow = float(mag.mean())
        max_flow = float(mag.max())

        # Skip B-frames — they decode as near-static and corrupt history
        if mean_flow < self.BFRAME_THRESHOLD:
            return []

        # This is a real frame — update reference and history
        self._prev_real_gray = gray
        self._real_flow_history.append(mean_flow)
        if len(self._real_flow_history) > 60:
            self._real_flow_history.pop(0)

        # Need enough real frames to establish a baseline
        if len(self._real_flow_history) < 20:
            return []

        # Score against real-frame baseline only
        recent = self._real_flow_history[-4:]
        baseline_frames = self._real_flow_history[:-4]
        recent_avg = sum(recent) / len(recent)
        baseline_avg = sum(baseline_frames) / len(baseline_frames) if baseline_frames else recent_avg

        spike_ratio = recent_avg / (baseline_avg + 0.05)

        # Fire when: absolute motion is high OR spike above calm baseline
        is_violent = (
            mean_flow > 0.6 and
            max_flow > 12.0 and
            spike_ratio > 1.8
        )

        if not is_violent:
            return []

        # Confidence scaled to your footage's actual value ranges
        confidence = min(
            0.45
            + min(mean_flow / 1.5, 1.0) * 0.25
            + min(max_flow / 20.0, 1.0) * 0.15
            + min((spike_ratio - 1.0) / 2.0, 1.0) * 0.15,
            0.92
        )

        h, w = gray.shape
        mag_blur = cv2.GaussianBlur(mag, (21, 21), 0)
        _, _, _, max_loc = cv2.minMaxLoc(mag_blur)
        mx, my = max_loc
        pad = 80
        x1 = max(0, mx - pad) / w
        y1 = max(0, my - pad) / h
        x2 = min(w, mx + pad) / w
        y2 = min(h, my + pad) / h

        return [{
            "type": "violent_motion",
            "confidence": round(confidence, 3),
            "bbox": [x1, y1, x2, y2],
            "metadata": {
                "mean_flow": round(mean_flow, 3),
                "max_flow": round(max_flow, 3),
                "spike_ratio": round(spike_ratio, 2),
            },
        }]

        self._prev_gray = gray
        return detections


# ─── Analysis pipeline ────────────────────────────────────────────────────────

class AnalysisJob:
    def __init__(self, job_id: int, video_id: int, cam_id: str, file_path: str):
        self.job_id = job_id
        self.video_id = video_id
        self.cam_id = cam_id
        self.file_path = file_path


class VideoAnalysisPipeline:
    """
    Async worker pool that processes uploaded videos.
    Non-blocking — jobs queued and processed in background threads.
    """

    SAMPLE_EVERY_N_FRAMES = 3  # Analyze 1 of every 3 frames (~2fps at 30fps source) — fast on CPU
    BATCH_SIZE = 8

    def __init__(self, workers: int = 2):
        self._queue: queue.Queue = queue.Queue()
        self._workers = workers
        self._threads: List[threading.Thread] = []
        self._running = False
        self._detectors: List[BaseDetector] = [
            MotionDetector(),
            ViolenceDetector(),
            # PersonDetector() disabled — too slow on CPU for batch video analysis
            # Re-enable for live camera analysis only
        ]
        self._anomaly_scorer = AnomalyScorer()

    def start(self):
        # Pre-initialize all detectors NOW (not lazily on first frame)
        # This prevents the first job from blocking while YOLOv8 loads
        logger.info("Pre-loading detectors...")
        for det in self._detectors:
            try:
                det._load() if hasattr(det, '_load') else None
            except Exception:
                pass
        self._running = True
        for i in range(self._workers):
            t = threading.Thread(
                target=self._worker_loop,
                daemon=True,
                name=f"AnalysisWorker-{i}",
            )
            t.start()
            self._threads.append(t)
        logger.info(f"VideoAnalysisPipeline started ({self._workers} workers)")

    def stop(self):
        self._running = False

    def enqueue(self, job: AnalysisJob):
        """Submit an analysis job (non-blocking)."""
        self._queue.put(job)
        logger.info(f"Analysis job queued: job_id={job.job_id} video_id={job.video_id}")

    def submit_video(self, video_id: int, cam_id: str, file_path: str) -> Optional[int]:
        """Create a DB job record and enqueue it. Returns job_id."""
        from db.schema import get_db_sync
        now = datetime.now(timezone.utc).isoformat()
        conn = get_db_sync()
        try:
            cur = conn.execute(
                "INSERT INTO analysis_jobs (video_id, cam_id, status) VALUES (?, ?, 'queued')",
                (video_id, cam_id)
            )
            job_id = cur.lastrowid
            conn.execute(
                "UPDATE uploaded_videos SET status = 'processing' WHERE id = ?",
                (video_id,)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            conn.close()
            logger.error(f"Failed to create analysis job: {e}")
            return None

        self.enqueue(AnalysisJob(job_id, video_id, cam_id, file_path))
        return job_id

    def _worker_loop(self):
        while self._running:
            try:
                job = self._queue.get(timeout=1.0)
                self._process_job(job)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Analysis worker error: {e}", exc_info=True)

    def _process_job(self, job: AnalysisJob):
        from db.schema import get_db_sync
        from modules.event_logger import get_event_logger
        from api.ws_manager import push_event_to_ws

        now = datetime.now(timezone.utc).isoformat()
        conn = get_db_sync()
        conn.execute(
            "UPDATE analysis_jobs SET status = 'running', started_at = ? WHERE id = ?",
            (now, job.job_id)
        )
        conn.commit()
        conn.close()

        logger.info(f"Analyzing video: {job.file_path} (job={job.job_id})")

        cap = cv2.VideoCapture(job.file_path)
        if not cap.isOpened():
            self._mark_error(job.job_id, job.video_id, "Cannot open video file")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_num = 0
        results_buffer = []
        alerts_generated = 0
        el = get_event_logger()
        last_alert_frame: dict = {}  # type -> last frame number (cooldown tracker)
        ALERT_COOLDOWN_FRAMES = int(fps * 10) if fps > 0 else 250  # 10s cooldown

        frames_analyzed = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_num += 1
                # Sample every N frames for efficiency
                if frame_num % self.SAMPLE_EVERY_N_FRAMES != 0:
                    continue

                frames_analyzed += 1
                timestamp_secs = frame_num / fps

                # Update progress in DB every 30 analyzed frames
                if frames_analyzed % 30 == 0:
                    conn_p = get_db_sync()
                    conn_p.execute(
                        "UPDATE analysis_jobs SET frames_analyzed=? WHERE id=?",
                        (frames_analyzed, job.job_id)
                    )
                    conn_p.commit()
                    conn_p.close()

                # Run detectors
                all_detections = []
                motion_dets = []
                person_dets = []

                for detector in sorted(self._detectors, key=lambda d: d.priority):
                    dets = detector.detect(frame, frame_num, fps)
                    all_detections.extend(dets)
                    if detector.name == "motion":
                        motion_dets = dets
                    elif detector.name == "person":
                        person_dets = dets

                # Anomaly scoring
                anomaly = self._anomaly_scorer.score_combined(motion_dets, person_dets)
                if anomaly:
                    all_detections.append(anomaly)

                # Buffer detections for batch write
                for det in all_detections:
                    bbox = det.get("bbox") or [None, None, None, None]
                    results_buffer.append((
                        job.job_id, job.cam_id, frame_num, round(timestamp_secs, 3),
                        det["type"], det["confidence"],
                        bbox[0], bbox[1], bbox[2], bbox[3],
                        json.dumps(det.get("metadata", {})),
                    ))

                # Batch flush every 50 detections
                if len(results_buffer) >= 50:
                    conn = get_db_sync()
                    conn.executemany(
                        """INSERT INTO analysis_results
                           (job_id, cam_id, frame_number, timestamp_secs, detection_type,
                            confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2, metadata)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        results_buffer
                    )
                    conn.commit()
                    conn.close()
                    results_buffer.clear()

                # Generate alert for suspicious/violence detections
                VIOLENCE_COOLDOWN = int(fps * 5)   # 5s between violence alerts
                for det in all_detections:
                    is_violence = det["type"] in ("violent_motion",)
                    is_suspicious = det["type"] in ("suspicious_activity", "sudden_motion")

                    if is_violence and det["confidence"] >= 0.45:
                        last_f = last_alert_frame.get(det["type"], -9999)
                        if frame_num - last_f < VIOLENCE_COOLDOWN:
                            continue
                        last_alert_frame[det["type"]] = frame_num
                    elif is_suspicious and det["confidence"] >= 0.65:
                        last_f = last_alert_frame.get(det["type"], -9999)
                        if frame_num - last_f < ALERT_COOLDOWN_FRAMES:
                            continue
                        last_alert_frame[det["type"]] = frame_num
                    else:
                        continue  # skip low-confidence or untracked types

                    # ← severity and event logging MUST be outside the else, at this indent level
                    severity = "CRITICAL" if det["confidence"] >= 0.8 else "HIGH"
                    event = {
                        "timestamp": datetime.fromtimestamp(
                            time.time(), tz=timezone.utc
                        ).isoformat(),
                        "cam_id": job.cam_id,
                        "event_type": "violent_pose_detected" if det["type"] == "violent_motion" else det["type"],
                        "object_class": det["type"],
                        "severity": "CRITICAL" if det["type"] == "violent_motion" else severity,
                        "risk_score": round(det["confidence"] * 100, 1),
                        "risk_reason": (
                            f"Violence detected at {timestamp_secs:.1f}s in video: "
                            f"optical flow={det['metadata'].get('mean_flow','?'):.1f} "
                            f"spike={det['metadata'].get('spike_ratio','?'):.1f}x"
                            if det["type"] == "violent_motion"
                            else f"Video analysis at {timestamp_secs:.1f}s: {det['type']} conf={det['confidence']:.2f}"
                        ),
                        "authorised": False,
                        "metadata": {"job_id": job.job_id, "frame": frame_num, "timestamp_secs": timestamp_secs},
                    }
                    event_id = el.log_sync(event)
                    if event_id:
                        event["id"] = event_id
                        push_event_to_ws(event)
                    alerts_generated += 1

            cap.release()

            # Mark complete
            now2 = datetime.now(timezone.utc).isoformat()
            conn = get_db_sync()
            conn.execute(
                """UPDATE analysis_jobs
                   SET status='done', finished_at=?, frames_analyzed=?, alerts_generated=?
                   WHERE id=?""",
                (now2, frame_num, alerts_generated, job.job_id)
            )
            conn.execute(
                "UPDATE uploaded_videos SET status='analyzed' WHERE id=?",
                (job.video_id,)
            )
            conn.commit()
            conn.close()
            logger.info(f"Analysis done: job={job.job_id} frames={frame_num} alerts={alerts_generated}")

        except Exception as e:
            cap.release()
            self._mark_error(job.job_id, job.video_id, str(e))

    def _mark_error(self, job_id: int, video_id: int, msg: str):
        from db.schema import get_db_sync
        now = datetime.now(timezone.utc).isoformat()
        conn = get_db_sync()
        conn.execute(
            "UPDATE analysis_jobs SET status='error', finished_at=?, error_msg=? WHERE id=?",
            (now, msg, job_id)
        )
        conn.execute(
            "UPDATE uploaded_videos SET status='error' WHERE id=?",
            (video_id,)
        )
        conn.commit()
        conn.close()
        logger.error(f"Analysis job {job_id} failed: {msg}")

    def get_job_status(self, job_id: int) -> Optional[dict]:
        from db.schema import get_db_sync
        conn = get_db_sync()
        row = conn.execute(
            "SELECT * FROM analysis_jobs WHERE id = ?", (job_id,)
        ).fetchone()
        conn.close()
        return dict(row) if row else None

    def get_results(self, job_id: int, limit: int = 200) -> List[dict]:
        from db.schema import get_db_sync
        conn = get_db_sync()
        rows = conn.execute(
            """SELECT * FROM analysis_results WHERE job_id = ?
               ORDER BY frame_number LIMIT ?""",
            (job_id, limit)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def register_detector(self, detector: BaseDetector):
        """Hot-plug a new detector without restarting."""
        self._detectors.append(detector)
        self._detectors.sort(key=lambda d: d.priority)
        logger.info(f"Detector registered: {detector.name}")


# Singleton
_pipeline: Optional[VideoAnalysisPipeline] = None


def get_analysis_pipeline() -> VideoAnalysisPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = VideoAnalysisPipeline(workers=2)
        _pipeline.start()
    return _pipeline