"""
SmartWatch Main Pipeline Orchestrator
Starts all threads: Capture, Inference, Zone, VPD, ReID, WebSocket broadcaster
"""

import threading
import queue
import time
import signal
import sys
from collections import deque
import numpy as np
from loguru import logger

from core.config import load_config, get_config
from db.schema import DB_PATH
from modules.video_manager import get_video_manager
from modules.detector import DetectorWorker, DetectionFrame
from modules.zone_engine import get_zone_engine
from modules.violence_detector import get_violence_detector
from modules.event_logger import get_event_logger
from modules.notifier import get_notifier
from modules.query_engine import get_query_engine
from modules.cctv_preprocessor import CCTVFeedError, CCTVPreprocessor
from modules.camera_calibration import CameraCalibrationRegistry          # FIXED: was camera_calration (typo) + wrong class name
from modules.pose_violence_detector import PoseViolenceDetector           # NEW
from analyze_upload import analyze_uploaded_video                          # NEW
from api.ws_manager import push_event_to_ws


class Pipeline:
    """
    Async multi-queue pipeline:
    CaptureThread(s) → InferenceWorker(s) → ZoneWorker → EventQueue → WS Broadcaster
                                           ↘ VPDWorker(s) ↗
                                           ↘ ReIDWorker ↗
    """

    def __init__(self):
        self.config = load_config()
        self._stop_event = threading.Event()

        # Queues
        self._detection_queue: queue.Queue = queue.Queue(maxsize=50)

        # Workers
        self._workers = []
        self._vm = get_video_manager()
        self._zone_engine = get_zone_engine()
        self._vpd = get_violence_detector()
        self._el = get_event_logger()
        self._notifier = get_notifier()
        self._qe = get_query_engine()
        self._cctv_preprocessor = CCTVPreprocessor(self.config)           # FIXED: pass config so thresholds load from config.yaml
        self._camera_registry = CameraCalibrationRegistry(self.config)    # FIXED: correct class name

        # NEW: Pose-based violence detector (works with yolov8n-pose.pt only)
        pose_cfg = self.config.get("violence_detection", {})
        self._pose_detector = PoseViolenceDetector(
            model_path="yolov8n-pose.pt",
            threshold=float(pose_cfg.get("pose_confidence_threshold", 0.45)),
            temporal_window=int(pose_cfg.get("temporal_window_frames", 8)),
        )

        self._vpd_buffers: dict[str, deque] = {}

    def start(self) -> None:
        logger.info("Starting SmartWatch pipeline...")

        # Initialize & start video capture
        self._vm.initialize()
        self._vm.start_all()

        # Start inference workers (2 threads)
        frame_queues = self._vm.get_all_queues()
        for i in range(2):
            worker = DetectorWorker(
                worker_id=i,
                input_queues={cam_id: fq._queue for cam_id, fq in frame_queues.items()},
                output_queue=self._detection_queue,
            )
            worker.start()
            self._workers.append(worker)
            logger.info(f"InferenceWorker-{i} started")

        # Start processing workers
        zone_thread = threading.Thread(
            target=self._zone_vpd_loop,
            daemon=True,
            name="ZoneVPDWorker",
        )
        zone_thread.start()
        self._workers.append(zone_thread)

        # Start notifier
        self._notifier.start()

        logger.info("Pipeline fully started ✓")

    def _zone_vpd_loop(self) -> None:
        """Consumes detection frames, applies zone logic + VPD, emits events."""
        from modules.allowlist import get_allowlist
        al = get_allowlist()

        while not self._stop_event.is_set():
            try:
                det_frame: DetectionFrame = self._detection_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                # Build authorised_tracks map for this frame
                authorised_tracks = {}

                # 1. Zone events
                zone_events = self._zone_engine.process_detection_frame(
                    det_frame, authorised_tracks
                )

                for ze in zone_events:
                    event_dict = {
                        "timestamp": self._ts(ze.timestamp),
                        "cam_id": ze.cam_id,
                        "event_type": ze.event_type,
                        "object_class": ze.class_name,
                        "zone_name": ze.zone_name,
                        "severity": ze.severity,
                        "risk_score": ze.risk_score,
                        "risk_reason": ze.risk_reason,
                        "authorised": ze.authorised,
                        "track_id": ze.track_id,
                        "entity_label": ze.entity_label,
                    }
                    event_id = self._el.log_sync(event_dict)
                    if event_id:
                        event_dict["id"] = event_id
                        push_event_to_ws(event_dict)
                        self._notifier.notify_event(event_dict)
                        self._qe.index_event(event_id, event_dict)

                # 2. Heatmap update (persons only)
                for det in det_frame.detections:
                    if det.class_name == "person":
                        self._el.log_heatmap_sync(
                            det.cam_id, det.center[0], det.center[1]
                        )

                # 3. VPD analysis (run every 8 frames per camera)
                if det_frame.frame_index % 8 == 0:
                    vpd_thread = threading.Thread(
                        target=self._run_vpd,
                        args=(det_frame, authorised_tracks),
                        daemon=True,
                    )
                    vpd_thread.start()

            except Exception as e:
                logger.error(f"Zone/VPD loop error: {e}", exc_info=True)

    def _run_vpd(self, det_frame: DetectionFrame, authorised_tracks: dict) -> None:
        """Run VPD (original ensemble) + PoseViolenceDetector in background thread.

        Both detectors run on every 8th frame. A violence alert fires if
        EITHER detector crosses its threshold — the pose detector provides
        real signal even when the ensemble models are stubs.
        """
        try:
            # --- Buffer frames for preprocessing ---
            if det_frame.cam_id not in self._vpd_buffers:
                self._vpd_buffers[det_frame.cam_id] = deque(maxlen=8)
            self._vpd_buffers[det_frame.cam_id].append(det_frame.frame)

            clip_frames = list(self._vpd_buffers[det_frame.cam_id])
            source_fps, source_res = self._get_camera_stream_meta(
                det_frame.cam_id, det_frame.frame
            )

            # --- CCTV pre-processing ---
            processed = self._cctv_preprocessor.process(
                frames=np.asarray(clip_frames, dtype=np.uint8),
                source_fps=source_fps,
                source_res=source_res,
            )
            frame_for_vpd = processed.frames[-1]
            camera_profile = self._camera_registry.get_profile(det_frame.cam_id)

            cam_zones = self._zone_engine.get_zones_for_camera(det_frame.cam_id)
            zone_name = cam_zones[0].name if cam_zones else None

            # ----------------------------------------------------------------
            # PATH A — Original VPD ensemble (P1/P2/P3)
            # ----------------------------------------------------------------
            vpd_results = self._vpd.analyze_frame(
                frame_for_vpd,
                det_frame,
                zone_name=zone_name,
                authorised_tracks=authorised_tracks,
                camera_profile=camera_profile,
                lighting_condition=processed.lighting_condition,
            )

            for vr in vpd_results:
                if vr.final_decision:
                    self._emit_violence_event(
                        cam_id=vr.cam_id,
                        zone_name=vr.zone_name,
                        track_id=vr.track_id,
                        confidence=vr.confidence,
                        risk_reason=(
                            f"Ensemble VPD: P1={vr.p1_score:.2f} "
                            f"P2={vr.p2_indicators}/7 "
                            f"P3={vr.p3_score:.2f} "
                            f"votes={vr.vote_count}/3"
                        ),
                        extra={
                            "p1_score": vr.p1_score,
                            "p2_indicators": vr.p2_indicators,
                            "p3_score": vr.p3_score,
                            "fpss_checks_passed": vr.fpss_checks,
                            "lighting_condition": str(processed.lighting_condition),
                            "detector": "vpd_ensemble",
                        },
                        timestamp=vr.timestamp,
                    )
                self._log_vpd_audit(vr)

            # ----------------------------------------------------------------
            # PATH B — PoseViolenceDetector (real signal from yolov8n-pose.pt)
            # ----------------------------------------------------------------
            n_persons = sum(
                1 for d in det_frame.detections if d.class_name == "person"
            )
            pose_result = self._pose_detector.detect_frame(frame_for_vpd)

            logger.debug(
                "PoseVPD cam={} confidence={:.3f} persons={} "
                "arm_ext={:.3f} wrist_vel={:.3f} proximity={:.3f}",
                det_frame.cam_id,
                pose_result.confidence,
                pose_result.n_persons,
                pose_result.arm_extension,
                pose_result.wrist_velocity,
                pose_result.proximity,
            )

            if pose_result.violence_detected:
                self._emit_violence_event(
                    cam_id=det_frame.cam_id,
                    zone_name=zone_name,
                    track_id=None,
                    confidence=pose_result.confidence,
                    risk_reason=(
                        f"Pose VPD: arm_ext={pose_result.arm_extension:.2f} "
                        f"wrist_vel={pose_result.wrist_velocity:.2f} "
                        f"proximity={pose_result.proximity:.2f} "
                        f"elbow={pose_result.elbow_raise:.2f} "
                        f"persons={pose_result.n_persons}"
                    ),
                    extra=pose_result.to_alert_payload(),
                    timestamp=time.time(),
                )

        except CCTVFeedError as exc:
            logger.warning(
                "CCTV feed health failure for {}: {}",
                det_frame.cam_id,
                exc.metadata,
            )
        except Exception as e:
            logger.error(f"VPD thread error: {e}", exc_info=True)

    # ------------------------------------------------------------------
    # NEW: analyse an uploaded video file
    # ------------------------------------------------------------------

    def analyse_upload(self, video_path: str, camera_id: str = "upload") -> dict:
        """Analyse an uploaded video file and push result to WebSocket.

        Called by the API route that handles frontend video uploads.
        Returns the alert payload dict regardless of violence outcome.

        Args:
            video_path: Absolute or relative path to the saved video file.
            camera_id:  Identifier used in the alert (default "upload").

        Returns:
            Alert payload dict with violence_detected, confidence, scores, etc.
        """
        logger.info("Analysing uploaded video: {}", video_path)

        result = analyze_uploaded_video(
            video_path=video_path,
            camera_id=camera_id,
            model_path="yolov8n-pose.pt",
        )

        # Always push to WebSocket so the frontend sees the result
        result["event_type"] = "video_upload_analysis"
        result["severity"] = "CRITICAL" if result.get("violence_detected") else "INFO"
        push_event_to_ws(result)

        # Log to DB if violence was found
        if result.get("violence_detected"):
            event_id = self._el.log_sync({
                "timestamp": self._ts(result.get("timestamp", time.time())),
                "cam_id": camera_id,
                "event_type": "violent_pose_detected",
                "object_class": "person",
                "zone_name": None,
                "severity": "CRITICAL",
                "risk_score": result.get("confidence", 0.0) * 100,
                "risk_reason": (
                    f"Upload analysis — "
                    f"arm_ext={result.get('arm_extension_score', 0):.2f} "
                    f"wrist_vel={result.get('wrist_velocity_score', 0):.2f} "
                    f"persons={result.get('n_persons', 0)}"
                ),
                "authorised": False,
                "track_id": None,
            })
            if event_id:
                result["id"] = event_id
                self._notifier.notify_event(result)

        return result

    # ------------------------------------------------------------------
    # Shared event emitter
    # ------------------------------------------------------------------

    def _emit_violence_event(
        self,
        cam_id: str,
        zone_name: str | None,
        track_id,
        confidence: float,
        risk_reason: str,
        extra: dict,
        timestamp: float,
    ) -> None:
        """Build, log, push, and notify a violence alert event.

        Args:
            cam_id:      Camera identifier.
            zone_name:   Zone where violence was detected (or None).
            track_id:    Person track id (or None for pose-only detection).
            confidence:  Detector confidence in [0, 1].
            risk_reason: Human-readable explanation of the detection.
            extra:       Additional payload fields (scores, flags, etc.).
            timestamp:   Unix timestamp of the detection.
        """
        event_dict = {
            "timestamp": self._ts(timestamp),
            "cam_id": cam_id,
            "event_type": "violent_pose_detected",
            "object_class": "person",
            "zone_name": zone_name,
            "severity": "CRITICAL",
            "risk_score": round(confidence * 100, 2),
            "risk_reason": risk_reason,
            "authorised": False,
            "track_id": track_id,
            **extra,
        }
        event_id = self._el.log_sync(event_dict)
        if event_id:
            event_dict["id"] = event_id
            push_event_to_ws(event_dict)
            self._notifier.notify_event(event_dict)

    # ------------------------------------------------------------------
    # Helpers (unchanged from original)
    # ------------------------------------------------------------------

    def _get_camera_stream_meta(
        self, cam_id: str, frame: np.ndarray
    ) -> tuple[float, tuple[int, int]]:
        """Returns best-effort source stream metadata for preprocessing."""
        source_fps = 15.0
        source_res = (int(frame.shape[1]), int(frame.shape[0]))
        for cam in self.config.get("cameras", []):
            if cam.get("id") == cam_id:
                source_fps = float(cam.get("fps_limit", source_fps))
                if "resolution" in cam and len(cam["resolution"]) == 2:
                    source_res = (
                        int(cam["resolution"][0]),
                        int(cam["resolution"][1]),
                    )
                break
        return source_fps, source_res

    def _log_vpd_audit(self, vr) -> None:
        from db.schema import get_db_sync
        import json

        conn = get_db_sync()
        try:
            conn.execute(
                """INSERT INTO vpd_tuning_log
                   (cam_id, zone_name, pathway, threshold_used, fpss_checks, vote_result, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    vr.cam_id,
                    vr.zone_name,
                    "ensemble",
                    0.0,
                    json.dumps(vr.fpss_checks),
                    int(vr.final_decision),
                    self._ts(vr.timestamp),
                ),
            )
            conn.commit()
        except Exception as e:
            logger.debug(f"VPD audit log error: {e}")
        finally:
            conn.close()

    def _ts(self, ts: float) -> str:
        from datetime import datetime, timezone
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()

    def stop(self) -> None:
        logger.info("Stopping pipeline...")
        self._stop_event.set()
        self._vm.stop_all()
        self._notifier.stop()
        logger.info("Pipeline stopped.")


# Singleton
_pipeline: "Pipeline | None" = None


def get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline()
    return _pipeline


def run_pipeline_standalone() -> None:
    """Run pipeline in standalone mode (without FastAPI)."""
    pipeline = get_pipeline()
    pipeline.start()

    def handle_signal(sig, frame):
        logger.info("Signal received, stopping...")
        pipeline.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    logger.info("Pipeline running. Press Ctrl+C to stop.")
    while True:
        time.sleep(1)