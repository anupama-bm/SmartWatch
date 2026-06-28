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
from modules.camera_calration import CameraRegistry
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
        self._cctv_preprocessor = CCTVPreprocessor()
        self._camera_registry = CameraRegistry(self.config)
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
                # (In full impl: run ReID per new track_id, check allowlist)
                # For now, simplified version without ReID overhead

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
                should_run_vpd = (det_frame.frame_index % 8 == 0)
                if should_run_vpd:
                    # Run in a separate thread to avoid blocking
                    vpd_thread = threading.Thread(
                        target=self._run_vpd,
                        args=(det_frame, authorised_tracks),
                        daemon=True,
                    )
                    vpd_thread.start()

            except Exception as e:
                logger.error(f"Zone/VPD loop error: {e}", exc_info=True)

    def _run_vpd(self, det_frame: DetectionFrame, authorised_tracks: dict) -> None:
        """Run VPD in background thread."""
        try:
            if det_frame.cam_id not in self._vpd_buffers:
                self._vpd_buffers[det_frame.cam_id] = deque(maxlen=8)
            self._vpd_buffers[det_frame.cam_id].append(det_frame.frame)

            clip_frames = list(self._vpd_buffers[det_frame.cam_id])
            source_fps, source_res = self._get_camera_stream_meta(det_frame.cam_id, det_frame.frame)
            processed = self._cctv_preprocessor.process(
                frames=np.asarray(clip_frames, dtype=np.uint8),
                source_fps=source_fps,
                source_res=source_res,
            )
            frame_for_vpd = processed.frames[-1]
            camera_profile = self._camera_registry.get_profile(det_frame.cam_id)

            # Determine zone for this camera (first zone found)
            cam_zones = self._zone_engine.get_zones_for_camera(det_frame.cam_id)
            zone_name = cam_zones[0].name if cam_zones else None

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
                    event_dict = {
                        "timestamp": self._ts(vr.timestamp),
                        "cam_id": vr.cam_id,
                        "event_type": "violent_pose_detected",
                        "object_class": "person",
                        "zone_name": vr.zone_name,
                        "severity": "CRITICAL",
                        "risk_score": vr.confidence * 100,
                        "risk_reason": f"Violence ensemble: P1={vr.p1_score:.2f} P2={vr.p2_indicators}/7 P3={vr.p3_score:.2f} votes={vr.vote_count}/3",
                        "authorised": False,
                        "track_id": vr.track_id,
                        "p1_score": vr.p1_score,
                        "p2_indicators": vr.p2_indicators,
                        "p3_score": vr.p3_score,
                        "fpss_checks_passed": vr.fpss_checks,
                        "lighting_condition": processed.lighting_condition,
                    }
                    event_id = self._el.log_sync(event_dict)
                    if event_id:
                        event_dict["id"] = event_id
                        push_event_to_ws(event_dict)
                        self._notifier.notify_event(event_dict)

                # Log VPD audit trail
                self._log_vpd_audit(vr)

        except CCTVFeedError as exc:
            logger.warning(
                "CCTV feed health failure for {}: {}",
                det_frame.cam_id,
                exc.metadata,
            )
        except Exception as e:
            logger.error(f"VPD thread error: {e}")

    def _get_camera_stream_meta(self, cam_id: str, frame) -> tuple[float, tuple[int, int]]:
        """Returns best-effort source stream metadata for preprocessing."""
        source_fps = 15.0
        source_res = (int(frame.shape[1]), int(frame.shape[0]))
        for cam in self.config.get("cameras", []):
            if cam.get("id") == cam_id:
                source_fps = float(cam.get("fps_limit", source_fps))
                if "resolution" in cam and len(cam["resolution"]) == 2:
                    source_res = (int(cam["resolution"][0]), int(cam["resolution"][1]))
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
    import asyncio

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



#7d7c3e2a92c0857ab0e82e0a7a3947da9ae912b4
