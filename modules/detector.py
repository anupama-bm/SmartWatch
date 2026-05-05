"""
SmartWatch Detector Module
YOLOv8 object detection + ByteTrack tracking
Runs in async InferenceWorker threads
"""

import threading
import time
import queue
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
import cv2
from loguru import logger

from core.config import get_config
from modules.video_manager import Frame


@dataclass
class Detection:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    center: Tuple[float, float]
    cam_id: str
    frame_index: int
    timestamp: float
    keypoints: Optional[np.ndarray] = None  # for pose


@dataclass
class DetectionFrame:
    cam_id: str
    frame: np.ndarray
    detections: List[Detection]
    timestamp: float
    frame_index: int


COCO_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
    4: "airplane", 5: "bus", 6: "train", 7: "truck",
    8: "boat", 14: "bird", 15: "cat", 16: "dog",
    24: "backpack", 25: "umbrella", 26: "handbag",
    28: "suitcase", 32: "sports ball", 39: "bottle",
    56: "chair", 57: "couch", 58: "potted plant",
    59: "bed", 60: "dining table", 62: "tv",
    63: "laptop", 67: "cell phone", 73: "book"
}


class DetectorWorker(threading.Thread):
    """Inference worker thread: reads from FrameQueue, runs YOLO+ByteTrack."""

    def __init__(
        self,
        worker_id: int,
        input_queues: Dict[str, "queue.Queue"],
        output_queue: "queue.Queue",
    ):
        super().__init__(daemon=True, name=f"Inference-{worker_id}")
        self.worker_id = worker_id
        self.input_queues = input_queues  # cam_id -> FrameQueue
        self.output_queue = output_queue
        self._stop_event = threading.Event()
        self.config = get_config()["detection"]
        self._model = None
        self._tracker = None
        self._cam_trackers: Dict[str, object] = {}

    def _load_model(self):
        """Lazy-load YOLOv8 model."""
        try:
            from ultralytics import YOLO
            model_name = self.config.get("yolo_model", "yolov8m")
            self._model = YOLO(f"{model_name}.pt")
            logger.info(f"[Inference-{self.worker_id}] YOLOv8 model loaded: {model_name}")
        except Exception as e:
            logger.error(f"[Inference-{self.worker_id}] Failed to load YOLO: {e}")
            raise

    def _get_tracker(self, cam_id: str):
        """Get or create per-camera ByteTrack tracker."""
        if cam_id not in self._cam_trackers:
            try:
                import supervision as sv
                self._cam_trackers[cam_id] = sv.ByteTracker(
                    track_activation_threshold=self.config.get("confidence_threshold", 0.45),
                    lost_track_buffer=self.config.get("tracking", {}).get("max_lost", 30),
                    minimum_matching_threshold=0.8,
                    frame_rate=15,
                )
            except Exception as e:
                logger.error(f"Failed to create ByteTracker for {cam_id}: {e}")
                self._cam_trackers[cam_id] = None
        return self._cam_trackers.get(cam_id)

    def run(self):
        self._load_model()
        cam_ids = list(self.input_queues.keys())
        ci = 0  # Round-robin camera index

        while not self._stop_event.is_set():
            # Round-robin over cameras
            if not cam_ids:
                time.sleep(0.01)
                continue

            cam_id = cam_ids[ci % len(cam_ids)]
            ci += 1

            fq = self.input_queues.get(cam_id)
            if fq is None:
                continue

            frame_obj = fq.get(timeout=0.05)
            if frame_obj is None:
                continue

            try:
                detections = self._run_inference(frame_obj)
                det_frame = DetectionFrame(
                    cam_id=frame_obj.cam_id,
                    frame=frame_obj.frame,
                    detections=detections,
                    timestamp=frame_obj.timestamp,
                    frame_index=frame_obj.frame_index,
                )
                try:
                    self.output_queue.put_nowait(det_frame)
                except queue.Full:
                    try:
                        self.output_queue.get_nowait()
                    except queue.Empty:
                        pass
                    self.output_queue.put_nowait(det_frame)

            except Exception as e:
                logger.error(f"[Inference-{self.worker_id}] Inference error for {cam_id}: {e}")

    def _run_inference(self, frame_obj: Frame) -> List[Detection]:
        """Run YOLO detection + ByteTrack."""
        if self._model is None:
            return []

        conf_thresh = self.config.get("confidence_threshold", 0.45)
        iou_thresh = self.config.get("iou_threshold", 0.5)
        classes = self.config.get("classes_of_interest", [0])

        try:
            results = self._model.predict(
                frame_obj.frame,
                conf=conf_thresh,
                iou=iou_thresh,
                classes=classes,
                verbose=False,
                device=self.config.get("device", "cpu"),
            )
        except Exception as e:
            logger.warning(f"YOLO predict error: {e}")
            return []

        if not results or len(results) == 0:
            return []

        result = results[0]

        # Extract detections
        raw_detections = []
        if result.boxes is not None and len(result.boxes) > 0:
            boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            for i, (box, conf, cls_id) in enumerate(zip(boxes_xyxy, confs, class_ids)):
                x1, y1, x2, y2 = map(int, box)
                raw_detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "conf": float(conf),
                    "cls": int(cls_id),
                })

        # Apply ByteTrack
        tracker = self._get_tracker(frame_obj.cam_id)
        detections = []

        if tracker is not None and raw_detections:
            try:
                import supervision as sv
                sv_dets = sv.Detections(
                    xyxy=np.array([d["bbox"] for d in raw_detections], dtype=np.float32),
                    confidence=np.array([d["conf"] for d in raw_detections]),
                    class_id=np.array([d["cls"] for d in raw_detections]),
                )
                tracked = tracker.update_with_detections(sv_dets)

                h, w = frame_obj.frame.shape[:2]
                for i in range(len(tracked)):
                    x1, y1, x2, y2 = map(int, tracked.xyxy[i])
                    track_id = int(tracked.tracker_id[i]) if tracked.tracker_id is not None else i
                    cls_id = int(tracked.class_id[i]) if tracked.class_id is not None else 0
                    conf = float(tracked.confidence[i]) if tracked.confidence is not None else 0.5
                    cx = (x1 + x2) / 2 / w
                    cy = (y1 + y2) / 2 / h
                    detections.append(Detection(
                        track_id=track_id,
                        class_id=cls_id,
                        class_name=COCO_CLASSES.get(cls_id, f"class_{cls_id}"),
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        center=(cx, cy),
                        cam_id=frame_obj.cam_id,
                        frame_index=frame_obj.frame_index,
                        timestamp=frame_obj.timestamp,
                    ))
            except Exception as e:
                logger.warning(f"ByteTrack error: {e}")
                # Fallback: untracked detections
                for i, d in enumerate(raw_detections):
                    x1, y1, x2, y2 = d["bbox"]
                    h, w = frame_obj.frame.shape[:2]
                    detections.append(Detection(
                        track_id=i,
                        class_id=d["cls"],
                        class_name=COCO_CLASSES.get(d["cls"], f"class_{d['cls']}"),
                        confidence=d["conf"],
                        bbox=(x1, y1, x2, y2),
                        center=((x1 + x2) / 2 / w, (y1 + y2) / 2 / h),
                        cam_id=frame_obj.cam_id,
                        frame_index=frame_obj.frame_index,
                        timestamp=frame_obj.timestamp,
                    ))

        return detections

    def stop(self):
        self._stop_event.set()


def draw_detections(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """Draw bounding boxes and labels on frame."""
    vis = frame.copy()
    colors = {
        "person": (0, 255, 0),
        "car": (255, 165, 0),
        "truck": (255, 100, 0),
        "motorcycle": (200, 100, 255),
    }
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = colors.get(det.class_name, (0, 200, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} #{det.track_id} {det.confidence:.2f}"
        cv2.putText(vis, label, (x1, max(y1 - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return vis
