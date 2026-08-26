"""
pose_detector.py

Loads MediaPipe Pose (Tasks API) ONE TIME and reuses it for every frame.
Responsible ONLY for: taking an OpenCV (BGR) frame in, and returning raw
body landmarks for every person visible in that frame.
"""

from __future__ import annotations

import os
import time
import threading
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

DEFAULT_MODEL_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "models", "pose_landmarker_lite.task")
)


@dataclass
class Landmark:
    x: float
    y: float
    z: float
    visibility: float


@dataclass
class PersonPose:
    person_index: int
    landmarks: List[Landmark] = field(default_factory=list)

    def as_dict_list(self) -> List[dict]:
        return [
            {"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
            for lm in self.landmarks
        ]


class PoseDetectorError(Exception):
    pass


class PoseDetector:
    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        num_poses: int = 4,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        if not os.path.exists(model_path):
            raise PoseDetectorError(
                f"Pose model not found at '{model_path}'.\n"
                "Download it first:\n"
                "  wget -O models/pose_landmarker_lite.task "
                "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
            )

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )

        try:
            self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        except Exception as exc:
            raise PoseDetectorError(f"Failed to initialise MediaPipe PoseLandmarker: {exc}") from exc

        self._start_time = time.time()
        self._lock = threading.Lock()

    def detect(self, frame: np.ndarray) -> List[PersonPose]:
        if frame is None or frame.size == 0:
            raise PoseDetectorError("Received an empty frame.")

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((time.time() - self._start_time) * 1000)

        with self._lock:
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        people: List[PersonPose] = []
        for person_index, landmark_list in enumerate(result.pose_landmarks):
            landmarks = [
                Landmark(x=lm.x, y=lm.y, z=lm.z, visibility=lm.visibility)
                for lm in landmark_list
            ]
            people.append(PersonPose(person_index=person_index, landmarks=landmarks))

        return people

    def close(self) -> None:
        self._landmarker.close()


_detector_instance: PoseDetector | None = None
_detector_lock = threading.Lock()


def get_pose_detector(**kwargs) -> PoseDetector:
    global _detector_instance
    if _detector_instance is None:
        with _detector_lock:
            if _detector_instance is None:
                _detector_instance = PoseDetector(**kwargs)
    return _detector_instance