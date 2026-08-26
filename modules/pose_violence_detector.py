"""
modules/pose_violence_detector.py — Real violence detector using yolov8n-pose.pt

Works entirely with your existing yolov8n-pose.pt weight file.
No additional model downloads required.

Violence is detected by analysing COCO 17-point skeleton keypoints across
consecutive frames, looking for the physical signatures of hitting:

  1. ARM EXTENSION SPIKE  — wrist moves far from shoulder very quickly (punch)
  2. WRIST VELOCITY       — rapid wrist movement between frames (strike)
  3. INTER-PERSON PROXIMITY — two people very close together
  4. TORSO LEAN           — upper body angled aggressively forward
  5. ELBOW RAISE          — elbow above shoulder (guard / hook position)
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# COCO keypoint indices
KP_NOSE = 0
KP_L_SHOULDER, KP_R_SHOULDER = 5, 6
KP_L_ELBOW,    KP_R_ELBOW    = 7, 8
KP_L_WRIST,    KP_R_WRIST    = 9, 10
KP_L_HIP,      KP_R_HIP      = 11, 12

CONF_THRESHOLD = 0.25   # minimum keypoint confidence — lowered for real CCTV
N_KP = 17               # expected number of keypoints per person


@dataclass
class ViolenceResult:
    """Result from a single inference pass."""
    violence_detected: bool
    confidence: float
    arm_extension: float = 0.0
    wrist_velocity: float = 0.0
    proximity: float = 0.0
    torso_lean: float = 0.0
    elbow_raise: float = 0.0
    n_persons: int = 0
    frame_scores: list[float] = field(default_factory=list)

    def to_alert_payload(self) -> dict[str, Any]:
        return {
            "violence_detected": self.violence_detected,
            "confidence": round(self.confidence, 4),
            "arm_extension_score": round(self.arm_extension, 4),
            "wrist_velocity_score": round(self.wrist_velocity, 4),
            "proximity_score": round(self.proximity, 4),
            "torso_lean_score": round(self.torso_lean, 4),
            "elbow_raise_score": round(self.elbow_raise, 4),
            "n_persons": self.n_persons,
            "detector": "pose_violence_detector_v1",
        }


class PoseViolenceDetector:
    """Violence detector driven by YOLOv8-Pose skeleton keypoints."""

    _W_ARM_EXT   = 0.30
    _W_WRIST_VEL = 0.30
    _W_PROXIMITY = 0.20
    _W_TORSO     = 0.10
    _W_ELBOW     = 0.10

    def __init__(
        self,
        model_path: str | Path = "yolov8n-pose.pt",
        threshold: float = 0.40,
        temporal_window: int = 8,
        device: str = "cpu",
    ) -> None:
        self.threshold = threshold
        self.temporal_window = temporal_window
        self._device = device
        self._model = self._load_model(model_path)
        self._prev_keypoints: list[np.ndarray] | None = None
        self._score_buffer: deque[float] = deque(maxlen=temporal_window)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_video(self, video_path: str | Path, sample_fps: int = 6) -> ViolenceResult:
        """Analyse a full video file."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error("Cannot open video: %s", video_path)
            return ViolenceResult(violence_detected=False, confidence=0.0)

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_step = max(1, int(src_fps / sample_fps))

        frame_scores: list[float] = []
        accum = dict(arm_extension=[], wrist_velocity=[],
                     proximity=[], torso_lean=[], elbow_raise=[])
        n_persons_max = 0
        frame_idx = 0
        self._prev_keypoints = None
        self._score_buffer.clear()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_step == 0:
                r = self._analyse_single_frame(frame)
                frame_scores.append(r.confidence)
                accum["arm_extension"].append(r.arm_extension)
                accum["wrist_velocity"].append(r.wrist_velocity)
                accum["proximity"].append(r.proximity)
                accum["torso_lean"].append(r.torso_lean)
                accum["elbow_raise"].append(r.elbow_raise)
                n_persons_max = max(n_persons_max, r.n_persons)
            frame_idx += 1

        cap.release()

        if not frame_scores:
            return ViolenceResult(violence_detected=False, confidence=0.0)

        peak = float(np.percentile(frame_scores, 90))
        mean = float(np.mean(frame_scores))
        confidence = 0.6 * peak + 0.4 * mean

        def _p90(lst): return float(np.percentile(lst, 90)) if lst else 0.0

        return ViolenceResult(
            violence_detected=confidence >= self.threshold,
            confidence=round(confidence, 4),
            arm_extension=_p90(accum["arm_extension"]),
            wrist_velocity=_p90(accum["wrist_velocity"]),
            proximity=_p90(accum["proximity"]),
            torso_lean=_p90(accum["torso_lean"]),
            elbow_raise=_p90(accum["elbow_raise"]),
            n_persons=n_persons_max,
            frame_scores=frame_scores,
        )

    def detect_frame(self, frame: np.ndarray) -> ViolenceResult:
        """Analyse a single live frame."""
        result = self._analyse_single_frame(frame)
        self._score_buffer.append(result.confidence)
        smoothed = float(np.mean(self._score_buffer))
        result.confidence = round(smoothed, 4)
        result.violence_detected = smoothed >= self.threshold
        return result

    def reset(self) -> None:
        self._prev_keypoints = None
        self._score_buffer.clear()

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------

    def _analyse_single_frame(self, frame: np.ndarray) -> ViolenceResult:
        if self._model is None:
            return ViolenceResult(violence_detected=False, confidence=0.0)

        try:
            results = self._model(frame, verbose=False)
        except Exception as exc:
            logger.warning("Pose model inference failed: %s", exc)
            return ViolenceResult(violence_detected=False, confidence=0.0)

        all_keypoints = self._extract_keypoints(results)
        n_persons = len(all_keypoints)

        if n_persons == 0:
            self._prev_keypoints = None
            return ViolenceResult(violence_detected=False, confidence=0.0, n_persons=0)

        arm_ext   = self._score_arm_extension(all_keypoints)
        wrist_vel = self._score_wrist_velocity(all_keypoints)
        proximity = self._score_proximity(all_keypoints)
        torso     = self._score_torso_lean(all_keypoints)
        elbow     = self._score_elbow_raise(all_keypoints)

        raw = (
            self._W_ARM_EXT   * arm_ext   +
            self._W_WRIST_VEL * wrist_vel +
            self._W_PROXIMITY * proximity +
            self._W_TORSO     * torso     +
            self._W_ELBOW     * elbow
        )

        if n_persons >= 2:
            proximity_gate = max(0.3, proximity)
            raw = raw * (0.5 + 0.5 * proximity_gate)

        confidence = float(np.clip(raw, 0.0, 1.0))
        self._prev_keypoints = all_keypoints

        return ViolenceResult(
            violence_detected=confidence >= self.threshold,
            confidence=round(confidence, 4),
            arm_extension=round(arm_ext, 4),
            wrist_velocity=round(wrist_vel, 4),
            proximity=round(proximity, 4),
            torso_lean=round(torso, 4),
            elbow_raise=round(elbow, 4),
            n_persons=n_persons,
        )

    # ------------------------------------------------------------------
    # Feature scorers — all guard against empty / short keypoint arrays
    # ------------------------------------------------------------------

    def _valid_kp(self, kps: np.ndarray, idx: int) -> bool:
        """Return True if keypoint idx exists and has sufficient confidence."""
        return (
            kps.ndim == 2
            and kps.shape == (N_KP, 3)
            and kps[idx, 2] >= CONF_THRESHOLD
        )

    def _score_arm_extension(self, all_kps: list[np.ndarray]) -> float:
        scores = []
        for kps in all_kps:
            # Guard: must be (17, 3) array
            if kps.ndim != 2 or kps.shape != (N_KP, 3):
                continue
            for sh_idx, el_idx, wr_idx in [
                (KP_L_SHOULDER, KP_L_ELBOW, KP_L_WRIST),
                (KP_R_SHOULDER, KP_R_ELBOW, KP_R_WRIST),
            ]:
                if not (self._valid_kp(kps, sh_idx) and
                        self._valid_kp(kps, el_idx) and
                        self._valid_kp(kps, wr_idx)):
                    continue
                sh, el, wr = kps[sh_idx], kps[el_idx], kps[wr_idx]
                ratio = self._arm_extension_ratio(sh, el, wr)
                # Wrist must be above hip level (image y-axis: smaller = higher)
                hip_y = 999.0
                if self._valid_kp(kps, KP_L_HIP) and self._valid_kp(kps, KP_R_HIP):
                    hip_y = (kps[KP_L_HIP, 1] + kps[KP_R_HIP, 1]) / 2.0
                elif self._valid_kp(kps, KP_L_HIP):
                    hip_y = kps[KP_L_HIP, 1]
                elif self._valid_kp(kps, KP_R_HIP):
                    hip_y = kps[KP_R_HIP, 1]
                wrist_above_hip = wr[1] < hip_y
                if ratio > 0.82 and wrist_above_hip:
                    scores.append((ratio - 0.82) / 0.18)
        return float(np.max(scores)) if scores else 0.0

    def _score_wrist_velocity(self, all_kps: list[np.ndarray]) -> float:
        if self._prev_keypoints is None or len(self._prev_keypoints) == 0:
            return 0.0
        scores = []
        n = min(len(all_kps), len(self._prev_keypoints))
        for i in range(n):
            curr = all_kps[i]
            prev = self._prev_keypoints[i]
            if curr.shape != (N_KP, 3) or prev.shape != (N_KP, 3):
                continue
            person_h = self._estimate_person_height(curr)
            if person_h < 10:
                continue
            for wr_idx in [KP_L_WRIST, KP_R_WRIST]:
                if not (self._valid_kp(curr, wr_idx) and self._valid_kp(prev, wr_idx)):
                    continue
                dx = curr[wr_idx, 0] - prev[wr_idx, 0]
                dy = curr[wr_idx, 1] - prev[wr_idx, 1]
                velocity = np.sqrt(dx**2 + dy**2) / person_h
                scores.append(min(1.0, velocity / 0.4))
        return float(np.max(scores)) if scores else 0.0

    def _score_proximity(self, all_kps: list[np.ndarray]) -> float:
        if len(all_kps) < 2:
            return 0.4
        centres = []
        heights = []
        for kps in all_kps:
            if kps.shape != (N_KP, 3):
                continue
            valid_sh_l = self._valid_kp(kps, KP_L_SHOULDER)
            valid_sh_r = self._valid_kp(kps, KP_R_SHOULDER)
            valid_hp_l = self._valid_kp(kps, KP_L_HIP)
            valid_hp_r = self._valid_kp(kps, KP_R_HIP)
            pts_x, pts_y = [], []
            for idx, valid in [(KP_L_SHOULDER, valid_sh_l), (KP_R_SHOULDER, valid_sh_r),
                               (KP_L_HIP, valid_hp_l), (KP_R_HIP, valid_hp_r)]:
                if valid:
                    pts_x.append(kps[idx, 0])
                    pts_y.append(kps[idx, 1])
            if not pts_x:
                continue
            centres.append((float(np.mean(pts_x)), float(np.mean(pts_y))))
            heights.append(self._estimate_person_height(kps))

        if len(centres) < 2:
            return 0.4

        best = 0.0
        for i in range(len(centres)):
            for j in range(i + 1, len(centres)):
                dx = centres[i][0] - centres[j][0]
                dy = centres[i][1] - centres[j][1]
                dist = np.sqrt(dx**2 + dy**2)
                ref_h = max(heights[i], heights[j], 1.0)
                score = max(0.0, 1.0 - (dist / ref_h) / 1.5)
                best = max(best, score)
        return float(best)

    def _score_torso_lean(self, all_kps: list[np.ndarray]) -> float:
        scores = []
        for kps in all_kps:
            if kps.shape != (N_KP, 3):
                continue
            if not all(self._valid_kp(kps, i) for i in
                       [KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP]):
                continue
            sh_cx = (kps[KP_L_SHOULDER, 0] + kps[KP_R_SHOULDER, 0]) / 2.0
            hp_cx = (kps[KP_L_HIP, 0]      + kps[KP_R_HIP, 0])      / 2.0
            sh_cy = (kps[KP_L_SHOULDER, 1] + kps[KP_R_SHOULDER, 1]) / 2.0
            hp_cy = (kps[KP_L_HIP, 1]      + kps[KP_R_HIP, 1])      / 2.0
            torso_h = abs(sh_cy - hp_cy)
            if torso_h < 5:
                continue
            lean = abs(sh_cx - hp_cx) / torso_h
            scores.append(min(1.0, lean / 0.5))
        return float(np.max(scores)) if scores else 0.0

    def _score_elbow_raise(self, all_kps: list[np.ndarray]) -> float:
        scores = []
        for kps in all_kps:
            if kps.shape != (N_KP, 3):
                continue
            for el_idx, sh_idx in [(KP_L_ELBOW, KP_L_SHOULDER),
                                   (KP_R_ELBOW, KP_R_SHOULDER)]:
                if not (self._valid_kp(kps, el_idx) and self._valid_kp(kps, sh_idx)):
                    continue
                rise = kps[sh_idx, 1] - kps[el_idx, 1]  # positive = elbow above shoulder
                person_h = self._estimate_person_height(kps)
                if person_h < 10:
                    continue
                if rise > 0:
                    scores.append(min(1.0, rise / (person_h * 0.2)))
        return float(np.max(scores)) if scores else 0.0

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _arm_extension_ratio(shoulder: np.ndarray, elbow: np.ndarray,
                              wrist: np.ndarray) -> float:
        upper = float(np.linalg.norm(shoulder[:2] - elbow[:2]))
        lower = float(np.linalg.norm(elbow[:2] - wrist[:2]))
        total = float(np.linalg.norm(shoulder[:2] - wrist[:2]))
        if upper + lower < 1e-6:
            return 0.0
        return total / (upper + lower)

    def _estimate_person_height(self, kps: np.ndarray) -> float:
        if kps.shape != (N_KP, 3):
            return 0.0
        valid_y = [kps[i, 1] for i in range(N_KP) if kps[i, 2] >= CONF_THRESHOLD]
        if len(valid_y) < 2:
            return 0.0
        return float(max(valid_y) - min(valid_y))

    # ------------------------------------------------------------------
    # Keypoint extraction — robust to all YOLO output shapes
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_keypoints(results: Any) -> list[np.ndarray]:
        """Extract per-person (17,3) keypoint arrays from YOLOv8 results."""
        all_kps: list[np.ndarray] = []
        for result in results:
            if result.keypoints is None:
                continue
            kps_data = result.keypoints.data
            if kps_data is None:
                continue
            try:
                arr = kps_data.cpu().numpy() if hasattr(kps_data, "cpu") else np.array(kps_data)
            except Exception:
                continue
            # arr shape: (N_persons, N_keypoints, 3)
            if arr.ndim != 3:
                continue
            for person_kps in arr:
                # Guard: must be exactly (17, 3)
                if person_kps.shape == (N_KP, 3):
                    all_kps.append(person_kps.astype(np.float32))
                else:
                    logger.debug(
                        "Skipping person with unexpected keypoint shape: %s",
                        person_kps.shape,
                    )
        return all_kps

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    @staticmethod
    def _load_model(model_path: str | Path) -> Any:
        try:
            from ultralytics import YOLO
            path = Path(model_path)
            if not path.exists():
                logger.error(
                    "Model not found: '%s'. "
                    "Make sure yolov8n-pose.pt is in the project root.", path
                )
                return None
            model = YOLO(str(path))
            logger.info("Loaded pose model: %s", path)
            return model
        except ImportError:
            logger.error("ultralytics not installed. Run: pip install ultralytics")
            return None
        except Exception as exc:
            logger.error("Failed to load pose model: %s", exc)
            return None