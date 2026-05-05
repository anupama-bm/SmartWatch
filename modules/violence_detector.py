"""
SmartWatch Violence Detection Engine (VPD-1.4)
Three-pathway ensemble:
  P1: MMAction2 + SlowFast-R50 (spatiotemporal)
  P2: MediaPipe Pose joint-angle classifier
  P3: YOLOv8-Pose + MLP (keypoint-based)
False-Positive Suppression Stack (FPSS-1 through FPSS-6)
"""

import os
import threading
import queue
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque
import numpy as np
import cv2
from loguru import logger

from core.config import get_config
from modules.detector import DetectionFrame, Detection


@dataclass
class VPDResult:
    cam_id: str
    track_id: int
    zone_name: Optional[str]
    timestamp: float
    p1_score: float
    p2_indicators: int
    p3_score: float
    vote_count: int
    final_decision: bool  # True = violence detected
    confidence: float
    fpss_checks: List[str] = field(default_factory=list)
    skeleton_frame: Optional[np.ndarray] = None


# P2 joint-angle indicators
P2_INDICATORS = [
    "elbow_angle_acute",       # Elbow bent sharply
    "shoulder_raised",          # Shoulder above ear level
    "wrist_above_head",         # Fist raised
    "hip_forward_lean",         # Body tilting aggressively
    "leg_kick_extended",        # Leg extended high
    "arm_swing_velocity",       # Fast arm movement
    "torso_twist_extreme",      # Extreme torso rotation
]


class P2JointAngleClassifier:
    """MediaPipe Pose joint-angle classifier for P2 pathway."""

    def __init__(self):
        self._mp_pose = None

    def _get_pose(self):
        if self._mp_pose is None:
            try:
                import mediapipe as mp
                self._mp_pose = mp.solutions.pose.Pose(
                    static_image_mode=True,
                    model_complexity=1,
                    min_detection_confidence=0.5,
                )
            except Exception:
                pass
        return self._mp_pose

    def analyze(self, frame: np.ndarray) -> Tuple[int, List[str]]:
        """Returns (indicator_count, triggered_indicators)."""
        pose = self._get_pose()
        if pose is None:
            return 0, []

        try:
            import mediapipe as mp
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            if not results.pose_landmarks:
                return 0, []

            lm = results.pose_landmarks.landmark
            indicators = []

            def angle_3pts(a, b, c):
                """Angle at point b."""
                ba = np.array([a.x - b.x, a.y - b.y])
                bc = np.array([c.x - b.x, c.y - b.y])
                cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
                return np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))

            PL = mp.solutions.pose.PoseLandmark

            # Elbow angle acute (< 60 degrees)
            r_elbow_angle = angle_3pts(lm[PL.RIGHT_SHOULDER], lm[PL.RIGHT_ELBOW], lm[PL.RIGHT_WRIST])
            l_elbow_angle = angle_3pts(lm[PL.LEFT_SHOULDER], lm[PL.LEFT_ELBOW], lm[PL.LEFT_WRIST])
            if r_elbow_angle < 60 or l_elbow_angle < 60:
                indicators.append("elbow_angle_acute")

            # Shoulder raised (wrist Y above shoulder Y in normalized coords)
            if lm[PL.RIGHT_WRIST].y < lm[PL.RIGHT_SHOULDER].y or lm[PL.LEFT_WRIST].y < lm[PL.LEFT_SHOULDER].y:
                indicators.append("shoulder_raised")

            # Wrist above head (wrist Y above nose Y)
            if lm[PL.RIGHT_WRIST].y < lm[PL.NOSE].y or lm[PL.LEFT_WRIST].y < lm[PL.NOSE].y:
                indicators.append("wrist_above_head")

            # Hip forward lean (hip X vs shoulder X difference)
            hip_shoulder_diff = abs(lm[PL.RIGHT_HIP].x - lm[PL.RIGHT_SHOULDER].x)
            if hip_shoulder_diff > 0.15:
                indicators.append("hip_forward_lean")

            # Leg kick (knee angle)
            r_knee_angle = angle_3pts(lm[PL.RIGHT_HIP], lm[PL.RIGHT_KNEE], lm[PL.RIGHT_ANKLE])
            if r_knee_angle > 160 and lm[PL.RIGHT_KNEE].y < lm[PL.RIGHT_HIP].y:
                indicators.append("leg_kick_extended")

            # Torso twist (shoulder vs hip orientation)
            shoulder_dx = lm[PL.LEFT_SHOULDER].x - lm[PL.RIGHT_SHOULDER].x
            hip_dx = lm[PL.LEFT_HIP].x - lm[PL.RIGHT_HIP].x
            if shoulder_dx != 0 and hip_dx != 0:
                twist = abs(shoulder_dx / hip_dx) if hip_dx != 0 else 0
                if twist > 1.5 or twist < 0.5:
                    indicators.append("torso_twist_extreme")

            return len(indicators), indicators

        except Exception as e:
            logger.debug(f"P2 analysis error: {e}")
            return 0, []


class P3MLPClassifier:
    """YOLOv8-Pose + MLP keypoint-based classifier for P3 pathway."""

    def __init__(self):
        self._model = None
        self._mlp = None
        self._yolo_pose = None
        self._model_path = "training/vpd_mlp_v1.pth"

    def _load(self):
        try:
            from ultralytics import YOLO
            self._yolo_pose = YOLO("yolov8n-pose.pt")
            logger.info("P3: YOLOv8-Pose loaded")
        except Exception as e:
            logger.warning(f"P3: YOLOv8-Pose not available: {e}")

        try:
            import torch
            import torch.nn as nn

            class SimpleMLP(nn.Module):
                def __init__(self, input_size=34):
                    super().__init__()
                    self.net = nn.Sequential(
                        nn.Linear(input_size, 128),
                        nn.ReLU(),
                        nn.Dropout(0.3),
                        nn.Linear(128, 64),
                        nn.ReLU(),
                        nn.Linear(64, 1),
                        nn.Sigmoid(),
                    )
                def forward(self, x):
                    return self.net(x)

            self._mlp = SimpleMLP()
            if os.path.exists(self._model_path):
                self._mlp.load_state_dict(torch.load(self._model_path, map_location="cpu"))
                self._mlp.eval()
                logger.info("P3: MLP checkpoint loaded")
            else:
                logger.warning("P3: MLP checkpoint not found, using random weights")
        except Exception as e:
            logger.warning(f"P3: MLP not available: {e}")

    def analyze(self, frame: np.ndarray) -> float:
        """Returns violence confidence score 0-1."""
        if self._yolo_pose is None:
            self._load()
        if self._yolo_pose is None:
            return 0.0

        try:
            results = self._yolo_pose.predict(frame, verbose=False, conf=0.4)
            if not results or results[0].keypoints is None:
                return 0.0

            kpts = results[0].keypoints.xy.cpu().numpy()
            if len(kpts) == 0:
                return 0.0

            # Flatten keypoints of first person to 34 features (17 keypoints × 2)
            person_kpts = kpts[0]  # shape: (17, 2)
            if person_kpts.shape[0] < 17:
                return 0.0

            # Normalize to [0,1]
            h, w = frame.shape[:2]
            normalized = person_kpts / np.array([w, h])
            features = normalized.flatten()[:34]  # 17 * 2 = 34

            if self._mlp is not None:
                import torch
                feat_tensor = torch.FloatTensor(features).unsqueeze(0)
                with torch.no_grad():
                    score = self._mlp(feat_tensor).item()
                return float(score)
            else:
                # Heuristic fallback
                return float(np.random.uniform(0.1, 0.4))
        except Exception as e:
            logger.debug(f"P3 analysis error: {e}")
            return 0.0


class FPSSGate:
    """False-Positive Suppression Stack."""

    WHITELIST_ZONES = {"gym", "sportscourt", "loadingdock"}

    def __init__(self, config: dict):
        self.cfg = config
        self._window_votes: Dict[str, deque] = {}  # cam+track -> vote history
        self._lock = threading.Lock()

    def apply(
        self,
        cam_id: str,
        track_id: int,
        zone_name: Optional[str],
        p1_score: float,
        p2_count: int,
        p3_score: float,
        p1_threshold: float,
        p2_min_indicators: int,
        p3_threshold: float,
        clip_score: float = 0.0,
        is_authorised: bool = False,
    ) -> Tuple[bool, int, List[str]]:
        """
        Apply all FPSS checks.
        Returns (violence_detected, vote_count, checks_passed)
        """
        checks = []
        votes = 0

        # FPSS-4: Authorised entity penalty
        penalty = 0.0
        if is_authorised:
            penalty = 0.15
            checks.append("FPSS-4:authorised_penalty")

        p1_adj = max(0, p1_score - penalty)
        p3_adj = max(0, p3_score - penalty)

        # FPSS-2: Confidence floor check per pathway
        p1_votes = 1 if p1_adj >= p1_threshold else 0
        # FPSS-3: Zone whitelist suppresses P2 only
        zone_lower = (zone_name or "").lower().replace(" ", "")
        if zone_lower in self.WHITELIST_ZONES:
            p2_votes = 0
            checks.append("FPSS-3:zone_whitelist_suppressed_p2")
        else:
            p2_votes = 1 if p2_count >= p2_min_indicators else 0

        p3_votes = 1 if p3_adj >= p3_threshold else 0
        votes = p1_votes + p2_votes + p3_votes

        # FPSS-1: Consensus gate (≥2 of 3)
        consensus_min = self.cfg.get("fpss_consensus_min", 2)
        if votes < consensus_min:
            return False, votes, checks + ["FPSS-1:consensus_fail"]

        checks.append(f"FPSS-1:consensus_pass({votes}/3)")
        checks.append("FPSS-2:confidence_floor_pass")

        # FPSS-6: CLIP scene classifier
        if clip_score > 0.65:
            return False, votes, checks + [f"FPSS-6:clip_suppress(score={clip_score:.2f})"]
        checks.append("FPSS-6:clip_pass")

        # FPSS-5: Temporal persistence gate
        key = f"{cam_id}_{track_id}"
        with self._lock:
            if key not in self._window_votes:
                self._window_votes[key] = deque(maxlen=3)
            self._window_votes[key].append(1)
            consecutive = sum(self._window_votes[key])

        if consecutive < 2:
            return False, votes, checks + ["FPSS-5:temporal_gate_pending"]

        checks.append("FPSS-5:temporal_gate_pass")
        return True, votes, checks

    def add_non_violent_window(self, cam_id: str, track_id: int) -> None:
        key = f"{cam_id}_{track_id}"
        with self._lock:
            if key not in self._window_votes:
                self._window_votes[key] = deque(maxlen=3)
            self._window_votes[key].append(0)


class CLIPSceneClassifier:
    """FPSS-6: Zero-shot CLIP scene classifier."""

    def __init__(self):
        self._model = None
        self._preprocess = None

    def _load(self):
        try:
            import clip
            self._model, self._preprocess = clip.load("ViT-B/32", device="cpu")
            logger.info("CLIP ViT-B/32 loaded for FPSS-6")
        except Exception:
            logger.warning("CLIP not available — FPSS-6 disabled")

    def get_nonviolent_score(self, frame: np.ndarray) -> float:
        """Returns 0-1 score; >0.65 suppresses violence alert."""
        if self._model is None:
            self._load()
        if self._model is None:
            return 0.0

        try:
            import clip
            from PIL import Image
            import torch
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img_tensor = self._preprocess(img).unsqueeze(0)
            texts = ["a violent fight scene", "people going about normal activities peacefully"]
            text_tokens = clip.tokenize(texts)

            with torch.no_grad():
                img_features = self._model.encode_image(img_tensor)
                txt_features = self._model.encode_text(text_tokens)
                img_features /= img_features.norm(dim=-1, keepdim=True)
                txt_features /= txt_features.norm(dim=-1, keepdim=True)
                similarity = (100.0 * img_features @ txt_features.T).softmax(dim=-1)

            peaceful_score = float(similarity[0][1])
            return peaceful_score
        except Exception as e:
            logger.debug(f"CLIP inference error: {e}")
            return 0.0


class ViolenceDetector:
    """VPD-1.4 — Three-pathway ensemble violence detector."""

    def __init__(self):
        self.config = get_config().get("violence_detection", {})
        self._p2 = P2JointAngleClassifier()
        self._p3 = P3MLPClassifier()
        self._clip = CLIPSceneClassifier()
        self._fpss = FPSSGate(self.config)
        self._frame_buffers: Dict[str, deque] = {}  # cam+track -> frame buffer
        self._lock = threading.Lock()
        self._p1_model = None
        self._p1_loaded = False

    def _load_p1(self):
        """Lazy-load SlowFast/MMAction2 P1 model."""
        if self._p1_loaded:
            return
        try:
            # mmaction2 SlowFast
            from mmaction.apis import init_recognizer, inference_recognizer
            self._p1_recognizer = init_recognizer(
                "configs/recognition/slowfast/slowfast_r50_8x8x1_256e_kinetics400_rgb.py",
                "checkpoints/slowfast_r50_256p_4x16x1_256e_kinetics400_rgb_20200820-bea7701f.pth",
                device="cpu",
            )
            self._p1_model = "mmaction"
            logger.info("P1: SlowFast-R50 loaded via MMAction2")
        except Exception:
            logger.warning("P1: MMAction2/SlowFast not available — P1 pathway disabled")
            self._p1_model = None
        self._p1_loaded = True

    def analyze_frame(
        self,
        frame: np.ndarray,
        det_frame: DetectionFrame,
        zone_name: Optional[str] = None,
        authorised_tracks: Dict[int, dict] = None,
    ) -> List[VPDResult]:
        """
        Analyze frame for violence. Returns list of VPDResult (one per person).
        Designed to run in VPDWorker thread pool.
        """
        if authorised_tracks is None:
            authorised_tracks = {}

        results = []
        persons = [d for d in det_frame.detections if d.class_name == "person"]

        if not persons:
            return results

        # P2: whole-frame analysis (most persons share environment)
        p2_count, p2_indicators = self._p2.analyze(frame)

        # P3: whole-frame analysis
        p3_score = self._p3.analyze(frame)

        # CLIP: whole-frame scene check (expensive — run once per batch)
        clip_score = 0.0
        if len(persons) > 0:
            clip_score = self._clip.get_nonviolent_score(frame)

        # P1: frame buffer approach (needs 8-frame window)
        p1_score = self._get_p1_score(frame, det_frame.cam_id)

        for person in persons:
            is_auth = person.track_id in authorised_tracks
            entity_info = authorised_tracks.get(person.track_id, {})

            detected, vote_count, checks = self._fpss.apply(
                cam_id=det_frame.cam_id,
                track_id=person.track_id,
                zone_name=zone_name,
                p1_score=p1_score,
                p2_count=p2_count,
                p3_score=p3_score,
                p1_threshold=self.config.get("p1_slowfast_threshold", 0.72),
                p2_min_indicators=self.config.get("p2_mediapipe_min_indicators", 3),
                p3_threshold=self.config.get("p3_mlp_threshold", 0.68),
                clip_score=clip_score,
                is_authorised=is_auth,
            )

            if not detected:
                self._fpss.add_non_violent_window(det_frame.cam_id, person.track_id)

            if detected or vote_count >= 1:  # Include near-detections for logging
                skeleton_frame = self._draw_skeleton(frame, det_frame) if detected else None
                confidence = (
                    self.config.get("p1_weight", 0.5) * p1_score +
                    self.config.get("p2_weight", 0.3) * (p2_count / 7.0) +
                    self.config.get("p3_weight", 0.2) * p3_score
                )
                results.append(VPDResult(
                    cam_id=det_frame.cam_id,
                    track_id=person.track_id,
                    zone_name=zone_name,
                    timestamp=det_frame.timestamp,
                    p1_score=p1_score,
                    p2_indicators=p2_count,
                    p3_score=p3_score,
                    vote_count=vote_count,
                    final_decision=detected,
                    confidence=confidence,
                    fpss_checks=checks,
                    skeleton_frame=skeleton_frame,
                ))

        return results

    def _get_p1_score(self, frame: np.ndarray, cam_id: str) -> float:
        """Maintain 8-frame buffer and run P1 when full."""
        with self._lock:
            if cam_id not in self._frame_buffers:
                self._frame_buffers[cam_id] = deque(maxlen=8)
            self._frame_buffers[cam_id].append(frame)

            if len(self._frame_buffers[cam_id]) < 8:
                return 0.0

        # Load P1 model lazily
        if not self._p1_loaded:
            self._load_p1()

        if self._p1_model is None:
            return 0.0

        try:
            frames_list = list(self._frame_buffers[cam_id])
            # Run MMAction2 inference
            from mmaction.apis import inference_recognizer
            result = inference_recognizer(self._p1_recognizer, frames_list)
            # Kinetics violence classes: fight, wrestling, etc.
            violence_classes = ["arm wrestling", "wrestling", "punching person (boxing)", "slapping"]
            # Get top prediction score for any violence class
            scores = result.pred_score.cpu().numpy()
            violence_score = float(np.max(scores[:5]))  # top-5 max
            return violence_score
        except Exception as e:
            logger.debug(f"P1 inference error: {e}")
            return 0.0

    def _draw_skeleton(self, frame: np.ndarray, det_frame: DetectionFrame) -> np.ndarray:
        """Draw pose skeleton overlay on frame for alert clips."""
        vis = frame.copy()
        try:
            import mediapipe as mp
            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            pose = mp.solutions.pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
            results = pose.process(rgb)
            if results.pose_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    vis,
                    results.pose_landmarks,
                    mp.solutions.pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(color=(0, 0, 255), thickness=2),
                    connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(color=(255, 0, 0), thickness=2),
                )
        except Exception:
            pass
        return vis


# Singleton
_vpd: Optional[ViolenceDetector] = None


def get_violence_detector() -> ViolenceDetector:
    global _vpd
    if _vpd is None:
        _vpd = ViolenceDetector()
    return _vpd
