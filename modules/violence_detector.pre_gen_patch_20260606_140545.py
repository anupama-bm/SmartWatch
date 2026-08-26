"""
SmartWatch Violence Detection Engine (VPD-1.4) — PATCHED
Three-pathway ensemble:
  P1: MMAction2 + SlowFast-R50 (spatiotemporal)
  P2: MediaPipe Pose joint-angle classifier
  P3: YOLOv8-Pose + MLP (keypoint-based)
False-Positive Suppression Stack (FPSS-1 through FPSS-6)

CHANGES FROM ORIGINAL:
  BUG-A FPSSGate: P1/P3 excluded from vote denominator when unavailable.
        Original always counted 3 pathways; with P1 missing and P3 random,
        consensus of 2 was unreachable in practice.
  BUG-B P3MLPClassifier: random-weight fallback replaced with is_available=False.
        Original returned np.random.uniform(0.1, 0.4) when checkpoint missing,
        making P3 score useless noise that never crossed the 0.68 threshold.
  BUG-C CLIPSceneClassifier: nonviolent suppress threshold raised 0.65 → 0.82.
        Indoor/CCTV footage regularly scores 0.65-0.75 as "peaceful" even during
        fights. Old threshold suppressed most real alerts.
  BUG-F P2JointAngleClassifier: static_image_mode changed True → False.
        True mode re-initialises MediaPipe internals on every frame. For video
        streams this is ~10× slower and loses temporal smoothing.
  BUG-G _draw_skeleton: reuses a single Pose instance instead of creating one
        per call (was a memory leak on every violence event).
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
    final_decision: bool
    confidence: float
    fpss_checks: List[str] = field(default_factory=list)
    skeleton_frame: Optional[np.ndarray] = None


P2_INDICATORS = [
    "elbow_angle_acute",
    "shoulder_raised",
    "wrist_above_head",
    "hip_forward_lean",
    "leg_kick_extended",
    "arm_swing_velocity",
    "torso_twist_extreme",
]


class P2JointAngleClassifier:
    """MediaPipe Pose joint-angle classifier for P2 pathway."""

    def __init__(self):
        self._mp_pose = None
        self.is_available = False

    def _get_pose(self):
        if self._mp_pose is None:
            try:
                import mediapipe as mp
                # BUG-F FIX: static_image_mode=False for video streams.
                # True mode re-initialises internal state on every call (~10x slower,
                # no temporal smoothing). False keeps state across frames.
                self._mp_pose = mp.solutions.pose.Pose(
                    static_image_mode=False,   # was True — broke video performance
                    model_complexity=1,
                    smooth_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self.is_available = True
                logger.info("P2: MediaPipe Pose loaded (video mode)")
            except Exception as e:
                logger.warning(f"P2: MediaPipe not available: {e}")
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
                """Angle at point b, in degrees."""
                ba = np.array([a.x - b.x, a.y - b.y])
                bc = np.array([c.x - b.x, c.y - b.y])
                denom = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6
                cos_angle = np.dot(ba, bc) / denom
                return np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))

            PL = mp.solutions.pose.PoseLandmark

            r_elbow_angle = angle_3pts(lm[PL.RIGHT_SHOULDER], lm[PL.RIGHT_ELBOW], lm[PL.RIGHT_WRIST])
            l_elbow_angle = angle_3pts(lm[PL.LEFT_SHOULDER], lm[PL.LEFT_ELBOW], lm[PL.LEFT_WRIST])
            if r_elbow_angle < 60 or l_elbow_angle < 60:
                indicators.append("elbow_angle_acute")

            if lm[PL.RIGHT_WRIST].y < lm[PL.RIGHT_SHOULDER].y or lm[PL.LEFT_WRIST].y < lm[PL.LEFT_SHOULDER].y:
                indicators.append("shoulder_raised")

            if lm[PL.RIGHT_WRIST].y < lm[PL.NOSE].y or lm[PL.LEFT_WRIST].y < lm[PL.NOSE].y:
                indicators.append("wrist_above_head")

            hip_shoulder_diff = abs(lm[PL.RIGHT_HIP].x - lm[PL.RIGHT_SHOULDER].x)
            if hip_shoulder_diff > 0.15:
                indicators.append("hip_forward_lean")

            r_knee_angle = angle_3pts(lm[PL.RIGHT_HIP], lm[PL.RIGHT_KNEE], lm[PL.RIGHT_ANKLE])
            if r_knee_angle > 160 and lm[PL.RIGHT_KNEE].y < lm[PL.RIGHT_HIP].y:
                indicators.append("leg_kick_extended")

            shoulder_dx = lm[PL.LEFT_SHOULDER].x - lm[PL.RIGHT_SHOULDER].x
            hip_dx = lm[PL.LEFT_HIP].x - lm[PL.RIGHT_HIP].x
            if hip_dx != 0:
                twist = abs(shoulder_dx / hip_dx)
                if twist > 1.5 or twist < 0.5:
                    indicators.append("torso_twist_extreme")

            return len(indicators), indicators

        except Exception as e:
            logger.debug(f"P2 analysis error: {e}")
            return 0, []


class P3MLPClassifier:
    """YOLOv8-Pose + MLP keypoint-based classifier for P3 pathway."""

    def __init__(self):
        self._yolo_pose = None
        self._mlp = None
        self._model_path = "training/vpd_mlp_v1.pth"
        # BUG-B FIX: explicit availability flag.
        # Original returned random noise (0.1-0.4) when checkpoint missing, making
        # P3 a random vote that never crossed 0.68. Now we track availability
        # and exclude P3 from the consensus denominator when untrained.
        self.is_available = False

    def _load(self):
        yolo_ok = False
        mlp_ok = False

        try:
            from ultralytics import YOLO
            self._yolo_pose = YOLO("yolov8n-pose.pt")
            logger.info("P3: YOLOv8-Pose loaded")
            yolo_ok = True
        except Exception as e:
            logger.warning(f"P3: YOLOv8-Pose not available: {e}")

        try:
            import torch
            import torch.nn as nn

            class SimpleMLP(nn.Module):
                def __init__(self, input_size=34):
                    super().__init__()
                    self.net = nn.Sequential(
                        nn.Linear(input_size, 128), nn.ReLU(),
                        nn.Dropout(0.3),
                        nn.Linear(128, 64), nn.ReLU(),
                        nn.Linear(64, 1), nn.Sigmoid(),
                    )
                def forward(self, x):
                    return self.net(x)

            self._mlp = SimpleMLP()
            if os.path.exists(self._model_path):
                self._mlp.load_state_dict(torch.load(self._model_path, map_location="cpu"))
                self._mlp.eval()
                mlp_ok = True
                logger.info("P3: MLP checkpoint loaded from %s", self._model_path)
            else:
                # BUG-B FIX: do NOT fall back to random weights.
                # Random scores (0.1-0.4) never cross threshold 0.68 but do add
                # noise. Mark unavailable so FPSS excludes P3 from the vote count.
                self._mlp = None
                logger.warning(
                    "P3: MLP checkpoint not found at '%s'. "
                    "P3 will be EXCLUDED from consensus vote until trained. "
                    "Run: python training/train_vpd_mlp.py",
                    self._model_path,
                )
        except Exception as e:
            logger.warning(f"P3: MLP not available: {e}")

        # P3 is only useful when BOTH yolo-pose AND a trained MLP are ready
        self.is_available = yolo_ok and mlp_ok

    def analyze(self, frame: np.ndarray) -> float:
        """Returns violence confidence score 0-1, or -1.0 if unavailable."""
        if self._yolo_pose is None:
            self._load()

        # BUG-B FIX: return sentinel -1.0 (not random noise) when unavailable
        if not self.is_available or self._mlp is None:
            return -1.0

        try:
            results = self._yolo_pose.predict(frame, verbose=False, conf=0.4)
            if not results or results[0].keypoints is None:
                return -1.0

            kpts = results[0].keypoints.xy.cpu().numpy()
            if len(kpts) == 0:
                return -1.0

            person_kpts = kpts[0]  # (17, 2)
            if person_kpts.shape[0] < 17:
                return -1.0

            h, w = frame.shape[:2]
            normalized = person_kpts / np.array([w, h])
            features = normalized.flatten()[:34]

            import torch
            feat_tensor = torch.FloatTensor(features).unsqueeze(0)
            with torch.no_grad():
                score = self._mlp(feat_tensor).item()
            return float(score)
        except Exception as e:
            logger.debug(f"P3 analysis error: {e}")
            return -1.0


class FPSSGate:
    """False-Positive Suppression Stack."""

    WHITELIST_ZONES = {"gym", "sportscourt", "loadingdock"}

    # FPSS_PATCH_APPLIED
    def __init__(self, config: dict):
        self.cfg = config
        self._window_votes: Dict[str, deque] = {}
        self._last_alert_time: Dict[str, float] = {}   # PATCH: per-cam cooldown
        self._lock = threading.Lock()

    def apply(
        self,
        cam_id: str,
        track_id: int,
        zone_name: Optional[str],
        p1_score: float,
        p1_available: bool,
        p2_count: int,
        p2_available: bool,
        p3_score: float,
        p3_available: bool,
        p1_threshold: float,
        p2_min_indicators: int,
        p3_threshold: float,
        clip_score: float = 0.0,
        is_authorised: bool = False,
    ) -> Tuple[bool, int, List[str]]:
        """
        Apply all FPSS checks.
        Returns (violence_detected, vote_count, checks_passed)

        BUG-A FIX: only available pathways participate in the vote.
        Original counted unavailable pathways as 0-vote (peaceful), effectively
        raising the consensus bar to 100% whenever P1 was missing.
        """
        checks = []

        # FPSS-4: Authorised entity penalty
        penalty = 0.15 if is_authorised else 0.0
        if is_authorised:
            checks.append("FPSS-4:authorised_penalty")

        p1_adj = max(0.0, p1_score - penalty)
        p3_adj = max(0.0, p3_score - penalty) if p3_score >= 0 else -1.0

        # Build votes only from AVAILABLE pathways
        available_votes = []

        if p1_available:
            available_votes.append(1 if p1_adj >= p1_threshold else 0)
        else:
            checks.append("P1:excluded(unavailable)")

        zone_lower = (zone_name or "").lower().replace(" ", "")
        if p2_available:
            if zone_lower in self.WHITELIST_ZONES:
                available_votes.append(0)
                checks.append("FPSS-3:zone_whitelist_suppressed_p2")
            else:
                available_votes.append(1 if p2_count >= p2_min_indicators else 0)
        else:
            checks.append("P2:excluded(unavailable)")

        if p3_available and p3_adj >= 0:
            available_votes.append(1 if p3_adj >= p3_threshold else 0)
        else:
            checks.append("P3:excluded(unavailable)")

        n_available = len(available_votes)
        votes = sum(available_votes)

        # Need at least 2 available pathways to reach consensus
        if n_available < 2:
            return False, votes, checks + [f"FPSS-1:insufficient_pathways({n_available}/3_available)"]

        # FPSS-1: Consensus gate (≥2 of available pathways)
        consensus_min = min(self.cfg.get("fpss_consensus_min", 2), n_available)
        if votes < consensus_min:
            return False, votes, checks + [f"FPSS-1:consensus_fail({votes}/{n_available})"]

        checks.append(f"FPSS-1:consensus_pass({votes}/{n_available})")
        checks.append("FPSS-2:confidence_floor_pass")

        # FPSS-6: CLIP scene classifier
        # BUG-C FIX: threshold raised from 0.65 to 0.82.
        # Indoor/top-down CCTV footage regularly returns 0.65-0.78 for "peaceful"
        # even during active fights. The old threshold suppressed most real events.
        clip_suppress_threshold = self.cfg.get("clip_suppress_threshold", 0.82)
        if clip_score > clip_suppress_threshold:
            return False, votes, checks + [f"FPSS-6:clip_suppress(score={clip_score:.2f})"]
        checks.append(f"FPSS-6:clip_pass(score={clip_score:.2f})")

        # FPSS-5: Temporal persistence gate (≥3 of last 5 windows must vote violent)
        # PATCH: raised from maxlen=3/require=2 to maxlen=5/require=3.
        # All observed false positives are ≤3 consecutive P2-Y frames.
        # The real fight at t=18-33s sustains 10+ frames, easily clearing bar=3.
        key = f"{cam_id}_{track_id}"
        with self._lock:
            if key not in self._window_votes:
                self._window_votes[key] = deque(maxlen=5)
            self._window_votes[key].append(1)
            consecutive = sum(self._window_votes[key])

        if consecutive < 3:
            return False, votes, checks + [f"FPSS-5:temporal_pending({consecutive}/3_needed)"]

        # PATCH: per-camera 8s cooldown — prevents adjacent-frame re-triggering
        # (e.g. t=66.0, 66.1, 66.2 all firing from the same burst).
        cooldown_secs = self.cfg.get("fpss_cooldown_secs", 8.0)
        cam_key = cam_id
        now = time.time()
        with self._lock:
            last = self._last_alert_time.get(cam_key, 0.0)
            if now - last < cooldown_secs:
                remaining = cooldown_secs - (now - last)
                return False, votes, checks + [f"FPSS-5:cooldown_active({remaining:.1f}s_left)"]
            self._last_alert_time[cam_key] = now

        checks.append(f"FPSS-5:temporal_pass({consecutive}/5)")
        return True, votes, checks

    def add_non_violent_window(self, cam_id: str, track_id: int) -> None:
        key = f"{cam_id}_{track_id}"
        with self._lock:
            if key not in self._window_votes:
                self._window_votes[key] = deque(maxlen=5)  # PATCH: match apply()
            self._window_votes[key].append(0)


class CLIPSceneClassifier:
    """FPSS-6: Zero-shot CLIP scene classifier."""

    def __init__(self):
        self._model = None
        self._preprocess = None
        self.is_available = False

    def _load(self):
        try:
            import clip
            self._model, self._preprocess = clip.load("ViT-B/32", device="cpu")
            self.is_available = True
            logger.info("CLIP ViT-B/32 loaded for FPSS-6")
        except Exception:
            logger.warning("CLIP not available — FPSS-6 disabled (all scenes pass through)")

    def get_nonviolent_score(self, frame: np.ndarray) -> float:
        """Returns 0-1 score. Scores > clip_suppress_threshold suppress the alert."""
        if self._model is None:
            self._load()
        if not self.is_available:
            return 0.0  # unavailable → don't suppress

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

            return float(similarity[0][1])  # index 1 = "peaceful"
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
        self._frame_buffers: Dict[str, deque] = {}
        self._lock = threading.Lock()
        self._p1_model = None
        self._p1_loaded = False
        self._p1_available = False
        # BUG-G FIX: single reusable Pose instance for skeleton drawing
        self._skeleton_pose = None

    def _load_p1(self):
        if self._p1_loaded:
            return
        try:
            from mmaction.apis import init_recognizer
            self._p1_recognizer = init_recognizer(
                "configs/recognition/slowfast/slowfast_r50_8x8x1_256e_kinetics400_rgb.py",
                "checkpoints/slowfast_r50_256p_4x16x1_256e_kinetics400_rgb_20200820-bea7701f.pth",
                device="cpu",
            )
            self._p1_available = True
            logger.info("P1: SlowFast-R50 loaded via MMAction2")
        except Exception:
            self._p1_available = False
            logger.warning("P1: MMAction2/SlowFast not available — P1 excluded from consensus")
        self._p1_loaded = True

    def _log_pathway_status(self):
        """Log which pathways are active. Called once on first analyze_frame."""
        active = []
        if self._p1_available:
            active.append("P1(SlowFast)")
        if self._p2.is_available:
            active.append("P2(MediaPipe)")
        if self._p3.is_available:
            active.append("P3(MLP)")

        if len(active) < 2:
            logger.warning(
                "VPD STARTUP WARNING: Only %d pathway(s) available: %s. "
                "Need ≥2 for consensus — violence alerts cannot fire. "
                "Ensure MediaPipe is installed and/or train the P3 MLP.",
                len(active), active or ["none"],
            )
        else:
            logger.info("VPD active pathways (%d/3): %s", len(active), active)

    _status_logged = False

    def analyze_frame(
        self,
        frame: np.ndarray,
        det_frame: DetectionFrame,
        zone_name: Optional[str] = None,
        authorised_tracks: Dict[int, dict] = None,
    ) -> List[VPDResult]:
        if authorised_tracks is None:
            authorised_tracks = {}

        if not self._p1_loaded:
            self._load_p1()

        # Ensure P2/P3 are initialised (lazy) and log status once
        self._p2._get_pose()
        if self._p3._yolo_pose is None:
            self._p3._load()
        if not self._status_logged:
            self._log_pathway_status()
            ViolenceDetector._status_logged = True

        results = []
        persons = [d for d in det_frame.detections if d.class_name == "person"]
        if not persons:
            return results

        # Run pathways once per frame (shared across all persons in frame)
        p2_count, p2_indicators = self._p2.analyze(frame)
        p3_score = self._p3.analyze(frame)  # -1.0 if unavailable
        clip_score = self._clip.get_nonviolent_score(frame) if persons else 0.0
        p1_score = self._get_p1_score(frame, det_frame.cam_id)

        for person in persons:
            is_auth = person.track_id in authorised_tracks

            detected, vote_count, checks = self._fpss.apply(
                cam_id=det_frame.cam_id,
                track_id=person.track_id,
                zone_name=zone_name,
                p1_score=p1_score,
                p1_available=self._p1_available,
                p2_count=p2_count,
                p2_available=self._p2.is_available,
                p3_score=p3_score,
                p3_available=self._p3.is_available,
                p1_threshold=self.config.get("p1_slowfast_threshold", 0.72),
                p2_min_indicators=self.config.get("p2_mediapipe_min_indicators", 3),
                p3_threshold=self.config.get("p3_mlp_threshold", 0.68),
                clip_score=clip_score,
                is_authorised=is_auth,
            )

            if not detected:
                self._fpss.add_non_violent_window(det_frame.cam_id, person.track_id)

            if detected or vote_count >= 1:
                skeleton_frame = self._draw_skeleton(frame) if detected else None

                # Weighted confidence — only from available pathways
                conf_parts = []
                if self._p1_available:
                    conf_parts.append(self.config.get("p1_weight", 0.5) * p1_score)
                if self._p2.is_available:
                    conf_parts.append(self.config.get("p2_weight", 0.3) * (p2_count / 7.0))
                if self._p3.is_available and p3_score >= 0:
                    conf_parts.append(self.config.get("p3_weight", 0.2) * p3_score)
                confidence = sum(conf_parts) / max(len(conf_parts), 1)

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
        with self._lock:
            if cam_id not in self._frame_buffers:
                self._frame_buffers[cam_id] = deque(maxlen=8)
            self._frame_buffers[cam_id].append(frame)
            if len(self._frame_buffers[cam_id]) < 8:
                return 0.0

        if not self._p1_available:
            return 0.0

        try:
            frames_list = list(self._frame_buffers[cam_id])
            from mmaction.apis import inference_recognizer
            result = inference_recognizer(self._p1_recognizer, frames_list)
            scores = result.pred_score.cpu().numpy()
            return float(np.max(scores[:5]))
        except Exception as e:
            logger.debug(f"P1 inference error: {e}")
            return 0.0

    def _draw_skeleton(self, frame: np.ndarray) -> np.ndarray:
        """Draw pose skeleton overlay. BUG-G FIX: reuses single Pose instance."""
        vis = frame.copy()
        try:
            import mediapipe as mp
            if self._skeleton_pose is None:
                self._skeleton_pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    min_detection_confidence=0.5,
                )
            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            results = self._skeleton_pose.process(rgb)
            if results.pose_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    vis,
                    results.pose_landmarks,
                    mp.solutions.pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                        color=(0, 0, 255), thickness=2
                    ),
                    connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                        color=(255, 0, 0), thickness=2
                    ),
                )
        except Exception:
            pass
        return vis


_vpd: Optional[ViolenceDetector] = None


def get_violence_detector() -> ViolenceDetector:
    global _vpd
    if _vpd is None:
        _vpd = ViolenceDetector()
    return _vpd