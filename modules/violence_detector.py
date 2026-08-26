"""
modules/violence_detector.py — VPD-1.4 Violence Detection Engine.

Three-pathway ensemble with FPSS false-positive suppression, CCTV robustness
improvements, and camera-calibration-aware geometric corrections.

Pathways
--------
P1 : SlowFast action-recognition (optical/temporal features)
P2 : MediaPipe skeletal joint-angle analysis
P3 : MLP violence classifier (trained on RWF-2000)

FPSS (False Positive Suppression System)
-----------------------------------------
FPSS-1 : Minimum persons present
FPSS-2 : Zone whitelist check
FPSS-3 : Temporal debounce
FPSS-4 : Low-motion suppression
FPSS-5 : Consensus vote gate
FPSS-6 : CLIP scene understanding (with image-quality gate)

CCTV Improvements (this module)
---------------------------------
- CCTVPreprocessor wired before ensemble
- CameraCalibrationRegistry for geometric P2 correction
- Dynamic P2/P3 reweighting for high-mount cameras
- CLIP quality gate (blur + blockiness)
- Lighting condition propagated to alerts
- P2 confidence penalty when IR_NIGHT detected
- [P1] Auto-construct SlowFast P1 model from config when p1_model=None
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


from modules.camera_calibration import CameraCalibrationRegistry, CameraProfile
from modules.cctv_preprocessor import CCTVFeedError, CCTVPreprocessor, ProcessedBatch
from modules.lighting_detector import LightingCondition
from modules.evidence_manager import EvidenceManager
from modules.email_notification_service import get_email_service
from modules.database import Database
from modules.incident_manager import IncidentManager

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class VPDResult:
    """Result from a single ViolenceDetector inference pass.

    Attributes:
        violence_detected: True if the ensemble voted for violence.
        confidence: Weighted ensemble score in [0, 1].
        p1_score: P1 pathway raw score.
        p2_score: P2 pathway raw score (post calibration + lighting penalty).
        p3_score: P3 pathway raw score.
        fpss_suppressed: True if FPSS suppressed a tentative positive.
        fpss_reason: Which FPSS gate suppressed (empty if not suppressed).
        lighting_condition: Detected lighting condition.
        camera_id: Camera that produced this result.
        weights_used: Dict of effective pathway weights.
        timestamp: Unix time of inference.
    """

    violence_detected: bool
    confidence: float
    p1_score: float = 0.0
    p2_score: float = 0.0
    p3_score: float = 0.0
    fpss_suppressed: bool = False
    fpss_reason: str = ""
    lighting_condition: LightingCondition = LightingCondition.UNKNOWN
    camera_id: str = "unknown"
    weights_used: dict[str, float] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_alert_payload(self) -> dict[str, Any]:
        """Serialise result to the WebSocket alert payload schema.

        Returns:
            Dict compatible with the existing frontend alert schema,
            extended (not replaced) with CCTV improvement fields.
        """
        return {
            # Core alert fields (existing schema — do not rename)
            "violence_detected": self.violence_detected,
            "confidence": round(self.confidence, 4),
            "camera_id": self.camera_id,
            "timestamp": self.timestamp,
            # Pathway scores
            "p1_score": round(self.p1_score, 4),
            "p2_score": round(self.p2_score, 4),
            "p3_score": round(self.p3_score, 4),
            # FPSS info
            "fpss_suppressed": self.fpss_suppressed,
            "fpss_reason": self.fpss_reason,
            # CCTV improvement extensions
            "lighting_condition": self.lighting_condition.value,
            "weights_used": self.weights_used,
        }


# ---------------------------------------------------------------------------
# Image quality gate (Improvement 4)
# ---------------------------------------------------------------------------


def _compute_laplacian_variance(gray: np.ndarray) -> float:
    """Blur proxy: variance of the Laplacian of a greyscale frame.

    Args:
        gray: (H, W) uint8 greyscale frame.

    Returns:
        Laplacian variance — higher = sharper.
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def _compute_blockiness_score(gray: np.ndarray) -> float:
    """H.264 compression artifact score via DCT coefficient variance on 8×8 blocks.

    A heavily compressed frame has many 8×8 blocks with near-uniform DCT
    coefficients (little AC energy outside DC).  Low blockiness_score = bad.

    Args:
        gray: (H, W) uint8 greyscale frame.

    Returns:
        Mean AC energy per block (higher = less blocky = better quality).
    """
    h, w = gray.shape
    block = 8
    ac_variances: list[float] = []

    for row in range(0, h - block + 1, block):
        for col in range(0, w - block + 1, block):
            tile = gray[row : row + block, col : col + block].astype(np.float32)
            dct_tile = cv2.dct(tile)
            # AC energy: all coefficients except DC (top-left)
            ac = dct_tile.copy()
            ac[0, 0] = 0.0
            ac_variances.append(float(ac.var()))

    if not ac_variances:
        return 0.0

    raw = float(np.mean(ac_variances))
    # Normalise to [0, 1] — empirically 0–1000 covers most CCTV content
    return min(1.0, raw / 1000.0)


def compute_frame_quality_score(frame: np.ndarray) -> float:
    """Combine blur and blockiness into a single quality score in [0, 1].

    Args:
        frame: (H, W, 3) uint8 BGR frame.

    Returns:
        Quality score in [0, 1].  Values < threshold → skip CLIP suppression.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lap_var = _compute_laplacian_variance(gray)
    blockiness = _compute_blockiness_score(gray)

    # Normalise Laplacian variance: 0–500 covers typical CCTV range
    lap_norm = min(1.0, lap_var / 500.0)

    # Weighted combination: blur is the primary signal
    score = 0.7 * lap_norm + 0.3 * blockiness
    return float(score)


# ---------------------------------------------------------------------------
# FPSS Gate
# ---------------------------------------------------------------------------


@dataclass
class FPSSConfig:
    """Configuration for the FPSS false-positive suppression gates.

    Attributes:
        consensus_min: Minimum pathway votes required (FPSS-5).
        clip_nonviolent_threshold: CLIP nonviolent confidence to suppress (FPSS-6).
        clip_quality_threshold: Min quality score to allow CLIP to suppress (FPSS-6).
        temporal_debounce_secs: Seconds between successive alerts (FPSS-3).
        min_persons: Minimum detected persons to alert (FPSS-1).
    """

    consensus_min: int = 2
    clip_nonviolent_threshold: float = 0.65
    clip_quality_threshold: float = 0.4
    temporal_debounce_secs: float = 6.0
    min_persons: int = 1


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
                self._mp_pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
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

    def analyze(self, frame: np.ndarray) -> tuple[int, list[str]]:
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


class FPSSGate:
    """False Positive Suppression System supporting both VPD-1.4 and legacy unit tests."""

    def __init__(self, config: Any) -> None:
        import threading
        self._lock = threading.Lock()
        self._window_votes = {}
        self._last_alert_ts: float = 0.0

        if isinstance(config, dict):
            self._cfg_dict = config
            self._cfg = FPSSConfig(
                consensus_min=config.get("fpss_consensus_min", 2),
                temporal_debounce_secs=config.get("temporal_debounce_secs", 6.0),
            )
        else:
            self._cfg_dict = {}
            self._cfg = config

    def apply(self, *args, **kwargs) -> Any:
        # Check if called via legacy unit tests or live pipeline
        is_legacy = False
        if len(args) > 0 and isinstance(args[0], str):
            is_legacy = True
        elif "cam_id" in kwargs:
            is_legacy = True

        if is_legacy:
            return self._apply_legacy(*args, **kwargs)
        else:
            return self._apply_live(*args, **kwargs)

    def _apply_live(
        self,
        p1_vote: bool,
        p2_vote: bool,
        p3_vote: bool,
        n_persons: int,
        zone_whitelisted: bool,
        representative_frame: np.ndarray | None,
        clip_model: Any | None,
    ) -> tuple[bool, str]:
        # FPSS-1: minimum persons
        if n_persons < self._cfg.min_persons:
            return True, "FPSS-1:insufficient_persons"

        # FPSS-2: zone whitelist
        if zone_whitelisted:
            return True, "FPSS-2:zone_whitelisted"

        # FPSS-3: temporal debounce
        now = time.time()
        if now - self._last_alert_ts < self._cfg.temporal_debounce_secs:
            return True, "FPSS-3:debounce"

        # FPSS-5: consensus
        votes = sum([p1_vote, p2_vote, p3_vote])
        if votes < self._cfg.consensus_min:
            return True, f"FPSS-5:consensus({votes}<{self._cfg.consensus_min})"

        # FPSS-6: CLIP quality gate
        if clip_model is not None and representative_frame is not None:
            quality = compute_frame_quality_score(representative_frame)
            if quality <= self._cfg.clip_quality_threshold:
                logger.warning(
                    "FPSS-6: frame quality %.3f ≤ threshold %.3f — "
                    "skipping CLIP suppression (conservative).",
                    quality,
                    self._cfg.clip_quality_threshold,
                )
            else:
                clip_score = self._run_clip(clip_model, representative_frame)
                if clip_score is not None and clip_score > self._cfg.clip_nonviolent_threshold:
                    return True, f"FPSS-6:clip_nonviolent({clip_score:.3f})"

        self._last_alert_ts = now
        return False, ""

    def _apply_legacy(
        self,
        cam_id: str,
        track_id: int,
        zone_name: str | None,
        p1_score: float,
        p1_available: bool = True,
        p2_count: int = 0,
        p2_available: bool = True,
        p3_score: float = -1.0,
        p3_available: bool = True,
        p1_threshold: float = 0.72,
        p2_min_indicators: int = 3,
        p3_threshold: float = 0.68,
        clip_score: float = 0.0,
        is_authorised: bool = False,
    ) -> tuple[bool, int, list[str]]:
        from collections import deque
        checks = []
        penalty = 0.15 if is_authorised else 0.0
        if is_authorised:
            checks.append("FPSS-4:authorised_penalty")

        p1_adj = max(0.0, p1_score - penalty)
        p3_adj = max(0.0, p3_score - penalty) if p3_score >= 0 else -1.0

        available_votes = []

        if p1_available:
            available_votes.append(1 if p1_adj >= p1_threshold else 0)
        else:
            checks.append("P1:excluded(unavailable)")

        WHITELIST_ZONES = {"gym", "sportscourt", "loadingdock"}
        zone_lower = (zone_name or "").lower().replace(" ", "")
        if p2_available:
            if zone_lower in WHITELIST_ZONES:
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

        if n_available < 2:
            return False, votes, checks + [f"FPSS-1:insufficient_pathways({n_available}/3_available)"]

        consensus_min = self._cfg_dict.get("fpss_consensus_min", 2)
        consensus_min = min(consensus_min, n_available)
        if votes < consensus_min:
            return False, votes, checks + [f"FPSS-1:consensus_fail({votes}/{n_available})"]

        checks.append(f"FPSS-1:consensus_pass({votes}/{n_available})")
        checks.append("FPSS-2:confidence_floor_pass")

        clip_suppress_threshold = self._cfg_dict.get("clip_suppress_threshold", 0.65)
        if clip_score > clip_suppress_threshold:
            return False, votes, checks + [f"FPSS-6:clip_suppress(score={clip_score:.2f})"]
        checks.append(f"FPSS-6:clip_pass(score={clip_score:.2f})")

        key = f"{cam_id}_{track_id}"
        with self._lock:
            if key not in self._window_votes:
                self._window_votes[key] = deque(maxlen=3)
            self._window_votes[key].append(1)
            consecutive = sum(self._window_votes[key])

        if consecutive < 2:
            return False, votes, checks + [f"FPSS-5:temporal_pending({consecutive}/2)"]

        checks.append(f"FPSS-5:temporal_pass({consecutive}/3)")
        return True, votes, checks

    def add_non_violent_window(self, cam_id: str, track_id: int) -> None:
        from collections import deque
        key = f"{cam_id}_{track_id}"
        with self._lock:
            if key not in self._window_votes:
                self._window_votes[key] = deque(maxlen=3)
            self._window_votes[key].append(0)

    @staticmethod
    def _run_clip(clip_model: Any, frame: np.ndarray) -> float | None:
        try:
            return float(clip_model.predict(frame))
        except Exception as exc:
            logger.warning("FPSS-6: CLIP inference failed: %s", exc)
            return None


# ---------------------------------------------------------------------------
# P1 auto-loader
# ---------------------------------------------------------------------------


def _try_build_slowfast_p1(config: dict[str, Any]) -> Any | None:
    """Attempt to construct the SlowFast P1 model from config.

    Reads config['violence_detection']['p1_slowfast'] for the enabled
    flag, config path, checkpoint path, and device. Fails gracefully
    (returns None + logs a warning) if MMAction2 isn't installed, files
    are missing, or the config section is absent/disabled — matching
    this module's existing "None pathway = pathway disabled" convention.

    Args:
        config: Full application config dict.

    Returns:
        A SlowFastModelWrapper instance, or None if unavailable.
    """
    vd_cfg = config.get("violence_detection", {})
    p1_cfg = vd_cfg.get("p1_slowfast", {})

    if not p1_cfg.get("enabled", False):
        logger.info("P1 SlowFast: disabled in config — pathway inactive.")
        return None

    config_path = p1_cfg.get("config")
    checkpoint_path = p1_cfg.get("checkpoint")
    device = p1_cfg.get("device", "cpu")

    if not config_path or not checkpoint_path:
        logger.warning(
            "P1 SlowFast: enabled but 'config'/'checkpoint' paths missing "
            "in config.yaml — pathway inactive."
        )
        return None

    try:
        # Lazy import: avoids a hard dependency on mmaction2 for
        # environments/tests that don't need the P1 pathway.
        from modules.slowfast_model import SlowFastModelWrapper

        model = SlowFastModelWrapper(config_path, checkpoint_path, device=device)
        logger.info("P1 SlowFast: loaded successfully from config (device=%s).", device)
        return model
    except Exception as exc:
        logger.warning(
            "P1 SlowFast: failed to auto-load from config — pathway inactive. Reason: %s",
            exc,
        )
        return None


# ---------------------------------------------------------------------------
# Main ViolenceDetector
# ---------------------------------------------------------------------------


class ViolenceDetector:
    """VPD-1.4 ensemble violence detector with CCTV robustness improvements.

    Wires CCTVPreprocessor → P1 + P2 + P3 → FPSSGate → VPDResult.

    Args:
        config: Full application config dict.
        p1_model: SlowFast model object. If None, the constructor will
            attempt to auto-build one from
            config['violence_detection']['p1_slowfast'] (see
            _try_build_slowfast_p1). Pass an explicit object to override.
        p2_model: MediaPipe pose model object (or None for stub/testing).
        p3_model: MLP classifier object (or None for stub/testing).
        clip_model: CLIP model object for FPSS-6 (or None to disable).
    """

    # Config keys and defaults
    _CFG_P1_WEIGHT: float = 0.50
    _CFG_P2_WEIGHT: float = 0.30
    _CFG_P3_WEIGHT: float = 0.20
    _CFG_P1_THRESHOLD: float = 0.72
    _CFG_P3_THRESHOLD: float = 0.68
    _CFG_P2_MIN_INDICATORS: int = 3

    # High-mount reweighting (Improvement 3)
    _HIGH_MOUNT_THRESHOLD_M: float = 4.0
    _HIGH_MOUNT_P1_WEIGHT: float = 0.50
    _HIGH_MOUNT_P2_WEIGHT: float = 0.15
    _HIGH_MOUNT_P3_WEIGHT: float = 0.35

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        p1_model: Any | None = None,
        p2_model: Any | None = None,
        p3_model: Any | None = None,
        clip_model: Any | None = None,
    ) -> None:
        self._config = config or {}
        vd_cfg = self._config.get("violence_detection", {})

        # Base weights and thresholds from config
        self._p1_weight = float(vd_cfg.get("p1_weight", self._CFG_P1_WEIGHT))
        self._p2_weight = float(vd_cfg.get("p2_weight", self._CFG_P2_WEIGHT))
        self._p3_weight = float(vd_cfg.get("p3_weight", self._CFG_P3_WEIGHT))
        self._p1_threshold = float(vd_cfg.get("p1_slowfast_threshold", self._CFG_P1_THRESHOLD))
        self._p3_threshold = float(vd_cfg.get("p3_mlp_threshold", self._CFG_P3_THRESHOLD))
        self._p2_min_indicators = int(vd_cfg.get("p2_mediapipe_min_indicators", self._CFG_P2_MIN_INDICATORS))

        # High-mount reweighting thresholds from config
        reweight_cfg = self._config.get("cctv_reweighting", {})
        self._high_mount_threshold = float(
            reweight_cfg.get("mount_height_threshold_m", self._HIGH_MOUNT_THRESHOLD_M)
        )
        self._high_mount_p1 = float(reweight_cfg.get("p1_weight", self._HIGH_MOUNT_P1_WEIGHT))
        self._high_mount_p2 = float(reweight_cfg.get("p2_weight", self._HIGH_MOUNT_P2_WEIGHT))
        self._high_mount_p3 = float(reweight_cfg.get("p3_weight", self._HIGH_MOUNT_P3_WEIGHT))

        # Sub-systems
        self._preprocessor = CCTVPreprocessor(self._config)
        self._cal_registry = CameraCalibrationRegistry(self._config)

        events_dir = vd_cfg.get("events_dir", "events")
        self._evidence_mgr = EvidenceManager(base_dir=events_dir)
        self._db = Database(db_path=vd_cfg.get("db_path", "smartwatch.db"))
        self._incident_mgr = IncidentManager(self._db)

        fpss_cfg = FPSSConfig(
            consensus_min=int(vd_cfg.get("fpss_consensus_min", 2)),
            clip_nonviolent_threshold=float(vd_cfg.get("clip_scene_nonviolent_threshold", 0.65)),
            clip_quality_threshold=float(
                self._config.get("cctv_preprocessor", {}).get("clip_quality_threshold", 0.4)
            ),
            temporal_debounce_secs=float(vd_cfg.get("temporal_debounce_secs", 6.0)),
        )
        self._fpss = FPSSGate(fpss_cfg)

        # Auto-build P1 from config if not explicitly supplied.
        if p1_model is None:
            p1_model = _try_build_slowfast_p1(self._config)

        self._p1 = p1_model
        self._p2 = p2_model
        self._p3 = p3_model
        self._clip = clip_model

        logger.info(
            "ViolenceDetector (VPD-1.4) initialised. P1=%s P2=%s P3=%s CLIP=%s",
            "loaded" if self._p1 is not None else "disabled",
            "loaded" if self._p2 is not None else "disabled",
            "loaded" if self._p3 is not None else "disabled",
            "loaded" if self._clip is not None else "disabled",
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_clip(
        self,
        frames: np.ndarray,
        source_fps: float,
        camera_id: str = "unknown",
        n_persons: int = 1,
        zone_whitelisted: bool = False,
    ) -> VPDResult:
        """Analyse a batch of frames for violence.

        Args:
            frames: (N, H, W, 3) uint8 BGR clip.
            source_fps: Source FPS of the clip.
            camera_id: Camera identifier.
            n_persons: Number of persons currently tracked.
            zone_whitelisted: True if scene is in a whitelisted zone.

        Returns:
            VPDResult with full diagnostic information.
        """
        # Pre-process
        try:
            batch: ProcessedBatch = self._preprocessor.process(
                frames, source_fps, camera_id=camera_id
            )
        except CCTVFeedError as exc:
            logger.warning("CCTVFeedError during pre-processing: %s", exc)
            batch = ProcessedBatch(
                frames=frames,
                effective_fps=source_fps,
                health_flags=exc.metadata,  # type: ignore[arg-type]
                lighting_condition=LightingCondition.UNKNOWN,
            )

        # Camera profile for geometric correction
        profile = self._cal_registry.get_profile(camera_id)

        # Effective weights (may be reweighted for high-mount cameras)
        w1, w2, w3 = self._effective_weights(profile, camera_id)

        # Pathway scores
        p1_score = self._run_p1(batch.frames)
        p2_score = self._run_p2(batch.frames, profile, batch.lighting_condition)
        p3_score = self._run_p3(batch.frames)

        # Votes
        corrected_min = profile.corrected_p2_min_indicators(self._p2_min_indicators)
        p1_vote = p1_score >= self._p1_threshold
        p2_vote = p2_score >= corrected_min / 7.0   # normalise to [0,1] range
        p3_vote = p3_score >= self._p3_threshold

        # Weighted ensemble score
        ensemble = w1 * p1_score + w2 * p2_score + w3 * p3_score

        # Representative frame for CLIP
        rep_frame = batch.frames[len(batch.frames) // 2] if len(batch.frames) > 0 else None

        # FPSS
        suppressed, reason = self._fpss.apply(
            p1_vote=p1_vote,
            p2_vote=p2_vote,
            p3_vote=p3_vote,
            n_persons=n_persons,
            zone_whitelisted=zone_whitelisted,
            representative_frame=rep_frame,
            clip_model=self._clip,
        )

        violence = not suppressed and ensemble > 0.5

        # Feed every frame into the evidence buffer, regardless of prediction —
        # this is what lets us reconstruct "10s before" once an alert fires.
        for f in batch.frames:
            self._evidence_mgr.register_frame(camera_id, f)

        if violence:
            incident_id = self._evidence_mgr.trigger(
                camera_id=camera_id,
                confidence=ensemble,
                prediction="Violence",
                extra_metadata={"p1_score": p1_score, "p2_score": p2_score, "p3_score": p3_score},
            )
            self._incident_mgr.create_incident(
                incident_id=incident_id,
                camera_id=camera_id,
                prediction="Violence",
                confidence=ensemble,
            )
            logger.info("[%s] Incident created for camera=%s confidence=%.3f", incident_id, camera_id, ensemble)

        # Any captures whose 10s-after window has completed get their
        # video clip finalized now (metadata.json + violence_clip.mp4 written).
        finalized_ids = self._evidence_mgr.finalize_ready_captures()

        # Email alert — fires only once evidence (screenshot + video clip) is
        # fully saved, not when the incident is first created above, since
        # the video clip needs the 10s-after window to finish first.
        if finalized_ids:
            email_service = get_email_service()
            for finalized_id in finalized_ids:
                incident = self._incident_mgr.get_incident(finalized_id)
                if incident:
                    email_service.send_violence_alert(incident)

        return VPDResult(
            violence_detected=violence,
            confidence=round(ensemble, 4),
            p1_score=round(p1_score, 4),
            p2_score=round(p2_score, 4),
            p3_score=round(p3_score, 4),
            fpss_suppressed=suppressed,
            fpss_reason=reason,
            lighting_condition=batch.lighting_condition,
            camera_id=camera_id,
            weights_used={"p1": w1, "p2": w2, "p3": w3},
        )

    def analyze_frame(
        self,
        frame: np.ndarray,
        camera_id: str = "unknown",
        n_persons: int = 1,
        zone_whitelisted: bool = False,
    ) -> VPDResult:
        """Analyse a single live frame (wraps analyze_clip).

        Args:
            frame: (H, W, 3) uint8 BGR frame.
            camera_id: Camera identifier.
            n_persons: Number of persons currently tracked.
            zone_whitelisted: True if scene is whitelisted.

        Returns:
            VPDResult.
        """
        frame = self._preprocessor.process_frame(frame)
        return self.analyze_clip(
            frames=frame[np.newaxis],   # (1, H, W, 3)
            source_fps=self._preprocessor.target_fps,
            camera_id=camera_id,
            n_persons=n_persons,
            zone_whitelisted=zone_whitelisted,
        )

    # ------------------------------------------------------------------
    # Pathway stubs / runners
    # ------------------------------------------------------------------

    def _run_p1(self, frames: np.ndarray) -> float:
        """Run P1 SlowFast pathway.

        Args:
            frames: (N, H, W, 3) uint8 BGR frames.

        Returns:
            Violence probability in [0, 1].
        """
        if self._p1 is None:
            return 0.0
        try:
            return float(self._p1.predict(frames))
        except Exception as exc:
            logger.warning("P1 inference failed: %s", exc)
            return 0.0

    def _run_p2(
        self,
        frames: np.ndarray,
        profile: CameraProfile,
        lighting: LightingCondition,
    ) -> float:
        """Run P2 MediaPipe skeletal joint-angle pathway.

        Applies:
        - Geometric correction via profile.corrected_p2_min_indicators()
        - −0.05 confidence penalty when IR_NIGHT lighting detected

        Args:
            frames: (N, H, W, 3) uint8 BGR frames.
            profile: CameraProfile for geometric correction.
            lighting: Detected lighting condition.

        Returns:
            Normalised P2 score in [0, 1].
        """
        if self._p2 is None:
            return 0.0
        try:
            raw_score = float(self._p2.predict(frames))
        except Exception as exc:
            logger.warning("P2 inference failed: %s", exc)
            return 0.0

        # IR penalty: MediaPipe performs worse on near-IR frames
        if lighting == LightingCondition.IR_NIGHT:
            raw_score = max(0.0, raw_score - 0.05)
            logger.debug("P2 IR_NIGHT penalty applied: new_score=%.4f", raw_score)

        return raw_score

    def _run_p3(self, frames: np.ndarray) -> float:
        """Run P3 MLP classifier pathway.

        Args:
            frames: (N, H, W, 3) uint8 BGR frames.

        Returns:
            Violence probability in [0, 1].
        """
        if self._p3 is None:
            return 0.0
        try:
            return float(self._p3.predict(frames))
        except Exception as exc:
            logger.warning("P3 inference failed: %s", exc)
            return 0.0

    # ------------------------------------------------------------------
    # Dynamic reweighting (Improvement 3)
    # ------------------------------------------------------------------

    def _effective_weights(
        self, profile: CameraProfile, camera_id: str
    ) -> tuple[float, float, float]:
        """Return (w1, w2, w3) possibly reweighted for high-mount cameras.

        When mount_height_m > threshold, P2 is down-weighted (skeletal joint
        angles are too compressed to be reliable) and P3 is boosted.

        Args:
            profile: CameraProfile for the current camera.
            camera_id: Camera ID for debug logging.

        Returns:
            Tuple (p1_weight, p2_weight, p3_weight) summing to 1.0.
        """
        if profile.mount_height_m > self._high_mount_threshold:
            w1, w2, w3 = self._high_mount_p1, self._high_mount_p2, self._high_mount_p3
            logger.debug(
                "VPD reweighting fired: camera=%s height=%.1fm > %.1fm → "
                "P1=%.2f P2=%.2f P3=%.2f",
                camera_id,
                profile.mount_height_m,
                self._high_mount_threshold,
                w1, w2, w3,
            )
        else:
            w1, w2, w3 = self._p1_weight, self._p2_weight, self._p3_weight

        return w1, w2, w3