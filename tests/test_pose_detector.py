"""
Tests for PoseViolenceDetector feature scorers using synthetic keypoints.
No YOLO model required — tests inject keypoints directly.
"""
import sys
sys.path.insert(0, ".")

import numpy as np
import pytest
from pose_violence_detector import PoseViolenceDetector, CONF_THRESHOLD

# Build detector without loading model (model_path will fail gracefully)
import unittest.mock as mock

@pytest.fixture
def det():
    with mock.patch("pose_violence_detector.PoseViolenceDetector._load_model", return_value=None):
        d = PoseViolenceDetector.__new__(PoseViolenceDetector)
        d.threshold = 0.45
        d.temporal_window = 8
        d._model = None
        d._prev_keypoints = None
        from collections import deque
        d._score_buffer = deque(maxlen=8)
        return d


def _make_kps(overrides: dict[int, list] | None = None) -> np.ndarray:
    """Make a 17-keypoint array. All points at (100,100) with conf=0.9."""
    kps = np.array([[100.0, 100.0, 0.9]] * 17, dtype=np.float32)
    if overrides:
        for idx, vals in overrides.items():
            kps[idx] = vals
    return kps


# ---------------------------------------------------------------------------
# Arm extension
# ---------------------------------------------------------------------------

class TestArmExtension:
    def test_fully_extended_arm_scores_high(self, det):
        """Fully straight arm (punch) must score > 0.8."""
        kps = _make_kps({
            5:  [100, 200, 0.9],   # L_SHOULDER
            7:  [150, 200, 0.9],   # L_ELBOW
            9:  [200, 200, 0.9],   # L_WRIST  — perfectly straight
            11: [100, 300, 0.9],   # L_HIP (below wrist → wrist above hip)
            12: [120, 300, 0.9],   # R_HIP
        })
        score = det._score_arm_extension([kps])
        assert score > 0.8, f"Expected >0.8 for fully extended arm, got {score}"

    def test_bent_arm_scores_low(self, det):
        """Bent arm (ratio < 0.82 threshold) must score 0."""
        # Elbow sharply out to side: straight-line dist << upper+lower arm
        kps = _make_kps({
            5:  [100, 100, 0.9],  # L_SHOULDER
            7:  [160, 130, 0.9],  # L_ELBOW — wide out
            9:  [100, 150, 0.9],  # L_WRIST — back in: clearly bent
            11: [100, 300, 0.9],  # L_HIP (below wrist so wrist-above-hip gate passes)
            12: [120, 300, 0.9],
        })
        score = det._score_arm_extension([kps])
        assert score == 0.0, f"Expected 0.0 for sub-threshold bent arm, got {score}"

    def test_low_confidence_keypoints_ignored(self, det):
        """Keypoints below confidence threshold must be skipped."""
        kps = _make_kps({
            5: [100, 200, 0.1],   # low conf shoulder
            7: [150, 200, 0.9],
            9: [200, 200, 0.9],
        })
        score = det._score_arm_extension([kps])
        assert score == 0.0


# ---------------------------------------------------------------------------
# Wrist velocity
# ---------------------------------------------------------------------------

class TestWristVelocity:
    def test_fast_wrist_scores_high(self, det):
        """Large wrist displacement between frames must score high."""
        prev = _make_kps({
            9:  [100, 200, 0.9],   # L_WRIST prev position
            5:  [100, 100, 0.9],   # L_SHOULDER (for height estimate)
            12: [100, 300, 0.9],   # R_HIP
        })
        curr = _make_kps({
            9:  [200, 100, 0.9],   # L_WRIST — big fast movement
            5:  [100, 100, 0.9],
            12: [100, 300, 0.9],
        })
        det._prev_keypoints = [prev]
        score = det._score_wrist_velocity([curr])
        assert score > 0.5, f"Expected >0.5 for fast wrist, got {score}"

    def test_no_previous_frame_returns_zero(self, det):
        """Without a previous frame there is no velocity to compute."""
        det._prev_keypoints = None
        kps = _make_kps()
        assert det._score_wrist_velocity([kps]) == 0.0

    def test_stationary_wrist_scores_zero(self, det):
        """Wrist that hasn't moved must score 0."""
        kps = _make_kps({9: [100, 200, 0.9], 5: [100, 100, 0.9], 12: [100, 300, 0.9]})
        det._prev_keypoints = [kps.copy()]
        score = det._score_wrist_velocity([kps])
        assert score < 0.05


# ---------------------------------------------------------------------------
# Proximity
# ---------------------------------------------------------------------------

class TestProximity:
    def test_single_person_returns_baseline(self, det):
        """Single person must return the 0.4 baseline (not 0)."""
        kps = _make_kps()
        score = det._score_proximity([kps])
        assert score == pytest.approx(0.4, abs=0.01)

    def test_overlapping_persons_score_high(self, det):
        """Two people at the same position must score near 1.0."""
        kps_a = _make_kps({
            5: [200, 100, 0.9], 6: [220, 100, 0.9],
            11: [200, 200, 0.9], 12: [220, 200, 0.9],
        })
        kps_b = _make_kps({
            5: [205, 100, 0.9], 6: [225, 100, 0.9],
            11: [205, 200, 0.9], 12: [225, 200, 0.9],
        })
        score = det._score_proximity([kps_a, kps_b])
        assert score > 0.8

    def test_far_apart_persons_score_low(self, det):
        """Two people far apart must score near 0."""
        kps_a = _make_kps({
            5: [50,  100, 0.9], 6: [70,  100, 0.9],
            11: [50, 200, 0.9], 12: [70, 200, 0.9],
        })
        kps_b = _make_kps({
            5: [900, 100, 0.9], 6: [920, 100, 0.9],
            11: [900, 200, 0.9], 12: [920, 200, 0.9],
        })
        score = det._score_proximity([kps_a, kps_b])
        assert score < 0.3


# ---------------------------------------------------------------------------
# Elbow raise
# ---------------------------------------------------------------------------

class TestElbowRaise:
    def test_elbow_above_shoulder_scores_high(self, det):
        """Elbow above shoulder (guard/hook) must score > 0."""
        kps = _make_kps({
            5: [100, 200, 0.9],   # L_SHOULDER  (y=200)
            7: [100, 150, 0.9],   # L_ELBOW     (y=150 < 200 = above shoulder)
            11: [100, 350, 0.9],  # L_HIP (for height)
            0:  [100,  50, 0.9],  # Nose (for height)
        })
        score = det._score_elbow_raise([kps])
        assert score > 0.0

    def test_elbow_below_shoulder_scores_zero(self, det):
        """Elbow hanging below shoulder must score 0."""
        kps = _make_kps({
            5: [100, 200, 0.9],   # L_SHOULDER (y=200)
            7: [100, 280, 0.9],   # L_ELBOW    (y=280 > 200 = below shoulder)
        })
        score = det._score_elbow_raise([kps])
        assert score == 0.0


# ---------------------------------------------------------------------------
# ViolenceResult payload
# ---------------------------------------------------------------------------

class TestResultPayload:
    def test_payload_has_required_fields(self):
        from pose_violence_detector import ViolenceResult
        r = ViolenceResult(violence_detected=True, confidence=0.75,
                           n_persons=2, arm_extension=0.9)
        p = r.to_alert_payload()
        for key in ["violence_detected", "confidence", "n_persons",
                    "arm_extension_score", "wrist_velocity_score",
                    "proximity_score", "torso_lean_score", "elbow_raise_score"]:
            assert key in p, f"Missing key: {key}"

    def test_confidence_rounded(self):
        from pose_violence_detector import ViolenceResult
        r = ViolenceResult(violence_detected=False, confidence=0.123456789)
        assert r.to_alert_payload()["confidence"] == 0.1235

    def test_arm_extension_ratio_geometry(self):
        """Verify the geometry helper directly."""
        sh = np.array([0.0, 0.0, 1.0])
        el = np.array([1.0, 0.0, 1.0])
        wr = np.array([2.0, 0.0, 1.0])   # straight
        ratio = PoseViolenceDetector._arm_extension_ratio(sh, el, wr)
        assert ratio == pytest.approx(1.0, abs=1e-4)

        wr_bent = np.array([0.5, 1.0, 1.0])   # bent
        ratio_bent = PoseViolenceDetector._arm_extension_ratio(sh, el, wr_bent)
        assert ratio_bent < 0.95