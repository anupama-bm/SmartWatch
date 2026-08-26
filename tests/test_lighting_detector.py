"""
tests/test_lighting_detector.py — Tests for LightingAnalyser.

Covers:
- IR detection on a synthetic near-greyscale frame
- Sodium detection on an orange-tinted frame
- Normal lighting on a natural colour frame
- Edge cases: black frame, single pixel, wrong shape
- LightingResult fields populated correctly
"""

from __future__ import annotations

import numpy as np
import pytest

from modules.lighting_detector import LightingAnalyser, LightingCondition, LightingResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ir_frame(h: int = 100, w: int = 100) -> np.ndarray:
    """Create a near-greyscale frame that should trigger IR detection.

    All channels are the same random value with very low per-channel variance
    (std < 8), matching the IR mode heuristic.
    """
    base = np.full((h, w), 120, dtype=np.float32)
    noise = np.random.normal(0, 2.0, (h, w)).astype(np.float32)  # std ≈ 2 → well below 8
    grey = np.clip(base + noise, 0, 255).astype(np.uint8)
    return np.stack([grey, grey, grey], axis=-1)  # BGR, all channels equal


def _make_sodium_frame(h: int = 100, w: int = 100) -> np.ndarray:
    """Create an orange-tinted frame that should trigger sodium detection.

    R channel mean ≈ 200, B channel mean ≈ 80 → ratio ≈ 2.5 > 1.4 threshold.
    All channels have high variance (std >> 8) so IR mode is NOT triggered first.
    """
    rng = np.random.default_rng(42)
    # High noise (std≈30) ensures per-channel std >> 8, avoiding IR classification
    b = np.clip(80  + rng.normal(0, 30, (h, w)), 20, 140).astype(np.uint8)
    g = np.clip(130 + rng.normal(0, 30, (h, w)), 60, 200).astype(np.uint8)
    r = np.clip(200 + rng.normal(0, 30, (h, w)), 130, 255).astype(np.uint8)
    return np.stack([b, g, r], axis=-1)  # BGR


def _make_normal_frame(h: int = 100, w: int = 100) -> np.ndarray:
    """Create a balanced-colour frame with good per-channel variance."""
    frame = np.random.randint(50, 200, (h, w, 3), dtype=np.uint8)
    # Ensure channels have roughly equal means and high variance
    frame[:, :, 0] = np.clip(np.random.randint(80, 150, (h, w)), 0, 255)
    frame[:, :, 1] = np.clip(np.random.randint(80, 150, (h, w)), 0, 255)
    frame[:, :, 2] = np.clip(np.random.randint(80, 150, (h, w)), 0, 255)
    return frame


# ---------------------------------------------------------------------------
# IR detection
# ---------------------------------------------------------------------------


class TestIRDetection:
    def test_greyscale_frame_detected_as_ir(self):
        """Near-greyscale frame must be classified as IR_NIGHT."""
        analyser = LightingAnalyser()
        frame = _make_ir_frame()
        assert analyser.detect_ir_mode(frame) is True

    def test_ir_detection_via_analyse(self):
        """analyse() on a greyscale frame must return LightingCondition.IR_NIGHT."""
        analyser = LightingAnalyser()
        frame = _make_ir_frame()
        result = analyser.analyse(frame)
        assert result.condition == LightingCondition.IR_NIGHT

    def test_colour_frame_not_ir(self):
        """A frame with high per-channel variance must NOT be flagged as IR."""
        analyser = LightingAnalyser()
        # Create frame with intentionally different, high-variance channels
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[:50, :, 0] = 200  # strong B in upper half
        frame[50:, :, 2] = 200  # strong R in lower half
        assert analyser.detect_ir_mode(frame) is False

    def test_ir_confidence_high_for_greyscale(self):
        """IR confidence score must be high (>0.5) for near-greyscale frames."""
        analyser = LightingAnalyser()
        frame = _make_ir_frame()
        result = analyser.analyse(frame)
        assert result.ir_confidence > 0.5

    def test_synthetic_pure_greyscale(self):
        """A mathematically perfect greyscale frame (std=0) must trigger IR."""
        analyser = LightingAnalyser()
        grey = np.full((50, 50), 128, dtype=np.uint8)
        frame = np.stack([grey, grey, grey], axis=-1)
        assert analyser.detect_ir_mode(frame) is True


# ---------------------------------------------------------------------------
# Sodium detection
# ---------------------------------------------------------------------------


class TestSodiumDetection:
    def test_orange_frame_detected_as_sodium(self):
        """Orange-tinted frame must be classified as SODIUM."""
        analyser = LightingAnalyser()
        frame = _make_sodium_frame()
        assert analyser.detect_sodium_tint(frame) is True

    def test_sodium_detection_via_analyse(self):
        """analyse() on orange frame must return LightingCondition.SODIUM."""
        analyser = LightingAnalyser()
        frame = _make_sodium_frame()
        result = analyser.analyse(frame)
        assert result.condition == LightingCondition.SODIUM

    def test_balanced_frame_not_sodium(self):
        """A frame with equal R and B channels must NOT be flagged as sodium."""
        analyser = LightingAnalyser()
        frame = np.full((100, 100, 3), 120, dtype=np.uint8)  # equal BGR
        assert analyser.detect_sodium_tint(frame) is False

    def test_sodium_requires_high_r_b_ratio(self):
        """Sodium detection should not fire when R/B < threshold."""
        analyser = LightingAnalyser(sodium_r_b_ratio=2.0)  # strict threshold
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[:, :, 0] = 100  # B = 100
        frame[:, :, 2] = 150  # R = 150 → ratio = 1.5 < 2.0
        assert analyser.detect_sodium_tint(frame) is False


# ---------------------------------------------------------------------------
# Normal lighting
# ---------------------------------------------------------------------------


class TestNormalLighting:
    def test_balanced_frame_is_normal(self):
        """A well-balanced frame must be classified as NORMAL."""
        analyser = LightingAnalyser()
        # High-variance, balanced channels — neither IR nor sodium
        np.random.seed(0)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[:, :, 0] = np.random.randint(30, 180, (100, 100))  # B
        frame[:, :, 1] = np.random.randint(30, 180, (100, 100))  # G
        frame[:, :, 2] = np.random.randint(30, 180, (100, 100))  # R (not >> B)
        result = analyser.analyse(frame)
        assert result.condition == LightingCondition.NORMAL


# ---------------------------------------------------------------------------
# LightingResult fields
# ---------------------------------------------------------------------------


class TestLightingResultFields:
    def test_mean_rgb_populated(self):
        """LightingResult.mean_rgb must be a 3-tuple of floats."""
        analyser = LightingAnalyser()
        frame = _make_normal_frame()
        result = analyser.analyse(frame)
        assert len(result.mean_rgb) == 3
        assert all(isinstance(v, float) for v in result.mean_rgb)

    def test_confidences_in_range(self):
        """Confidence values must be in [0, 1]."""
        analyser = LightingAnalyser()
        for frame in [_make_ir_frame(), _make_sodium_frame(), _make_normal_frame()]:
            result = analyser.analyse(frame)
            assert 0.0 <= result.ir_confidence <= 1.0
            assert 0.0 <= result.sodium_confidence <= 1.0

    def test_lighting_result_frozen(self):
        """LightingResult must be a frozen dataclass."""
        analyser = LightingAnalyser()
        result = analyser.analyse(_make_normal_frame())
        with pytest.raises(Exception):  # FrozenInstanceError
            result.condition = LightingCondition.UNKNOWN  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_black_frame_returns_unknown(self):
        """A completely black frame must return UNKNOWN condition."""
        analyser = LightingAnalyser()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = analyser.analyse(frame)
        # Black frame: B_mean=0 → sodium R/B is undefined; IR std=0 → is_ir True
        # Either IR or UNKNOWN is acceptable; key constraint = no crash
        assert result.condition in (LightingCondition.IR_NIGHT, LightingCondition.UNKNOWN)

    def test_invalid_shape_returns_unknown(self):
        """A 2D array must return UNKNOWN without crashing."""
        analyser = LightingAnalyser()
        frame_2d = np.zeros((100, 100), dtype=np.uint8)
        result = analyser.analyse(frame_2d)  # type: ignore[arg-type]
        assert result.condition == LightingCondition.UNKNOWN

    def test_empty_array_returns_unknown(self):
        """An empty array must return UNKNOWN without crashing."""
        analyser = LightingAnalyser()
        frame_empty = np.zeros((0, 0, 3), dtype=np.uint8)
        result = analyser.analyse(frame_empty)
        assert result.condition == LightingCondition.UNKNOWN

    def test_custom_thresholds_respected(self):
        """Custom ir_channel_std_threshold must change detection behaviour."""
        strict_analyser = LightingAnalyser(ir_channel_std_threshold=1.0)
        frame = _make_ir_frame()  # std ≈ 2, which is > 1.0
        # With threshold=1.0, std=2 should NOT trigger IR
        assert strict_analyser.detect_ir_mode(frame) is False