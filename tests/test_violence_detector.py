"""
tests/test_violence_detector.py — Tests for ViolenceDetector (VPD-1.4 ensemble).

Covers:
- P3 weight = 0.35 when mount_height_m > 4.0 (Improvement 3)
- P2 weight = 0.15 when mount_height_m > 4.0 (Improvement 3)
- Normal weights at mount_height_m <= 4.0
- CLIP suppression skipped when quality score is low (Improvement 4)
- CLIP suppression fires when quality is sufficient
- P2 IR penalty applied
- Alert payload contains lighting_condition
- analyze_frame returns VPDResult
- VPDResult.to_alert_payload() schema correct
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from modules.camera_calibration import CameraCalibrationRegistry, CameraProfile
from modules.cctv_preprocessor import CCTVPreprocessor
from modules.lighting_detector import LightingCondition
from modules.violence_detector import (
    FPSSConfig,
    FPSSGate,
    ViolenceDetector,
    VPDResult,
    compute_frame_quality_score,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_frames(n: int = 8, h: int = 120, w: int = 160) -> np.ndarray:
    return (np.random.rand(n, h, w, 3) * 255).astype(np.uint8)


def _make_blurry_frame(h: int = 120, w: int = 160) -> np.ndarray:
    """Return a frame with very low Laplacian variance (blurry)."""
    return np.full((h, w, 3), 128, dtype=np.uint8)


def _make_sharp_frame(h: int = 120, w: int = 160) -> np.ndarray:
    """Return a frame with high Laplacian variance (sharp / detailed)."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    # Checkerboard pattern → maximum high-frequency content
    for i in range(h):
        for j in range(w):
            val = 255 if (i + j) % 2 == 0 else 0
            frame[i, j] = [val, val, val]
    return frame


def _build_detector(
    mount_height_m: float = 3.0,
    p1_ret: float = 0.0,
    p2_ret: float = 0.0,
    p3_ret: float = 0.0,
    clip_ret: float | None = None,
) -> ViolenceDetector:
    """Build a ViolenceDetector with stub models and a given camera height."""
    config = {
        "violence_detection": {
            "p1_weight": 0.50,
            "p2_weight": 0.30,
            "p3_weight": 0.20,
            "p1_slowfast_threshold": 0.72,
            "p3_mlp_threshold": 0.68,
            "p2_mediapipe_min_indicators": 3,
            "fpss_consensus_min": 2,
            "temporal_debounce_secs": 0.0,  # disable debounce in tests
            "clip_scene_nonviolent_threshold": 0.65,
        },
        "cctv_reweighting": {
            "mount_height_threshold_m": 4.0,
            "p1_weight": 0.50,
            "p2_weight": 0.15,
            "p3_weight": 0.35,
        },
        "cctv_preprocessor": {
            "target_fps": 25.0,
            "min_height_px": 120,
            "denoise_h": 3,
            "frozen_mse_threshold": 50.0,
            "drop_gap_secs": 3.0,
            "raise_on_feed_error": False,
            "clip_quality_threshold": 0.4,
        },
        "camera_calibration": [
            {
                "camera_id": "cam_high",
                "mount_height_m": mount_height_m,
                "fov_degrees": 90.0,
                "ir_mode": False,
                "location_zone": "test",
            }
        ],
    }

    p1 = MagicMock()
    p1.predict.return_value = p1_ret
    p2 = MagicMock()
    p2.predict.return_value = p2_ret
    p3 = MagicMock()
    p3.predict.return_value = p3_ret

    clip = None
    if clip_ret is not None:
        clip = MagicMock()
        clip.predict.return_value = clip_ret

    return ViolenceDetector(config, p1_model=p1, p2_model=p2, p3_model=p3, clip_model=clip)


# ---------------------------------------------------------------------------
# Dynamic reweighting (Improvement 3)
# ---------------------------------------------------------------------------


class TestDynamicReweighting:
    def test_p3_weight_035_when_height_above_4m(self):
        """P3 weight must be 0.35 when camera mount > 4.0m."""
        det = _build_detector(mount_height_m=6.0)
        frames = _make_frames()
        result = det.analyze_clip(frames, source_fps=25.0, camera_id="cam_high")
        assert result.weights_used["p3"] == pytest.approx(0.35, abs=1e-6)

    def test_p2_weight_015_when_height_above_4m(self):
        """P2 weight must be 0.15 when camera mount > 4.0m."""
        det = _build_detector(mount_height_m=6.0)
        frames = _make_frames()
        result = det.analyze_clip(frames, source_fps=25.0, camera_id="cam_high")
        assert result.weights_used["p2"] == pytest.approx(0.15, abs=1e-6)

    def test_p1_weight_050_when_height_above_4m(self):
        """P1 weight must remain 0.50 when reweighting fires."""
        det = _build_detector(mount_height_m=6.0)
        frames = _make_frames()
        result = det.analyze_clip(frames, source_fps=25.0, camera_id="cam_high")
        assert result.weights_used["p1"] == pytest.approx(0.50, abs=1e-6)

    def test_normal_weights_below_threshold(self):
        """Base weights must be used when mount_height_m <= 4.0m."""
        det = _build_detector(mount_height_m=3.0)
        frames = _make_frames()
        result = det.analyze_clip(frames, source_fps=25.0, camera_id="cam_high")
        assert result.weights_used["p1"] == pytest.approx(0.50, abs=1e-6)
        assert result.weights_used["p2"] == pytest.approx(0.30, abs=1e-6)
        assert result.weights_used["p3"] == pytest.approx(0.20, abs=1e-6)

    def test_reweighting_exactly_at_threshold_not_triggered(self):
        """At exactly 4.0m (not above) reweighting must NOT fire."""
        det = _build_detector(mount_height_m=4.0)
        frames = _make_frames()
        result = det.analyze_clip(frames, source_fps=25.0, camera_id="cam_high")
        assert result.weights_used["p2"] == pytest.approx(0.30, abs=1e-6)

    def test_weights_sum_to_one(self):
        """Weights must always sum to 1.0 regardless of reweighting."""
        for height in [2.0, 3.0, 4.0, 5.0, 8.0]:
            det = _build_detector(mount_height_m=height)
            frames = _make_frames()
            result = det.analyze_clip(frames, source_fps=25.0, camera_id="cam_high")
            total = sum(result.weights_used.values())
            assert total == pytest.approx(1.0, abs=1e-6), f"Weights don't sum to 1.0 at {height}m"


# ---------------------------------------------------------------------------
# CLIP image quality gate (Improvement 4)
# ---------------------------------------------------------------------------


class TestCLIPQualityGate:
    def test_blurry_frame_has_low_quality_score(self):
        """A uniform (blurry) frame must have quality score < 0.4."""
        frame = _make_blurry_frame()
        score = compute_frame_quality_score(frame)
        assert score < 0.4, f"Expected quality < 0.4 for blurry frame, got {score}"

    def test_sharp_frame_has_high_quality_score(self):
        """A checkerboard (sharp) frame must have quality score > 0.4."""
        frame = _make_sharp_frame()
        score = compute_frame_quality_score(frame)
        assert score > 0.4, f"Expected quality > 0.4 for sharp frame, got {score}"

    def test_clip_suppression_skipped_on_blurry_frame(self):
        """FPSS-6 must NOT suppress violence on a blurry frame (conservative)."""
        config = FPSSConfig(
            consensus_min=1,          # low consensus → votes will pass FPSS-5
            clip_nonviolent_threshold=0.65,
            clip_quality_threshold=0.4,
            temporal_debounce_secs=0.0,
            min_persons=1,
        )
        gate = FPSSGate(config)

        # CLIP model that would suppress if called (returns high nonviolent score)
        clip_model = MagicMock()
        clip_model.predict.return_value = 0.99  # would suppress

        blurry_frame = _make_blurry_frame()
        suppressed, reason = gate.apply(
            p1_vote=True,
            p2_vote=True,
            p3_vote=True,
            n_persons=2,
            zone_whitelisted=False,
            representative_frame=blurry_frame,
            clip_model=clip_model,
        )

        # Quality is low → CLIP should be skipped → no FPSS-6 suppression
        assert not suppressed or "FPSS-6" not in reason, (
            "CLIP should not suppress on blurry frame, but FPSS-6 fired"
        )
        # Confirm CLIP model was NOT called (quality gate blocked it)
        clip_model.predict.assert_not_called()

    def test_clip_suppression_fires_on_sharp_frame(self):
        """FPSS-6 must suppress when frame quality is sufficient and CLIP says non-violent."""
        config = FPSSConfig(
            consensus_min=1,
            clip_nonviolent_threshold=0.65,
            clip_quality_threshold=0.4,
            temporal_debounce_secs=0.0,
            min_persons=1,
        )
        gate = FPSSGate(config)

        clip_model = MagicMock()
        clip_model.predict.return_value = 0.90  # high nonviolent → suppress

        sharp_frame = _make_sharp_frame()
        suppressed, reason = gate.apply(
            p1_vote=True,
            p2_vote=True,
            p3_vote=True,
            n_persons=2,
            zone_whitelisted=False,
            representative_frame=sharp_frame,
            clip_model=clip_model,
        )

        assert suppressed is True
        assert "FPSS-6" in reason

    def test_quality_score_in_range(self):
        """compute_frame_quality_score must always return [0, 1]."""
        for _ in range(20):
            frame = (np.random.rand(100, 100, 3) * 255).astype(np.uint8)
            score = compute_frame_quality_score(frame)
            assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# VPDResult alert payload
# ---------------------------------------------------------------------------


class TestVPDResultPayload:
    def test_payload_contains_lighting_condition(self):
        """Alert payload must include lighting_condition field."""
        result = VPDResult(
            violence_detected=True,
            confidence=0.85,
            lighting_condition=LightingCondition.IR_NIGHT,
            camera_id="cam_01",
        )
        payload = result.to_alert_payload()
        assert "lighting_condition" in payload
        assert payload["lighting_condition"] == "ir_night"

    def test_payload_contains_weights_used(self):
        """Alert payload must include weights_used dict."""
        result = VPDResult(
            violence_detected=False,
            confidence=0.3,
            weights_used={"p1": 0.5, "p2": 0.15, "p3": 0.35},
        )
        payload = result.to_alert_payload()
        assert "weights_used" in payload
        assert payload["weights_used"]["p3"] == 0.35

    def test_payload_preserves_existing_schema_fields(self):
        """Core alert schema fields must be present and correct."""
        result = VPDResult(
            violence_detected=True,
            confidence=0.91,
            p1_score=0.80,
            p2_score=0.75,
            p3_score=0.85,
            fpss_suppressed=False,
            fpss_reason="",
            camera_id="cam_test",
        )
        payload = result.to_alert_payload()
        required = {
            "violence_detected", "confidence", "camera_id", "timestamp",
            "p1_score", "p2_score", "p3_score", "fpss_suppressed", "fpss_reason",
        }
        for key in required:
            assert key in payload, f"Missing required key: {key}"

    def test_confidence_rounded(self):
        """Confidence must be rounded to 4 decimal places in payload."""
        result = VPDResult(violence_detected=True, confidence=0.123456789)
        payload = result.to_alert_payload()
        assert payload["confidence"] == 0.1235


# ---------------------------------------------------------------------------
# analyze_frame (live path)
# ---------------------------------------------------------------------------


class TestAnalyzeFrame:
    def test_analyze_frame_returns_vpd_result(self):
        """analyze_frame() must return a VPDResult instance."""
        det = _build_detector()
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        result = det.analyze_frame(frame, camera_id="cam_high")
        assert isinstance(result, VPDResult)

    def test_analyze_frame_has_camera_id(self):
        """VPDResult camera_id must match the argument passed."""
        det = _build_detector()
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        result = det.analyze_frame(frame, camera_id="cam_abc")
        assert result.camera_id == "cam_abc"


# ---------------------------------------------------------------------------
# FPSS gates
# ---------------------------------------------------------------------------


class TestFPSSGates:
    def _default_gate(self, **overrides) -> FPSSGate:
        defaults = dict(
            consensus_min=2,
            clip_nonviolent_threshold=0.65,
            clip_quality_threshold=0.4,
            temporal_debounce_secs=0.0,
            min_persons=1,
        )
        defaults.update(overrides)
        cfg = FPSSConfig(**defaults)
        return FPSSGate(cfg)

    def test_fpss1_insufficient_persons(self):
        """FPSS-1 must suppress when n_persons = 0."""
        gate = self._default_gate(min_persons=1)
        suppressed, reason = gate.apply(
            p1_vote=True, p2_vote=True, p3_vote=True,
            n_persons=0, zone_whitelisted=False,
            representative_frame=None, clip_model=None,
        )
        assert suppressed
        assert "FPSS-1" in reason

    def test_fpss2_zone_whitelisted(self):
        """FPSS-2 must suppress when zone is whitelisted."""
        gate = self._default_gate()
        suppressed, reason = gate.apply(
            p1_vote=True, p2_vote=True, p3_vote=True,
            n_persons=2, zone_whitelisted=True,
            representative_frame=None, clip_model=None,
        )
        assert suppressed
        assert "FPSS-2" in reason

    def test_fpss5_insufficient_consensus(self):
        """FPSS-5 must suppress when only one pathway votes positive."""
        gate = self._default_gate(consensus_min=2)
        suppressed, reason = gate.apply(
            p1_vote=True, p2_vote=False, p3_vote=False,
            n_persons=2, zone_whitelisted=False,
            representative_frame=None, clip_model=None,
        )
        assert suppressed
        assert "FPSS-5" in reason

    def test_all_gates_pass_no_suppression(self):
        """All gates passing must result in no suppression."""
        gate = self._default_gate(consensus_min=2)
        suppressed, reason = gate.apply(
            p1_vote=True, p2_vote=True, p3_vote=True,
            n_persons=2, zone_whitelisted=False,
            representative_frame=None, clip_model=None,
        )
        assert suppressed is False
        assert reason == ""