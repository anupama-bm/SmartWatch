"""Tests for CCTV-specific robustness enhancements."""

from __future__ import annotations

import numpy as np

from modules.camera_calration import CameraRegistry
from modules.lighting_detector import LightingAnalyser, LightingCondition
from modules.violence_detector import FPSSGate, ViolenceDetector


def test_camera_registry_fallback_defaults() -> None:
    """Returns safe defaults when a camera profile is missing."""
    registry = CameraRegistry(config={"cameras": []})
    profile = registry.get_profile("cam_missing")
    assert profile.mount_height_m == 3.0
    assert profile.fov_degrees == 90.0
    assert profile.ir_mode is False


def test_camera_registry_loads_from_config() -> None:
    """Loads camera metadata fields from config camera entries."""
    registry = CameraRegistry(
        config={
            "cameras": [
                {
                    "id": "cam_01",
                    "mount_height_m": 5.0,
                    "fov_degrees": 110.0,
                    "ir_mode": True,
                    "location_zone": "parking",
                }
            ]
        }
    )
    profile = registry.get_profile("cam_01")
    assert profile.mount_height_m == 5.0
    assert profile.location_zone == "parking"


def test_topdown_reweighting_sets_p3_weight_to_035() -> None:
    """Uses top-down geometry weights when camera is high-mounted."""
    detector = object.__new__(ViolenceDetector)
    detector.config = {
        "p1_weight": 0.5,
        "p2_weight": 0.3,
        "p3_weight": 0.2,
        "topdown_reweighting": {
            "mount_height_threshold_m": 4.0,
            "p2_weight": 0.15,
            "p3_weight": 0.35,
        },
    }
    profile = CameraRegistry(config={"cameras": [{"id": "cam_top", "mount_height_m": 5.5}]}).get_profile(
        "cam_top"
    )
    _, p2_weight, p3_weight = detector._effective_weights(profile)
    assert p2_weight == 0.15
    assert p3_weight == 0.35


def test_clip_suppression_skipped_when_quality_low() -> None:
    """Skips CLIP suppression when image quality gate fails."""
    fpss = FPSSGate(
        {
            "fpss_consensus_min": 1,
            "clip_suppress_threshold": 0.5,
            "clip_quality_min_threshold": 0.4,
            "fpss_cooldown_secs": 0.0,
        }
    )
    detected, _, checks = fpss.apply(
        cam_id="cam_qlt",
        track_id=1,
        zone_name="zone",
        p1_score=0.9,
        p1_available=True,
        p2_count=5,
        p2_available=True,
        p3_score=0.8,
        p3_available=True,
        p1_threshold=0.7,
        p2_min_indicators=3,
        p3_threshold=0.05,
        clip_score=0.9,
        quality_score=0.1,
    )
    assert detected is False  # temporal gate may still block first window
    assert any("quality_low_skip" in c for c in checks)
    assert all("clip_suppress" not in c for c in checks)


def test_lighting_analyser_detects_ir_mode_from_grayscale_frame() -> None:
    """Detects IR_NIGHT for synthetic grayscale-like scene."""
    analyser = LightingAnalyser()
    frame = np.full((120, 160, 3), 90, dtype=np.uint8)
    frame[:, :, 0] += 2
    frame[:, :, 1] += 1
    assert analyser.detect_ir_mode(frame) is True
    assert analyser.detect(frame) == LightingCondition.IR_NIGHT
