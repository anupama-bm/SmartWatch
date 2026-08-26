"""
tests/test_camera_calibration.py — Tests for CameraCalibrationRegistry and CameraProfile.

Covers:
- Fallback defaults when camera_id is not registered
- Config loading from dict
- angle_correction_factor() formula
- corrected_p2_min_indicators() scaling
- register() overwrites correctly
- all_profiles() returns expected count
"""

from __future__ import annotations

import pytest

from modules.camera_calibration import (
    CameraCalibrationRegistry,
    CameraProfile,
    _DEFAULT_FOV_DEGREES,
    _DEFAULT_IR_MODE,
    _DEFAULT_LOCATION_ZONE,
    _DEFAULT_MOUNT_HEIGHT_M,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _registry_from_entries(entries: list[dict]) -> CameraCalibrationRegistry:
    config = {"camera_calibration": entries}
    return CameraCalibrationRegistry(config)


# ---------------------------------------------------------------------------
# Fallback defaults
# ---------------------------------------------------------------------------


class TestFallbackDefaults:
    def test_unknown_camera_returns_default_height(self):
        """Unregistered camera must return default mount height."""
        reg = CameraCalibrationRegistry({})
        profile = reg.get_profile("does_not_exist")
        assert profile.mount_height_m == _DEFAULT_MOUNT_HEIGHT_M

    def test_unknown_camera_returns_default_fov(self):
        """Unregistered camera must return default FOV."""
        reg = CameraCalibrationRegistry({})
        profile = reg.get_profile("does_not_exist")
        assert profile.fov_degrees == _DEFAULT_FOV_DEGREES

    def test_unknown_camera_returns_default_ir_mode(self):
        """Unregistered camera must return default IR mode."""
        reg = CameraCalibrationRegistry({})
        profile = reg.get_profile("cam_xyz")
        assert profile.ir_mode == _DEFAULT_IR_MODE

    def test_unknown_camera_returns_default_zone(self):
        """Unregistered camera must return default location zone."""
        reg = CameraCalibrationRegistry({})
        profile = reg.get_profile("cam_xyz")
        assert profile.location_zone == _DEFAULT_LOCATION_ZONE

    def test_unknown_camera_id_preserved(self):
        """Fallback profile must preserve the requested camera_id."""
        reg = CameraCalibrationRegistry({})
        profile = reg.get_profile("cam_test_42")
        assert profile.camera_id == "cam_test_42"

    def test_empty_calibration_section_gives_defaults(self):
        """Config with empty list must produce defaults for any camera."""
        reg = CameraCalibrationRegistry({"camera_calibration": []})
        profile = reg.get_profile("cam_01")
        assert profile.mount_height_m == _DEFAULT_MOUNT_HEIGHT_M


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


class TestConfigLoading:
    def test_loads_single_entry(self):
        """A single config entry must be loaded and retrievable."""
        reg = _registry_from_entries([
            {"camera_id": "cam_01", "mount_height_m": 5.0, "fov_degrees": 120.0,
             "ir_mode": True, "location_zone": "rooftop"}
        ])
        p = reg.get_profile("cam_01")
        assert p.mount_height_m == 5.0
        assert p.fov_degrees == 120.0
        assert p.ir_mode is True
        assert p.location_zone == "rooftop"

    def test_loads_multiple_entries(self):
        """Multiple config entries must all be retrievable."""
        reg = _registry_from_entries([
            {"camera_id": "cam_A", "mount_height_m": 3.0},
            {"camera_id": "cam_B", "mount_height_m": 7.0},
        ])
        assert reg.get_profile("cam_A").mount_height_m == 3.0
        assert reg.get_profile("cam_B").mount_height_m == 7.0

    def test_partial_entry_uses_defaults_for_missing_fields(self):
        """Entry with only camera_id must fill remaining fields with defaults."""
        reg = _registry_from_entries([{"camera_id": "cam_partial"}])
        p = reg.get_profile("cam_partial")
        assert p.mount_height_m == _DEFAULT_MOUNT_HEIGHT_M
        assert p.fov_degrees == _DEFAULT_FOV_DEGREES
        assert p.ir_mode == _DEFAULT_IR_MODE

    def test_entry_without_camera_id_skipped(self):
        """Entry without camera_id must be silently skipped."""
        reg = _registry_from_entries([
            {"mount_height_m": 4.0},              # no camera_id → skip
            {"camera_id": "cam_good", "mount_height_m": 2.5},
        ])
        assert len(reg.all_profiles()) == 1
        assert reg.all_profiles()[0].camera_id == "cam_good"

    def test_all_profiles_count(self):
        """all_profiles() must return exactly as many profiles as loaded."""
        reg = _registry_from_entries([
            {"camera_id": "cam_1", "mount_height_m": 3.0},
            {"camera_id": "cam_2", "mount_height_m": 4.0},
            {"camera_id": "cam_3", "mount_height_m": 6.0},
        ])
        assert len(reg.all_profiles()) == 3


# ---------------------------------------------------------------------------
# Manual registration
# ---------------------------------------------------------------------------


class TestManualRegistration:
    def test_register_overwrites_existing(self):
        """register() must overwrite an existing profile."""
        reg = _registry_from_entries([
            {"camera_id": "cam_01", "mount_height_m": 3.0}
        ])
        new_profile = CameraProfile(camera_id="cam_01", mount_height_m=8.0)
        reg.register(new_profile)
        assert reg.get_profile("cam_01").mount_height_m == 8.0

    def test_register_new_profile(self):
        """register() must make a new profile retrievable."""
        reg = CameraCalibrationRegistry({})
        profile = CameraProfile(camera_id="cam_new", mount_height_m=4.5)
        reg.register(profile)
        assert reg.get_profile("cam_new").mount_height_m == 4.5


# ---------------------------------------------------------------------------
# angle_correction_factor
# ---------------------------------------------------------------------------


class TestAngleCorrectionFactor:
    def test_factor_is_1_at_reference_height(self):
        """Correction factor must be exactly 1.0 at 3.0m (reference height)."""
        p = CameraProfile(camera_id="cam", mount_height_m=3.0)
        assert p.angle_correction_factor() == pytest.approx(1.0, abs=1e-4)

    def test_factor_increases_with_height(self):
        """Correction factor must increase for cameras above 3m."""
        low = CameraProfile(camera_id="cam_low", mount_height_m=3.0)
        high = CameraProfile(camera_id="cam_high", mount_height_m=6.0)
        assert high.angle_correction_factor() > low.angle_correction_factor()

    def test_factor_at_6m_is_2(self):
        """At 6m the factor should be 6/3 = 2.0."""
        p = CameraProfile(camera_id="cam", mount_height_m=6.0)
        assert p.angle_correction_factor() == pytest.approx(2.0, abs=1e-4)

    def test_factor_at_1m_clamps_to_1(self):
        """Factor must not drop below 1.0 for very low cameras."""
        p = CameraProfile(camera_id="cam", mount_height_m=1.0)
        assert p.angle_correction_factor() >= 1.0


# ---------------------------------------------------------------------------
# corrected_p2_min_indicators
# ---------------------------------------------------------------------------


class TestCorrectedP2MinIndicators:
    def test_at_reference_height_unchanged(self):
        """At 3m, corrected min indicators should equal the base value."""
        p = CameraProfile(camera_id="cam", mount_height_m=3.0)
        assert p.corrected_p2_min_indicators(base_min=3) == 3

    def test_high_camera_reduces_threshold(self):
        """High camera must reduce the indicator threshold."""
        p = CameraProfile(camera_id="cam", mount_height_m=6.0)
        corrected = p.corrected_p2_min_indicators(base_min=3)
        assert corrected < 3

    def test_minimum_clamp_is_1(self):
        """Corrected threshold must never be below 1."""
        p = CameraProfile(camera_id="cam", mount_height_m=30.0)
        assert p.corrected_p2_min_indicators(base_min=3) >= 1

    def test_custom_base_min(self):
        """Custom base_min parameter must be respected."""
        p = CameraProfile(camera_id="cam", mount_height_m=3.0)
        assert p.corrected_p2_min_indicators(base_min=5) == 5