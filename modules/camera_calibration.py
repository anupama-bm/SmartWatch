"""
modules/camera_calibration.py — Camera geometric calibration for VPD pathways.

Provides per-camera mount geometry so P2 (skeletal joint-angle) and the FPSS
ensemble can compensate for top-down viewing distortion that compresses
vertical joint angles and shifts the apparent violence signature.

Usage
-----
    registry = CameraCalibrationRegistry(config)
    profile  = registry.get_profile("cam_01")
    factor   = profile.angle_correction_factor()
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Safe defaults — used whenever a camera_id is not found in the registry
# ---------------------------------------------------------------------------
_DEFAULT_MOUNT_HEIGHT_M: float = 3.0
_DEFAULT_FOV_DEGREES: float = 90.0
_DEFAULT_IR_MODE: bool = False
_DEFAULT_LOCATION_ZONE: str = "unknown"


@dataclass
class CameraProfile:
    """Geometric and environmental profile for a single CCTV camera.

    Attributes:
        camera_id: Unique camera identifier (matches config.yaml / alert payload).
        mount_height_m: Physical mounting height above ground in metres.
        fov_degrees: Horizontal field-of-view in degrees.
        ir_mode: True if the camera operates in infra-red / night-vision mode.
        location_zone: Semantic zone label (e.g. "entrance", "car_park").
    """

    camera_id: str
    mount_height_m: float = _DEFAULT_MOUNT_HEIGHT_M
    fov_degrees: float = _DEFAULT_FOV_DEGREES
    ir_mode: bool = _DEFAULT_IR_MODE
    location_zone: str = _DEFAULT_LOCATION_ZONE

    # ------------------------------------------------------------------
    # Derived geometry
    # ------------------------------------------------------------------

    def angle_correction_factor(self) -> float:
        """Compute the geometric correction factor for P2 joint-angle thresholds.

        A camera mounted higher compresses the *vertical* component of joint
        angles (e.g. an elbow raised to 90° appears much smaller from 6 m than
        from 3 m).  We model this with the ratio of the tangent of the
        depression angle at a nominal body height of 1.7 m.

        Formula
        -------
        Let h  = mount_height_m
            hb = 1.7  (nominal body / action height, metres)

        depression_angle = arctan(hb / h)

        At reference height h_ref = 3.0 m:
            factor = tan(arctan(hb / h_ref)) / tan(arctan(hb / h))
                   = (hb / h_ref) / (hb / h)
                   = h / h_ref

        So the threshold is *multiplied* by this factor — a higher camera
        needs a proportionally smaller observed angle to infer the same action.

        Returns:
            float ≥ 1.0  (1.0 at exactly 3 m; increases with height)
        """
        h_ref: float = 3.0
        hb: float = 1.7
        # Simplified closed form: factor = h / h_ref
        # Derivation above confirms this is exact for the tan-ratio model.
        factor = max(1.0, self.mount_height_m / h_ref)
        return round(factor, 4)

    def corrected_p2_min_indicators(self, base_min: int = 3) -> int:
        """Return the corrected minimum P2 indicator count for this camera.

        The ≥3-of-7 threshold is scaled down proportionally for high cameras
        (fewer indicators fire because vertical angles are compressed), but
        clamped to a minimum of 1 to avoid trivial triggers.

        Args:
            base_min: The uncorrected minimum (default 3, from config).

        Returns:
            Adjusted minimum indicator count (int, ≥ 1).
        """
        factor = self.angle_correction_factor()
        # Higher camera → lower effective threshold (easier to trigger P2)
        adjusted = base_min / factor
        return max(1, round(adjusted))


class CameraCalibrationRegistry:
    """Loads and serves CameraProfile objects from config.yaml.

    The registry reads a ``camera_calibration`` section in the config dict.
    Each entry must have a ``camera_id`` key; all other fields are optional
    and fall back to safe defaults.

    Falls back to safe defaults silently when a camera_id is not registered,
    so the pipeline always has a usable profile even for unconfigured feeds.

    Args:
        config: Parsed config dict (from core.config.get_config()).
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._profiles: dict[str, CameraProfile] = {}
        self._load(config)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_profile(self, camera_id: str) -> CameraProfile:
        """Return the CameraProfile for *camera_id*, or safe defaults.

        Args:
            camera_id: The camera identifier to look up.

        Returns:
            CameraProfile — either the registered one or a default profile.
        """
        if camera_id in self._profiles:
            return self._profiles[camera_id]
        logger.debug(
            "CameraCalibrationRegistry: no profile for '%s', using defaults.",
            camera_id,
        )
        return CameraProfile(
            camera_id=camera_id,
            mount_height_m=_DEFAULT_MOUNT_HEIGHT_M,
            fov_degrees=_DEFAULT_FOV_DEGREES,
            ir_mode=_DEFAULT_IR_MODE,
            location_zone=_DEFAULT_LOCATION_ZONE,
        )

    def register(self, profile: CameraProfile) -> None:
        """Manually register or overwrite a CameraProfile.

        Args:
            profile: CameraProfile instance to register.
        """
        self._profiles[profile.camera_id] = profile
        logger.debug("Registered camera profile: %s", profile.camera_id)

    def all_profiles(self) -> list[CameraProfile]:
        """Return all registered profiles.

        Returns:
            List of CameraProfile instances.
        """
        return list(self._profiles.values())

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load(self, config: dict[str, Any]) -> None:
        """Parse the ``camera_calibration`` section from config.

        Args:
            config: Full application config dict.
        """
        entries: list[dict[str, Any]] = config.get("camera_calibration", [])
        if not entries:
            entries = config.get("cameras", [])

        if not entries:
            logger.debug(
                "CameraCalibrationRegistry: no 'camera_calibration' or 'cameras' section "
                "in config — all cameras will use defaults."
            )
            return

        for entry in entries:
            cam_id = entry.get("camera_id") or entry.get("id")
            if not cam_id:
                logger.warning(
                    "CameraCalibrationRegistry: skipping entry without camera identifier: %s",
                    entry,
                )
                continue

            profile = CameraProfile(
                camera_id=str(cam_id),
                mount_height_m=float(entry.get("mount_height_m", _DEFAULT_MOUNT_HEIGHT_M)),
                fov_degrees=float(entry.get("fov_degrees", _DEFAULT_FOV_DEGREES)),
                ir_mode=bool(entry.get("ir_mode", _DEFAULT_IR_MODE)),
                location_zone=str(entry.get("location_zone", _DEFAULT_LOCATION_ZONE)),
            )
            self._profiles[profile.camera_id] = profile
            logger.debug("Loaded camera profile: %s (height=%.1fm)", profile.camera_id, profile.mount_height_m)

        logger.info(
            "CameraCalibrationRegistry: loaded %d profile(s).", len(self._profiles)
        )