"""Camera calibration profile and registry utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from core.config import get_config


@dataclass(frozen=True)
class CameraProfile:
    """Per-camera metadata used for geometry-aware inference."""

    camera_id: str
    mount_height_m: float
    fov_degrees: float
    ir_mode: bool
    location_zone: str


class CameraRegistry:
    """Loads camera profiles from config and provides safe defaults."""

    def __init__(self, config: Dict[str, Any] | None = None):
        self._config = config or get_config()
        self._profiles: Dict[str, CameraProfile] = {}
        self._load_profiles()

    def _load_profiles(self) -> None:
        for entry in self._config.get("cameras", []):
            camera_id = str(entry.get("id", "")).strip()
            if not camera_id:
                continue
            self._profiles[camera_id] = CameraProfile(
                camera_id=camera_id,
                mount_height_m=float(entry.get("mount_height_m", 3.0)),
                fov_degrees=float(entry.get("fov_degrees", 90.0)),
                ir_mode=bool(entry.get("ir_mode", False)),
                location_zone=str(entry.get("location_zone", "unknown")),
            )

    def get_profile(self, camera_id: str) -> CameraProfile:
        """Returns a camera profile with safe defaults if missing."""
        if camera_id in self._profiles:
            return self._profiles[camera_id]
        return CameraProfile(
            camera_id=camera_id,
            mount_height_m=3.0,
            fov_degrees=90.0,
            ir_mode=False,
            location_zone="unknown",
        )
