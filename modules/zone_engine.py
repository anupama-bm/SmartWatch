"""
SmartWatch Zone Engine
Shapely-based zone containment, unauthorized entry detection,
behavioral baseline scoring with cold-start support
"""

import time
import threading
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np
from shapely.geometry import Point, Polygon
from loguru import logger

from core.config import get_config
from modules.detector import Detection, DetectionFrame


@dataclass
class ZoneEvent:
    event_type: str
    cam_id: str
    zone_name: str
    track_id: int
    class_name: str
    severity: str
    risk_score: float
    risk_reason: str
    authorised: bool
    timestamp: float
    entity_label: Optional[str] = None
    bbox: Optional[Tuple[int, int, int, int]] = None
    dwell_secs: float = 0.0
    frame: Optional[np.ndarray] = None


@dataclass
class ZoneConfig:
    name: str
    cam_id: str
    polygon_norm: List[Tuple[float, float]]  # normalized [0-1]
    zone_type: str = "general"
    violence_sensitivity: float = 0.72
    whitelist_roles: List[str] = field(default_factory=list)

    def get_pixel_polygon(self, width: int, height: int) -> Polygon:
        points = [(x * width, y * height) for x, y in self.polygon_norm]
        return Polygon(points)

    def contains_normalized(self, cx: float, cy: float) -> bool:
        """Check if normalized center point is inside zone."""
        pt = Point(cx, cy)
        poly = Polygon(self.polygon_norm)
        return poly.contains(pt)


class DwellTracker:
    """Tracks how long each object has been in each zone."""

    def __init__(self):
        self._entry_times: Dict[Tuple[str, int, str], float] = {}  # (cam_id, track_id, zone) -> entry_time
        self._lock = threading.Lock()

    def enter(self, cam_id: str, track_id: int, zone_name: str) -> float:
        key = (cam_id, track_id, zone_name)
        with self._lock:
            if key not in self._entry_times:
                self._entry_times[key] = time.time()
            return self._entry_times[key]

    def dwell_secs(self, cam_id: str, track_id: int, zone_name: str) -> float:
        key = (cam_id, track_id, zone_name)
        with self._lock:
            if key not in self._entry_times:
                return 0.0
            return time.time() - self._entry_times[key]

    def exit(self, cam_id: str, track_id: int, zone_name: str) -> None:
        key = (cam_id, track_id, zone_name)
        with self._lock:
            self._entry_times.pop(key, None)

    def get_all_active(self, cam_id: str) -> Dict[int, Dict[str, float]]:
        with self._lock:
            result: Dict[int, Dict[str, float]] = {}
            now = time.time()
            for (c, tid, zone), t in self._entry_times.items():
                if c == cam_id:
                    if tid not in result:
                        result[tid] = {}
                    result[tid][zone] = now - t
            return result


class ZoneEngine:
    """Manages zone logic, unauthorized entry detection, and loitering."""

    def __init__(self, db_conn=None):
        self.config = get_config()
        self.zones: Dict[str, ZoneConfig] = {}
        self.dwell_tracker = DwellTracker()
        self._prev_zone_memberships: Dict[Tuple[str, int], set] = {}
        self._lock = threading.Lock()
        self._db_conn = db_conn
        self._load_zones()

    def _load_zones(self) -> None:
        zone_cfgs = self.config.get("zones", [])
        for z in zone_cfgs:
            zc = ZoneConfig(
                name=z["name"],
                cam_id=z["cam_id"],
                polygon_norm=z["polygon"],
                zone_type=z.get("type", "general"),
                violence_sensitivity=z.get("violence_sensitivity", 0.72),
                whitelist_roles=z.get("whitelist", []),
            )
            self.zones[z["name"]] = zc
        logger.info(f"Loaded {len(self.zones)} zones")

    def reload_zones(self) -> None:
        """Reload zones from database (for runtime updates)."""
        if self._db_conn:
            # Future: load from DB zone config table
            pass
        self._load_zones()

    def get_zones_for_camera(self, cam_id: str) -> List[ZoneConfig]:
        return [z for z in self.zones.values() if z.cam_id == cam_id]

    def process_detection_frame(
        self,
        det_frame: DetectionFrame,
        authorised_tracks: Dict[int, dict] = None,
    ) -> List[ZoneEvent]:
        """Process detections and generate zone events."""
        events = []
        if authorised_tracks is None:
            authorised_tracks = {}

        cam_zones = self.get_zones_for_camera(det_frame.cam_id)
        if not cam_zones:
            return events

        loitering_thresh = self.config.get("anomaly", {}).get("loitering_threshold_secs", 120)

        for det in det_frame.detections:
            if det.class_name != "person":
                continue

            current_zones = set()
            for zone in cam_zones:
                if zone.contains_normalized(det.center[0], det.center[1]):
                    current_zones.add(zone.name)
                    self.dwell_tracker.enter(det.cam_id, det.track_id, zone.name)

            track_key = (det.cam_id, det.track_id)
            prev_zones = self._prev_zone_memberships.get(track_key, set())

            # Detect zone entries
            new_zones = current_zones - prev_zones
            for zone_name in new_zones:
                zone = self.zones[zone_name]
                entity_info = authorised_tracks.get(det.track_id, {})
                role = entity_info.get("role", "unknown")
                label = entity_info.get("label")
                authorised = role in zone.whitelist_roles or zone.zone_type == "general"

                if not authorised:
                    risk = self._compute_risk_score(det, zone, entity_info)
                    events.append(ZoneEvent(
                        event_type="unauthorized_zone_entry",
                        cam_id=det.cam_id,
                        zone_name=zone_name,
                        track_id=det.track_id,
                        class_name=det.class_name,
                        severity="CRITICAL",
                        risk_score=risk,
                        risk_reason=f"Role '{role}' not permitted in zone '{zone_name}' (type: {zone.zone_type})",
                        authorised=False,
                        timestamp=det.timestamp,
                        entity_label=label,
                        bbox=det.bbox,
                        dwell_secs=0.0,
                        frame=det_frame.frame,
                    ))

            # Check loitering for unknown persons
            for zone_name in current_zones:
                dwell = self.dwell_tracker.dwell_secs(det.cam_id, det.track_id, zone_name)
                entity_info = authorised_tracks.get(det.track_id, {})
                role = entity_info.get("role", "unknown")

                if role == "unknown" and dwell >= loitering_thresh:
                    # Fire loitering every 30s to avoid spam
                    if int(dwell) % 30 == 0 and int(dwell) > 0:
                        events.append(ZoneEvent(
                            event_type="loitering",
                            cam_id=det.cam_id,
                            zone_name=zone_name,
                            track_id=det.track_id,
                            class_name=det.class_name,
                            severity="HIGH",
                            risk_score=min(50 + (dwell / 60) * 5, 85),
                            risk_reason=f"Unknown person loitering for {int(dwell)}s in {zone_name}",
                            authorised=False,
                            timestamp=det.timestamp,
                            entity_label=None,
                            bbox=det.bbox,
                            dwell_secs=dwell,
                            frame=det_frame.frame,
                        ))

            # Update membership tracking
            # Exited zones
            exited = prev_zones - current_zones
            for zone_name in exited:
                self.dwell_tracker.exit(det.cam_id, det.track_id, zone_name)

            self._prev_zone_memberships[track_key] = current_zones

        return events

    def _compute_risk_score(
        self,
        det: Detection,
        zone: ZoneConfig,
        entity_info: dict,
    ) -> float:
        """Compute 0-100 risk score for unauthorized zone entry."""
        base = 70.0
        # Boost for restricted zone types
        if zone.zone_type == "restricted":
            base += 15
        elif zone.zone_type == "entrance":
            base -= 5
        # Detection confidence modifier
        base += (det.confidence - 0.5) * 20
        return min(max(base, 0), 100)

    def get_zone_polygons_for_overlay(self, cam_id: str, width: int, height: int) -> List[dict]:
        """Return zone polygon data for frontend overlay."""
        result = []
        for zone in self.get_zones_for_camera(cam_id):
            pixel_points = [(int(x * width), int(y * height)) for x, y in zone.polygon_norm]
            result.append({
                "name": zone.name,
                "type": zone.zone_type,
                "points": pixel_points,
                "normalized_points": zone.polygon_norm,
            })
        return result

    def upsert_zone(self, zone_data: dict) -> None:
        """Add or update a zone definition."""
        zc = ZoneConfig(
            name=zone_data["name"],
            cam_id=zone_data["cam_id"],
            polygon_norm=zone_data["polygon"],
            zone_type=zone_data.get("type", "general"),
            violence_sensitivity=zone_data.get("violence_sensitivity", 0.72),
            whitelist_roles=zone_data.get("whitelist", []),
        )
        self.zones[zc.name] = zc
        logger.info(f"Zone upserted: {zc.name}")

    def delete_zone(self, zone_name: str) -> bool:
        if zone_name in self.zones:
            del self.zones[zone_name]
            return True
        return False


# Singleton
_zone_engine: Optional[ZoneEngine] = None


def get_zone_engine() -> ZoneEngine:
    global _zone_engine
    if _zone_engine is None:
        _zone_engine = ZoneEngine()
    return _zone_engine
