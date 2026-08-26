"""
pose_features.py

Turns raw MediaPipe landmarks into joints, angles, motion, and interaction
features. Doesn't decide violent/not-violent — that's violence_rules.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .pose_detector import PersonPose

JOINT_INDEX = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}


@dataclass
class Joint2D:
    x: float
    y: float
    visibility: float


@dataclass
class PersonFeatures:
    person_index: int
    joints: Dict[str, Joint2D] = field(default_factory=dict)
    angles: Dict[str, float] = field(default_factory=dict)
    motion: Dict[str, float] = field(default_factory=dict)
    body_center: Optional[Tuple[float, float]] = None


def extract_joints(person: PersonPose) -> Dict[str, Joint2D]:
    joints: Dict[str, Joint2D] = {}
    for name, idx in JOINT_INDEX.items():
        if idx < len(person.landmarks):
            lm = person.landmarks[idx]
            joints[name] = Joint2D(x=lm.x, y=lm.y, visibility=lm.visibility)
    return joints


def compute_body_center(joints: Dict[str, Joint2D]) -> Optional[Tuple[float, float]]:
    if "left_hip" in joints and "right_hip" in joints:
        lh, rh = joints["left_hip"], joints["right_hip"]
        return ((lh.x + rh.x) / 2.0, (lh.y + rh.y) / 2.0)
    return None


def _angle_between(a: Joint2D, b: Joint2D, c: Joint2D) -> Optional[float]:
    """Angle at vertex b, formed by points a-b-c, in degrees.
    angle = arccos( (BA . BC) / (|BA| * |BC|) )"""
    if min(a.visibility, b.visibility, c.visibility) < 0.3:
        return None

    ba = (a.x - b.x, a.y - b.y)
    bc = (c.x - b.x, c.y - b.y)

    mag_ba = math.hypot(*ba)
    mag_bc = math.hypot(*bc)
    if mag_ba == 0 or mag_bc == 0:
        return None

    dot = ba[0] * bc[0] + ba[1] * bc[1]
    cos_angle = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
    return math.degrees(math.acos(cos_angle))


def compute_angles(joints: Dict[str, Joint2D]) -> Dict[str, float]:
    angles: Dict[str, float] = {}

    def need(*names: str) -> bool:
        return all(n in joints for n in names)

    if need("left_shoulder", "left_elbow", "left_wrist"):
        v = _angle_between(joints["left_shoulder"], joints["left_elbow"], joints["left_wrist"])
        if v is not None:
            angles["left_elbow_angle"] = v

    if need("right_shoulder", "right_elbow", "right_wrist"):
        v = _angle_between(joints["right_shoulder"], joints["right_elbow"], joints["right_wrist"])
        if v is not None:
            angles["right_elbow_angle"] = v

    if need("left_hip", "left_knee", "left_ankle"):
        v = _angle_between(joints["left_hip"], joints["left_knee"], joints["left_ankle"])
        if v is not None:
            angles["left_knee_angle"] = v

    if need("right_hip", "right_knee", "right_ankle"):
        v = _angle_between(joints["right_hip"], joints["right_knee"], joints["right_ankle"])
        if v is not None:
            angles["right_knee_angle"] = v

    if need("left_shoulder", "right_shoulder"):
        ls, rs = joints["left_shoulder"], joints["right_shoulder"]
        angles["shoulder_angle"] = math.degrees(math.atan2(rs.y - ls.y, rs.x - ls.x))

    if need("left_hip", "right_hip"):
        lh, rh = joints["left_hip"], joints["right_hip"]
        angles["hip_angle"] = math.degrees(math.atan2(rh.y - lh.y, rh.x - lh.x))

    return angles


class MotionTracker:
    """Keeps previous frame's joints/angles per person slot so speed and
    angle-change can be calculated frame to frame."""

    def __init__(self, fps: float = 25.0) -> None:
        self.fps = fps
        self._prev_joints: Dict[int, Dict[str, Joint2D]] = {}
        self._prev_angles: Dict[int, Dict[str, float]] = {}
        self._prev_center: Dict[int, Tuple[float, float]] = {}

    def update(self, person_index: int, joints: Dict[str, Joint2D], angles: Dict[str, float]) -> Dict[str, float]:
        motion: Dict[str, float] = {}
        dt = 1.0 / self.fps if self.fps > 0 else 1.0 / 25.0

        prev_j = self._prev_joints.get(person_index)
        prev_a = self._prev_angles.get(person_index)
        prev_c = self._prev_center.get(person_index)

        def speed(name: str) -> Optional[float]:
            if prev_j and name in prev_j and name in joints:
                dx = joints[name].x - prev_j[name].x
                dy = joints[name].y - prev_j[name].y
                return math.hypot(dx, dy) / dt
            return None

        for name, key in [
            ("left_wrist", "left_wrist_speed"),
            ("right_wrist", "right_wrist_speed"),
            ("left_elbow", "left_elbow_speed"),
            ("right_elbow", "right_elbow_speed"),
            ("left_shoulder", "left_shoulder_speed"),
            ("right_shoulder", "right_shoulder_speed"),
            ("left_hip", "left_hip_speed"),
            ("right_hip", "right_hip_speed"),
        ]:
            s = speed(name)
            if s is not None:
                motion[key] = s

        wrist_speeds = [motion[k] for k in ("left_wrist_speed", "right_wrist_speed") if k in motion]
        if wrist_speeds:
            motion["max_wrist_speed"] = max(wrist_speeds)

        elbow_speeds = [motion[k] for k in ("left_elbow_speed", "right_elbow_speed") if k in motion]
        if elbow_speeds:
            motion["max_elbow_speed"] = max(elbow_speeds)

        center = compute_body_center(joints)
        if center and prev_c:
            dx, dy = center[0] - prev_c[0], center[1] - prev_c[1]
            motion["body_center_speed"] = math.hypot(dx, dy) / dt
            motion["movement_direction_deg"] = math.degrees(math.atan2(dy, dx))

        if prev_a:
            for angle_name, curr_val in angles.items():
                if angle_name in prev_a:
                    motion[f"{angle_name}_change"] = abs(curr_val - prev_a[angle_name]) / dt

        self._prev_joints[person_index] = joints
        self._prev_angles[person_index] = angles
        self._prev_center[person_index] = center if center else self._prev_center.get(person_index)

        return motion

    def reset(self) -> None:
        self._prev_joints.clear()
        self._prev_angles.clear()
        self._prev_center.clear()


def compute_interaction_features(
    people_features: List[PersonFeatures],
    prev_distance: Optional[float] = None,
    dt: float = 1.0 / 25.0,
) -> Dict[str, float]:
    num_people = len(people_features)
    result: Dict[str, float] = {"num_people": float(num_people)}

    if num_people < 2:
        return result

    p1, p2 = people_features[0], people_features[1]
    if p1.body_center is None or p2.body_center is None:
        return result

    dx = p1.body_center[0] - p2.body_center[0]
    dy = p1.body_center[1] - p2.body_center[1]
    distance = math.hypot(dx, dy)
    result["interpersonal_distance"] = distance

    a1 = p1.angles.get("shoulder_angle")
    a2 = p2.angles.get("shoulder_angle")
    if a1 is not None and a2 is not None:
        result["relative_orientation_deg"] = abs(a1 - a2)

    if prev_distance is not None and dt > 0:
        result["closing_speed"] = (prev_distance - distance) / dt

    return result