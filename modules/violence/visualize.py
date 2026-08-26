"""
visualize.py — draws skeleton, angles, bounding box, score, and prediction
onto a frame. Pure drawing, no effect on detection.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from .detector_p2 import P2Prediction
from .pose_features import JOINT_INDEX, Joint2D

SKELETON_EDGES = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]

COLOR_VIOLENCE = (0, 0, 255)
COLOR_SAFE = (0, 200, 0)
COLOR_SKELETON = (255, 200, 0)


def _to_pixel(joint: Joint2D, width: int, height: int) -> Tuple[int, int]:
    return int(joint.x * width), int(joint.y * height)


def draw_skeleton(frame: np.ndarray, joints: Dict[str, Joint2D], color: Tuple[int, int, int] = COLOR_SKELETON) -> None:
    h, w = frame.shape[:2]
    for a_name, b_name in SKELETON_EDGES:
        if a_name in joints and b_name in joints:
            a_px = _to_pixel(joints[a_name], w, h)
            b_px = _to_pixel(joints[b_name], w, h)
            cv2.line(frame, a_px, b_px, color, 2)
    for joint in joints.values():
        cv2.circle(frame, _to_pixel(joint, w, h), 4, color, -1)


def draw_angles(frame: np.ndarray, joints: Dict[str, Joint2D], angles: Dict[str, float]) -> None:
    h, w = frame.shape[:2]
    angle_to_joint = {
        "left_elbow_angle": "left_elbow",
        "right_elbow_angle": "right_elbow",
        "left_knee_angle": "left_knee",
        "right_knee_angle": "right_knee",
    }
    for angle_name, joint_name in angle_to_joint.items():
        if angle_name in angles and joint_name in joints:
            px = _to_pixel(joints[joint_name], w, h)
            cv2.putText(frame, f"{angles[angle_name]:.0f}", (px[0] + 5, px[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


def draw_bounding_box(frame: np.ndarray, joints: Dict[str, Joint2D], color: Tuple[int, int, int]) -> None:
    if not joints:
        return
    h, w = frame.shape[:2]
    xs = [j.x * w for j in joints.values()]
    ys = [j.y * h for j in joints.values()]
    pad = 20
    x1, y1 = int(min(xs) - pad), int(min(ys) - pad)
    x2, y2 = int(max(xs) + pad), int(max(ys) + pad)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)


def draw_prediction_banner(frame: np.ndarray, prediction: P2Prediction) -> None:
    color = COLOR_VIOLENCE if prediction.prediction == "Violence" else COLOR_SAFE
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), color, -1)
    text = (f"{prediction.prediction}  |  Score: {prediction.violence_score}  |  "
            f"Confidence: {prediction.confidence:.2f}  |  Persons: {prediction.persons}")
    cv2.putText(frame, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def draw_overlay(
    frame: np.ndarray,
    joints_per_person: List[Dict[str, Joint2D]],
    angles_per_person: List[Dict[str, float]],
    prediction: P2Prediction,
) -> np.ndarray:
    color = COLOR_VIOLENCE if prediction.prediction == "Violence" else COLOR_SAFE
    for joints, angles in zip(joints_per_person, angles_per_person):
        draw_skeleton(frame, joints, color)
        draw_angles(frame, joints, angles)
        draw_bounding_box(frame, joints, color)
    draw_prediction_banner(frame, prediction)
    return frame