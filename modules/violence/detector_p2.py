"""
detector_p2.py

Step 8 — The P2 pipeline. This is the one class the rest of the app talks
to. It wires together:

  frame -> PoseDetector -> pose_features (joints/angles/motion/interaction)
        -> ViolenceRuleEngine -> FPSS (false-positive suppression)
        -> final prediction JSON

Use one P2Detector instance per camera stream (it holds per-camera motion
history in MotionTracker). Don't share one instance across unrelated
cameras — their previous-frame state would get mixed up.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Deque, Dict, List, Optional

import numpy as np

from .pose_detector import PersonPose, get_pose_detector
from .pose_features import (
    MotionTracker,
    PersonFeatures,
    compute_angles,
    compute_body_center,
    compute_interaction_features,
    extract_joints,
)
from .violence_rules import ViolenceRuleEngine
from .fpss import FPSSGate


@dataclass
class P2Prediction:
    prediction: str
    confidence: float
    violence_score: int
    persons: int
    frame_number: int
    reason: List[str] = field(default_factory=list)
    raw_score: Optional[int] = None          # score before FPSS adjustment
    fpss_suppressed: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class P2Detector:
    """
    One instance per camera / video stream.
    """

    def __init__(
        self,
        zone_name: Optional[str] = None,
        fps: float = 25.0,
        num_poses: int = 4,
    ) -> None:
        self.pose_detector = get_pose_detector(num_poses=num_poses)  # shared singleton
        self.rule_engine = ViolenceRuleEngine(zone_name=zone_name)
        self.motion_tracker = MotionTracker(fps=fps)
        self.fpss = FPSSGate()
        self.zone_name = zone_name
        self._frame_number = 0
        self._prev_interpersonal_distance: Optional[float] = None
        self._prev_frame_time = time.time()

        # --- Sustained-aggression memory ---
        # A single frame scoring "fast_strike" alone (30) won't cross the
        # violence threshold (60) unless another rule ALSO fires on that
        # exact same frame. Real fights rarely line up that perfectly frame
        # by frame — a punch lands on one frame, the next punch might not
        # land until a second or two later. So instead of judging every
        # frame in total isolation, we keep a rolling window covering the
        # last few SECONDS (not just a handful of frames) of triggered rule
        # names. If the same aggressive rule fires repeatedly within that
        # window, we add a bonus on top of the raw per-frame score —
        # repeated strikes over a few seconds are themselves strong
        # evidence, even if no second rule ever co-fires on the identical
        # frame.
        window_seconds = 3.0
        window_frames = max(10, int(fps * window_seconds))
        self._recent_rule_names: Deque[List[str]] = deque(maxlen=window_frames)
        self._sustained_bonus_rules = {"fast_strike", "aggressive_lean", "closing_fast"}
        self._sustained_bonus_repeat_threshold = 3   # need this many hits within the window
        self._sustained_bonus_amount = 30             # points added once threshold is reached

    # -----------------------------------------------------------------
    def _build_person_features(self, people: List[PersonPose]) -> List[PersonFeatures]:
        features: List[PersonFeatures] = []
        for person in people:
            joints = extract_joints(person)
            angles = compute_angles(joints)
            motion = self.motion_tracker.update(person.person_index, joints, angles)
            center = compute_body_center(joints)
            features.append(
                PersonFeatures(
                    person_index=person.person_index,
                    joints=joints,
                    angles=angles,
                    motion=motion,
                    body_center=center,
                )
            )
        return features

    # -----------------------------------------------------------------
    def predict_frame(self, frame: np.ndarray) -> P2Prediction:
        """Run the full P2 pipeline on a single OpenCV (BGR) frame."""
        self._frame_number += 1
        now = time.time()
        dt = max(1e-3, now - self._prev_frame_time)
        self._prev_frame_time = now

        people = self.pose_detector.detect(frame)
        person_features = self._build_person_features(people)

        interaction = compute_interaction_features(
            person_features,
            prev_distance=self._prev_interpersonal_distance,
            dt=dt,
        )
        self._prev_interpersonal_distance = interaction.get("interpersonal_distance")

        # If nobody is visible, short-circuit — nothing to evaluate.
        if not person_features:
            return P2Prediction(
                prediction="Non-Violence",
                confidence=0.0,
                violence_score=0,
                persons=0,
                frame_number=self._frame_number,
                reason=["No person detected"],
            )

        # Use the most "active" person's angles/motion as the primary signal
        # (the one with the highest wrist speed), since violence usually
        # centers on one aggressor.
        primary = max(
            person_features,
            key=lambda pf: pf.motion.get("max_wrist_speed", 0.0),
        )

        rule_output = self.rule_engine.evaluate(primary.angles, primary.motion, interaction)

        # --- Sustained-aggression bonus ---
        # A punch alone scores 30 and resets every frame since scoring is
        # frame-independent. Real fights rarely line up two different rules
        # on the exact same frame. So: if the same aggressive rule keeps
        # firing across the last several frames, treat that repetition
        # itself as extra evidence and add a bonus on top of the raw score.
        triggered_names = [r.name for r in rule_output.rule_results if r.triggered]
        self._recent_rule_names.append(triggered_names)

        recent_counts: Dict[str, int] = {}
        for frame_rules in self._recent_rule_names:
            for name in frame_rules:
                if name in self._sustained_bonus_rules:
                    recent_counts[name] = recent_counts.get(name, 0) + 1

        sustained_reason = None
        adjusted_score = rule_output.violence_score
        for name, count in recent_counts.items():
            if count >= self._sustained_bonus_repeat_threshold:
                adjusted_score = min(100, adjusted_score + self._sustained_bonus_amount)
                sustained_reason = f"Repeated aggressive pattern ({name}) across recent frames ({count}x)"
                break  # one bonus per frame is enough

        reasons = list(rule_output.reasons)
        if sustained_reason:
            reasons.append(sustained_reason)

        adjusted_confidence = round(adjusted_score / 100.0, 2)
        adjusted_decision = (
            "Violence" if adjusted_score >= self.rule_engine.thresholds["violence_score_threshold"] else "Non-Violence"
        )

        # FPSS — smooth out one-off spikes across frames before calling it "Violence"
        fpss_result = self.fpss.check(adjusted_decision, adjusted_confidence)

        return P2Prediction(
            prediction=fpss_result.final_decision,
            confidence=fpss_result.final_confidence,
            violence_score=adjusted_score,
            persons=len(person_features),
            frame_number=self._frame_number,
            reason=reasons or ["No violence indicators"],
            raw_score=rule_output.violence_score,
            fpss_suppressed=fpss_result.suppressed,
        )

    def reset(self) -> None:
        """Call this when starting a new video/stream to clear history."""
        self._frame_number = 0
        self._prev_interpersonal_distance = None
        self.motion_tracker.reset()
        self.fpss.reset()


# ---------------------------------------------------------------------------
# Step 10 — Live detection convenience function
# ---------------------------------------------------------------------------
def predict_live(frame: np.ndarray, detector: P2Detector) -> dict:
    """
    Thin convenience wrapper for live camera use:
        detector = P2Detector(zone_name="main_entrance")
        result = predict_live(frame, detector)
    """
    return detector.predict_frame(frame).to_dict()