"""
violence_rules.py

Step 6/7 — The rule engine.

Takes the angles, motion features, and interaction features (from
pose_features.py) and turns them into a Violence Score (0-100) using
simple, readable IF/THEN rules. Thresholds are NOT hard-coded here —
they're loaded from config/zones_p2.yaml so you can tune them without
touching code.

Each rule is a small, independent function so you can add/remove/tune
rules without breaking the others ("modular", per the spec).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import yaml

DEFAULT_CONFIG_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "config", "zones_p2.yaml")
)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------
DEFAULT_THRESHOLDS = {
    "wrist_speed_high": 1.8,          # normalized units/sec (frame-width-relative)
    "elbow_angle_change_high": 220.0,  # degrees/sec
    "close_interaction_distance": 0.25,  # normalized distance (0-1 of frame diag)
    "closing_speed_high": 0.6,
    "forward_lean_hip_shoulder_gap": 15.0,  # degrees
    "stationary_speed_low": 0.05,
    "violence_score_threshold": 60,   # score at/above this = "Violence"

    # --- Single-person fallback rule thresholds ---
    # Slightly stricter than the two-person versions, since there's no
    # confirmed "close to another person" context to back them up.
    "single_person_wrist_speed_high": 2.0,
    "single_person_elbow_angle_change_high": 240.0,
    "single_person_score": 20,

    # --- Leg/kick movement ---
    "knee_angle_change_high": 200.0,   # degrees/sec
    "kick_score": 15,
}


def load_thresholds(config_path: str = DEFAULT_CONFIG_PATH, zone_name: Optional[str] = None) -> Dict[str, float]:
    """
    Loads thresholds from config/zones_p2.yaml. Falls back to
    DEFAULT_THRESHOLDS for anything not present in the file, so a missing
    or partial config never crashes the app.

    If zone_name is given and the config has a per-zone override section,
    those values take priority over the global defaults.
    """
    thresholds = dict(DEFAULT_THRESHOLDS)

    if not os.path.exists(config_path):
        return thresholds

    with open(config_path, "r") as f:
        data = yaml.safe_load(f) or {}

    global_overrides = data.get("global_thresholds", {})
    thresholds.update({k: v for k, v in global_overrides.items() if k in thresholds})

    if zone_name:
        zone_cfg = (data.get("zones", {}) or {}).get(zone_name, {})
        if zone_cfg.get("suppress_p2"):
            # Whole zone (e.g. a gym) opts out of P2 — caller should check this flag
            thresholds["_suppress_p2"] = True
        zone_overrides = zone_cfg.get("thresholds", {})
        thresholds.update({k: v for k, v in zone_overrides.items() if k in DEFAULT_THRESHOLDS})

    return thresholds


# ---------------------------------------------------------------------------
# Rule engine
# ---------------------------------------------------------------------------
@dataclass
class RuleResult:
    name: str
    triggered: bool
    score_delta: int
    reason: Optional[str] = None


@dataclass
class RuleEngineOutput:
    violence_score: int
    confidence: float
    decision: str  # "Violence" | "Non-Violence"
    reasons: List[str] = field(default_factory=list)
    rule_results: List[RuleResult] = field(default_factory=list)


RuleFn = Callable[[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]], RuleResult]
# Each rule receives: angles, motion, interaction, thresholds


def rule_fast_strike(angles, motion, interaction, t) -> RuleResult:
    """High wrist speed + rapid elbow angle change + people close together."""
    wrist_fast = motion.get("max_wrist_speed", 0) > t["wrist_speed_high"]
    elbow_change = max(
        motion.get("left_elbow_angle_change", 0),
        motion.get("right_elbow_angle_change", 0),
    )
    elbow_rapid = elbow_change > t["elbow_angle_change_high"]
    close = interaction.get("interpersonal_distance", 999) < t["close_interaction_distance"]

    if wrist_fast and elbow_rapid and close:
        return RuleResult("fast_strike", True, 30, "High wrist speed with rapid elbow movement at close range")
    return RuleResult("fast_strike", False, 0)


def rule_aggressive_lean(angles, motion, interaction, t) -> RuleResult:
    """Body leaning forward aggressively while arms move fast."""
    hip_angle = angles.get("hip_angle")
    shoulder_angle = angles.get("shoulder_angle")
    leaning = (
        hip_angle is not None
        and shoulder_angle is not None
        and abs(shoulder_angle - hip_angle) > t["forward_lean_hip_shoulder_gap"]
    )
    arms_moving = motion.get("max_wrist_speed", 0) > (t["wrist_speed_high"] * 0.6)

    if leaning and arms_moving:
        return RuleResult("aggressive_lean", True, 20, "Body leaning forward with aggressive arm movement")
    return RuleResult("aggressive_lean", False, 0)


def rule_closing_fast(angles, motion, interaction, t) -> RuleResult:
    """Two people rapidly closing distance — possible charge/tackle/attack."""
    closing = interaction.get("closing_speed", 0) > t["closing_speed_high"]
    if closing and interaction.get("num_people", 0) >= 2:
        return RuleResult("closing_fast", True, 15, "People closing distance rapidly")
    return RuleResult("closing_fast", False, 0)


def rule_stationary_calm(angles, motion, interaction, t) -> RuleResult:
    """Both people essentially still — strong signal of NON-violence.

    IMPORTANT: only counts as "calm" if the WRISTS are also still, not just
    the torso. A person can stand in one spot (low body_center_speed) while
    throwing fast punches (high wrist speed) — that's not calm, and this
    rule must not cancel out a real fast_strike detection in that case.
    """
    if interaction.get("num_people", 0) < 2:
        return RuleResult("stationary_calm", False, 0)

    body_speed = motion.get("body_center_speed", 999)
    wrist_speed = motion.get("max_wrist_speed", 999)

    if body_speed < t["stationary_speed_low"] and wrist_speed < t["stationary_speed_low"]:
        return RuleResult("stationary_calm", True, -20, "Both people stationary")
    return RuleResult("stationary_calm", False, 0)


def rule_single_person_aggression(angles, motion, interaction, t) -> RuleResult:
    """
    Fallback rule for when only ONE person is clearly tracked in the frame.

    Real footage very often only has one person's joints cleanly visible at
    any given instant — the other person may be partly off-frame, occluded
    by the first person during a strike, or too motion-blurred to track.
    Requiring 2 confirmed people (like fast_strike does) misses a large
    share of real violent moments in that situation.

    This rule looks for the same signature as fast_strike (fast wrist +
    rapid elbow angle change) but WITHOUT requiring a second tracked
    person. It only fires when fewer than 2 people are detected, so it
    never double-counts alongside the two-person rules. It uses stricter
    thresholds and a lower score than fast_strike, since there's no
    "close to another person" context confirming this is an interaction
    and not, say, energetic solo exercise.
    """
    num_people = interaction.get("num_people", 0)
    if num_people >= 2:
        return RuleResult("single_person_aggression", False, 0)

    wrist_fast = motion.get("max_wrist_speed", 0) > t["single_person_wrist_speed_high"]
    elbow_change = max(
        motion.get("left_elbow_angle_change", 0),
        motion.get("right_elbow_angle_change", 0),
    )
    elbow_rapid = elbow_change > t["single_person_elbow_angle_change_high"]

    if wrist_fast and elbow_rapid:
        return RuleResult(
            "single_person_aggression",
            True,
            t.get("single_person_score", 20),
            "Fast aggressive arm movement (second person not clearly tracked — possible occlusion/off-frame)",
        )
    return RuleResult("single_person_aggression", False, 0)


def rule_rapid_leg_movement(angles, motion, interaction, t) -> RuleResult:
    """
    Detects kicking-style motion via rapid knee angle change. Works
    regardless of how many people are visible, since a kick is identifiable
    from one person's leg motion alone. Complements the arm-focused rules
    above, which would otherwise miss kick-only attacks entirely.
    """
    knee_change = max(
        motion.get("left_knee_angle_change", 0),
        motion.get("right_knee_angle_change", 0),
    )
    if knee_change > t["knee_angle_change_high"]:
        return RuleResult(
            "rapid_leg_movement",
            True,
            t.get("kick_score", 15),
            "Rapid leg/knee movement suggesting a kick",
        )
    return RuleResult("rapid_leg_movement", False, 0)


DEFAULT_RULES: List[RuleFn] = [
    rule_fast_strike,
    rule_aggressive_lean,
    rule_closing_fast,
    rule_stationary_calm,
    rule_single_person_aggression,
    rule_rapid_leg_movement,
]


class ViolenceRuleEngine:
    """
    Runs every rule against one frame's features and produces a final
    Violence Score, confidence, and decision.
    """

    def __init__(
        self,
        thresholds: Optional[Dict[str, float]] = None,
        rules: Optional[List[RuleFn]] = None,
        config_path: str = DEFAULT_CONFIG_PATH,
        zone_name: Optional[str] = None,
    ) -> None:
        self.thresholds = thresholds or load_thresholds(config_path, zone_name)
        self.rules = rules or list(DEFAULT_RULES)

    def evaluate(
        self,
        angles: Dict[str, float],
        motion: Dict[str, float],
        interaction: Dict[str, float],
    ) -> RuleEngineOutput:
        if self.thresholds.get("_suppress_p2"):
            return RuleEngineOutput(violence_score=0, confidence=0.0, decision="Non-Violence",
                                     reasons=["P2 suppressed for this zone"])

        score = 0
        results: List[RuleResult] = []
        reasons: List[str] = []

        for rule in self.rules:
            result = rule(angles, motion, interaction, self.thresholds)
            results.append(result)
            if result.triggered:
                score += result.score_delta
                if result.reason:
                    reasons.append(result.reason)

        score = max(0, min(100, score))
        confidence = round(score / 100.0, 2)
        decision = "Violence" if score >= self.thresholds["violence_score_threshold"] else "Non-Violence"

        return RuleEngineOutput(
            violence_score=score,
            confidence=confidence,
            decision=decision,
            reasons=reasons,
            rule_results=results,
        )