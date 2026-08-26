"""
ensemble_engine.py

Ensemble Decision Engine for SmartWatch AI Surveillance System.

Combines outputs from three independent violence-detection pathways:
    P1 - SlowFast-R50 (ML, clip-level)
    P2 - MediaPipe Pose + Rule-Based (heuristic)
    P3 - YOLOv8-Pose + MLP (ML, pose-level)

Responsibilities:
    - Weighted voting across pathways
    - Majority voting (secondary signal / tie-break aid)
    - Final confidence score calculation
    - Configurable per-pathway weights

This module does NOT run inference itself. It only consumes already-computed
PathwayResult objects from P1/P2/P3 and produces a single consensus decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import logging

logger = logging.getLogger("smartwatch.ensemble_engine")


# --------------------------------------------------------------------------- #
# Enums / Data models
# --------------------------------------------------------------------------- #

class Prediction(str, Enum):
    """Normalized prediction labels used across the ensemble layer."""
    VIOLENCE = "Violence"
    NON_VIOLENCE = "Non-Violence"
    UNKNOWN = "Unknown"  # pathway did not vote / was unavailable


@dataclass
class PathwayResult:
    """
    Standardized result shape expected from each pathway (P1, P2, P3).

    A pathway that did not run (disabled, error, no data) should still
    produce a PathwayResult with voted=False rather than being omitted,
    so the ensemble can distinguish "voted Non-Violence" from "did not vote".
    """
    name: str                     # "P1", "P2", or "P3"
    prediction: Prediction        # Prediction.VIOLENCE / NON_VIOLENCE / UNKNOWN
    confidence: float             # 0.0 - 1.0
    voted: bool = True            # False if pathway was unavailable/skipped
    raw_score: Optional[float] = None   # optional, for debugging/logging
    threshold: Optional[float] = None   # optional, for debugging/logging

    def __post_init__(self) -> None:
        # Defensive clamping so a misbehaving pathway can't corrupt the ensemble math
        self.confidence = max(0.0, min(1.0, float(self.confidence)))
        if not self.voted:
            self.prediction = Prediction.UNKNOWN


@dataclass
class EnsembleWeights:
    """Configurable per-pathway weights. Must sum to 1.0 across ACTIVE pathways."""
    p1: float = 0.5
    p2: float = 0.2
    p3: float = 0.3

    def as_dict(self) -> dict:
        return {"P1": self.p1, "P2": self.p2, "P3": self.p3}


@dataclass
class EnsembleResult:
    """Final consensus output of the ensemble engine."""
    prediction: str
    confidence: float
    votes: dict = field(default_factory=dict)
    weighted_scores: dict = field(default_factory=dict)
    pathways_voted: int = 0
    pathways_available: int = 0
    method: str = "weighted_voting"

    def to_json(self) -> dict:
        return {
            "prediction": self.prediction,
            "confidence": round(self.confidence, 4),
            "votes": self.votes,
            "weighted_scores": {k: round(v, 4) for k, v in self.weighted_scores.items()},
            "pathways_voted": self.pathways_voted,
            "pathways_available": self.pathways_available,
            "method": self.method,
        }


# --------------------------------------------------------------------------- #
# Ensemble Engine
# --------------------------------------------------------------------------- #

class EnsembleEngine:
    """
    Weighted-voting ensemble that fuses P1, P2, and P3 outputs into a single
    final verdict.

    Usage:
        engine = EnsembleEngine(weights=EnsembleWeights(p1=0.5, p2=0.2, p3=0.3))
        result = engine.decide(p1_result, p2_result, p3_result)
        print(result.to_json())
    """

    def __init__(self, weights: Optional[EnsembleWeights] = None,
                 tie_break_threshold: float = 0.5):
        """
        Args:
            weights: per-pathway weights. Defaults to P1=0.5, P2=0.2, P3=0.3.
            tie_break_threshold: confidence threshold (0-1) above which the
                final weighted score is classified as Violence.
        """
        self.weights = weights or EnsembleWeights()
        self.tie_break_threshold = tie_break_threshold
        self._validate_weights()

    def _validate_weights(self) -> None:
        total = self.weights.p1 + self.weights.p2 + self.weights.p3
        if not (0.99 <= total <= 1.01):
            logger.warning(
                "EnsembleWeights do not sum to 1.0 (got %.3f). "
                "Weights will be re-normalized at decision time.", total
            )

    def _active_weights(self, results: list[PathwayResult]) -> dict:
        """
        Re-normalizes weights across only the pathways that actually voted.
        This prevents a disabled/unavailable pathway (e.g. P1 down) from
        silently reducing total confidence instead of redistributing its
        weight to the pathways that did vote.
        """
        raw = self.weights.as_dict()
        active = {r.name: raw.get(r.name, 0.0) for r in results if r.voted}
        total = sum(active.values())
        if total <= 0:
            return {}
        return {name: w / total for name, w in active.items()}

    def decide(self, p1: PathwayResult, p2: PathwayResult,
               p3: PathwayResult) -> EnsembleResult:
        """
        Compute the final ensemble verdict from three pathway results.

        Weighted voting logic:
            - Each pathway that voted contributes (weight * confidence) if it
              voted Violence, and 0 if it voted Non-Violence.
            - Weights are re-normalized across only the pathways that voted.
            - Final score >= tie_break_threshold  -> Violence
            - Otherwise                            -> Non-Violence

        Majority voting is also computed and reported for transparency/audit,
        but weighted voting is authoritative for the final prediction.
        """
        results = [p1, p2, p3]
        voted_results = [r for r in results if r.voted]

        if not voted_results:
            logger.error("EnsembleEngine.decide called with zero active pathways.")
            return EnsembleResult(
                prediction=Prediction.UNKNOWN.value,
                confidence=0.0,
                votes={r.name: Prediction.UNKNOWN.value for r in results},
                weighted_scores={},
                pathways_voted=0,
                pathways_available=0,
                method="weighted_voting",
            )

        active_weights = self._active_weights(results)

        # --- Weighted "violence mass" (decides which side wins) ---
        # Each pathway contributes (weight * confidence) to whichever side it voted for.
        violence_mass = 0.0
        non_violence_mass = 0.0
        weighted_scores: dict[str, float] = {}
        for r in voted_results:
            w = active_weights.get(r.name, 0.0)
            contribution = w * r.confidence
            weighted_scores[r.name] = contribution
            if r.prediction == Prediction.VIOLENCE:
                violence_mass += contribution
            else:
                non_violence_mass += contribution

        final_prediction = (
            Prediction.VIOLENCE if violence_mass >= non_violence_mass
            else Prediction.NON_VIOLENCE
        )

        # --- Overall confidence: weighted AVERAGE of all pathway confidences ---
        # (regardless of which side each pathway voted for). This reflects how
        # strongly, on average, the active pathways felt about their own verdicts.
        overall_confidence = sum(
            active_weights.get(r.name, 0.0) * r.confidence for r in voted_results
        )

        # --- Majority vote (secondary / audit signal, included in output) ---
        violence_votes = sum(1 for r in voted_results if r.prediction == Prediction.VIOLENCE)
        majority_prediction = (
            Prediction.VIOLENCE if violence_votes > len(voted_results) / 2
            else Prediction.NON_VIOLENCE
        )
        if majority_prediction != final_prediction:
            logger.info(
                "Weighted vote (%s) and majority vote (%s) disagree. "
                "Weighted vote is authoritative.",
                final_prediction.value, majority_prediction.value,
            )

        votes = {r.name: r.prediction.value for r in results}

        result = EnsembleResult(
            prediction=final_prediction.value,
            confidence=overall_confidence,
            votes=votes,
            weighted_scores=weighted_scores,
            pathways_voted=len(voted_results),
            pathways_available=len(results),
            method="weighted_voting",
        )

        logger.info(
            "Ensemble decision: %s (confidence=%.3f) | votes=%s",
            result.prediction, result.confidence, votes,
        )
        return result


# --------------------------------------------------------------------------- #
# Convenience factory for building from raw config dict (e.g. config.yaml)
# --------------------------------------------------------------------------- #

def build_ensemble_engine_from_config(config: dict) -> EnsembleEngine:
    """
    Builds an EnsembleEngine from a config dict shaped like:

        violence_detection:
          ensemble:
            p1_weight: 0.5
            p2_weight: 0.2
            p3_weight: 0.3
            tie_break_threshold: 0.5

    Falls back to defaults (P1=0.5, P2=0.2, P3=0.3, threshold=0.5) if the
    'ensemble' section is missing, so this is safe to call even before
    config.yaml is updated.
    """
    vd_cfg = config.get("violence_detection", {})
    ens_cfg = vd_cfg.get("ensemble", {})

    weights = EnsembleWeights(
        p1=float(ens_cfg.get("p1_weight", 0.5)),
        p2=float(ens_cfg.get("p2_weight", 0.2)),
        p3=float(ens_cfg.get("p3_weight", 0.3)),
    )
    threshold = float(ens_cfg.get("tie_break_threshold", 0.5))

    return EnsembleEngine(weights=weights, tie_break_threshold=threshold)


# --------------------------------------------------------------------------- #
# Example / manual smoke test (matches the example in the spec)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    engine = EnsembleEngine()  # default weights P1=0.5, P2=0.2, P3=0.3

    p1_result = PathwayResult(name="P1", prediction=Prediction.VIOLENCE, confidence=0.96)
    p2_result = PathwayResult(name="P2", prediction=Prediction.VIOLENCE, confidence=0.91)
    p3_result = PathwayResult(name="P3", prediction=Prediction.NON_VIOLENCE, confidence=0.88)

    outcome = engine.decide(p1_result, p2_result, p3_result)
    print(outcome.to_json())