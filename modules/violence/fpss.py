from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Tuple, Optional
import logging

logger = logging.getLogger("smartwatch.fpss")


# --------------------------------------------------------------------------- #
# EXISTING CODE (unchanged) - kept for backward compatibility with any
# code that already imports FPSSGate / FPSSResult.
# --------------------------------------------------------------------------- #

@dataclass
class FPSSResult:
    final_decision: str
    final_confidence: float
    suppressed: bool


class FPSSGate:
    def __init__(self, window_size: int = 3, required_votes: int = 2) -> None:
        self.window_size = window_size
        self.required_votes = required_votes
        self._history: Deque[Tuple[str, float]] = deque(maxlen=window_size)

    def check(self, decision: str, confidence: float) -> FPSSResult:
        self._history.append((decision, confidence))
        violence_votes = sum(1 for d, _ in self._history if d == "Violence")
        if decision == "Violence" and violence_votes < self.required_votes:
            return FPSSResult(final_decision="Non-Violence", final_confidence=confidence, suppressed=True)
        if violence_votes >= self.required_votes:
            violent_confidences = [c for d, c in self._history if d == "Violence"]
            avg_conf = round(sum(violent_confidences) / len(violent_confidences), 2)
            return FPSSResult(final_decision="Violence", final_confidence=avg_conf, suppressed=False)
        return FPSSResult(final_decision="Non-Violence", final_confidence=confidence, suppressed=False)

    def reset(self) -> None:
        self._history.clear()


# --------------------------------------------------------------------------- #
# NEW CODE - Full False Positive Suppression System (Phase 2)
#
# FPSSGate above answers "have N-of-last-window frames voted Violence?".
# FPSSEngine below is stricter and adds what FPSSGate does not cover:
#   1. Temporal consistency check       (inherited concept, stricter version)
#   2. Confidence filtering             (ignore low-confidence frames entirely)
#   3. Consecutive frame validation     (must be back-to-back, not "N of window")
#   4. Multi-pathway agreement checks   (per-frame: how many of P1/P2/P3 agree)
#   5. Alert suppression                (explicit suppression reason returned)
#
# This is per-camera state. Create one FPSSEngine instance per camera_id.
# --------------------------------------------------------------------------- #

class SuppressionReason(str, Enum):
    NONE = "none"                                # not suppressed, alert stands
    LOW_CONFIDENCE = "low_confidence"             # below min_confidence, frame ignored
    INSUFFICIENT_CONSECUTIVE = "insufficient_consecutive_frames"
    INSUFFICIENT_PATHWAY_AGREEMENT = "insufficient_pathway_agreement"


@dataclass
class FPSSConfig:
    """Configurable thresholds for the FPSS engine."""
    required_consecutive_frames: int = 3   # e.g. "violence must persist for 3 frames"
    min_confidence: float = 0.5            # frames below this confidence are ignored entirely
    min_pathway_agreement: int = 1         # how many of P1/P2/P3 must agree "Violence" for
                                            # a frame to count as a violence vote. 1 = any
                                            # single pathway is enough (matches ensemble's
                                            # own weighted decision already doing fusion).
                                            # Set to 2 for stricter cross-pathway confirmation.


@dataclass
class FPSSFrameInput:
    """
    What the FPSS engine needs per frame/prediction cycle.

    ensemble_decision / ensemble_confidence: output of EnsembleEngine.decide()
    pathway_votes: raw per-pathway votes for this frame, used only for the
        multi-pathway agreement check. Example:
            {"P1": "Violence", "P2": "Violence", "P3": "Non-Violence"}
    """
    ensemble_decision: str
    ensemble_confidence: float
    pathway_votes: dict[str, str] = field(default_factory=dict)


@dataclass
class FPSSEngineResult:
    final_decision: str
    final_confidence: float
    alert: bool                       # True only when an alert should actually fire
    suppressed: bool
    suppression_reason: str
    consecutive_violence_frames: int  # current streak length, for debugging/UI

    def to_json(self) -> dict:
        return {
            "final_decision": self.final_decision,
            "final_confidence": round(self.final_confidence, 4),
            "alert": self.alert,
            "suppressed": self.suppressed,
            "suppression_reason": self.suppression_reason,
            "consecutive_violence_frames": self.consecutive_violence_frames,
        }


class FPSSEngine:
    """
    Stateful, per-camera false-positive suppression engine.

    Usage:
        engine = FPSSEngine(camera_id="cam_dfcc25d3", config=FPSSConfig())
        result = engine.evaluate(FPSSFrameInput(
            ensemble_decision="Violence",
            ensemble_confidence=0.91,
            pathway_votes={"P1": "Violence", "P2": "Violence", "P3": "Non-Violence"},
        ))
        if result.alert:
            ... trigger evidence_manager / incident_manager ...
    """

    def __init__(self, camera_id: str, config: Optional[FPSSConfig] = None):
        self.camera_id = camera_id
        self.config = config or FPSSConfig()
        self._consecutive_violence_frames = 0
        self._confidence_history: Deque[float] = deque(maxlen=self.config.required_consecutive_frames)

    def reset(self) -> None:
        """Clear all streak state (e.g. after an alert fires, or camera reconnects)."""
        self._consecutive_violence_frames = 0
        self._confidence_history.clear()

    def _pathway_agreement_count(self, pathway_votes: dict[str, str]) -> int:
        return sum(1 for v in pathway_votes.values() if v == "Violence")

    def evaluate(self, frame: FPSSFrameInput) -> FPSSEngineResult:
        cfg = self.config

        # --- 1. Confidence filtering ---
        # A low-confidence frame is treated as if it never happened: it does not
        # break an existing streak, but it also doesn't extend one. This avoids
        # a single uncertain frame either falsely resetting a real streak or
        # falsely padding a weak one.
        if frame.ensemble_confidence < cfg.min_confidence:
            logger.debug(
                "[%s] Frame ignored: confidence %.3f below min_confidence %.3f",
                self.camera_id, frame.ensemble_confidence, cfg.min_confidence,
            )
            return FPSSEngineResult(
                final_decision="Non-Violence",
                final_confidence=frame.ensemble_confidence,
                alert=False,
                suppressed=True,
                suppression_reason=SuppressionReason.LOW_CONFIDENCE.value,
                consecutive_violence_frames=self._consecutive_violence_frames,
            )

        # Non-violence frame (post confidence-filter): reset the streak.
        if frame.ensemble_decision != "Violence":
            self.reset()
            return FPSSEngineResult(
                final_decision="Non-Violence",
                final_confidence=frame.ensemble_confidence,
                alert=False,
                suppressed=False,
                suppression_reason=SuppressionReason.NONE.value,
                consecutive_violence_frames=0,
            )

        # --- 4. Multi-pathway agreement check ---
        # Only relevant if pathway_votes was actually supplied for this frame.
        if frame.pathway_votes:
            agreement = self._pathway_agreement_count(frame.pathway_votes)
            if agreement < cfg.min_pathway_agreement:
                logger.debug(
                    "[%s] Violence frame ignored: only %d/%d pathways agreed (need %d)",
                    self.camera_id, agreement, len(frame.pathway_votes), cfg.min_pathway_agreement,
                )
                # Does not break the streak (treated as noise), but does not extend it either.
                return FPSSEngineResult(
                    final_decision="Non-Violence",
                    final_confidence=frame.ensemble_confidence,
                    alert=False,
                    suppressed=True,
                    suppression_reason=SuppressionReason.INSUFFICIENT_PATHWAY_AGREEMENT.value,
                    consecutive_violence_frames=self._consecutive_violence_frames,
                )

        # --- 3. Consecutive frame validation ---
        # This frame is a valid, sufficiently-confident, sufficiently-agreed
        # Violence vote. Extend the streak.
        self._consecutive_violence_frames += 1
        self._confidence_history.append(frame.ensemble_confidence)

        if self._consecutive_violence_frames < cfg.required_consecutive_frames:
            return FPSSEngineResult(
                final_decision="Violence",
                final_confidence=frame.ensemble_confidence,
                alert=False,
                suppressed=True,
                suppression_reason=SuppressionReason.INSUFFICIENT_CONSECUTIVE.value,
                consecutive_violence_frames=self._consecutive_violence_frames,
            )

        # --- Streak requirement met: fire the alert ---
        avg_conf = round(sum(self._confidence_history) / len(self._confidence_history), 4)
        logger.info(
            "[%s] ALERT: %d consecutive Violence frames, avg confidence %.3f",
            self.camera_id, self._consecutive_violence_frames, avg_conf,
        )
        return FPSSEngineResult(
            final_decision="Violence",
            final_confidence=avg_conf,
            alert=True,
            suppressed=False,
            suppression_reason=SuppressionReason.NONE.value,
            consecutive_violence_frames=self._consecutive_violence_frames,
        )


class FPSSEngineRegistry:
    """
    Convenience manager for multiple cameras, so calling code doesn't have to
    manually track one FPSSEngine instance per camera_id.
    """

    def __init__(self, config: Optional[FPSSConfig] = None):
        self._config = config or FPSSConfig()
        self._engines: dict[str, FPSSEngine] = {}

    def get(self, camera_id: str) -> FPSSEngine:
        if camera_id not in self._engines:
            self._engines[camera_id] = FPSSEngine(camera_id=camera_id, config=self._config)
        return self._engines[camera_id]

    def evaluate(self, camera_id: str, frame: FPSSFrameInput) -> FPSSEngineResult:
        return self.get(camera_id).evaluate(frame)

    def reset(self, camera_id: str) -> None:
        if camera_id in self._engines:
            self._engines[camera_id].reset()


# --------------------------------------------------------------------------- #
# Example / manual smoke test (matches the examples in the spec)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Case 1: V, NV, V -> should NOT alert (streak breaks) ===")
    engine1 = FPSSEngine(camera_id="cam_test_1", config=FPSSConfig(required_consecutive_frames=3))
    for decision in ["Violence", "Non-Violence", "Violence"]:
        r = engine1.evaluate(FPSSFrameInput(ensemble_decision=decision, ensemble_confidence=0.9))
        print(f"  frame={decision:12s} -> {r.to_json()}")
    print()

    print("=== Case 2: V, V, V -> should alert on 3rd frame ===")
    engine2 = FPSSEngine(camera_id="cam_test_2", config=FPSSConfig(required_consecutive_frames=3))
    for decision in ["Violence", "Violence", "Violence"]:
        r = engine2.evaluate(FPSSFrameInput(ensemble_decision=decision, ensemble_confidence=0.9))
        print(f"  frame={decision:12s} -> {r.to_json()}")
    print()

    print("=== Case 3: low confidence Violence frames never accumulate ===")
    engine3 = FPSSEngine(camera_id="cam_test_3", config=FPSSConfig(required_consecutive_frames=3, min_confidence=0.6))
    for conf in [0.4, 0.9, 0.9, 0.9]:
        r = engine3.evaluate(FPSSFrameInput(ensemble_decision="Violence", ensemble_confidence=conf))
        print(f"  conf={conf:.2f} -> {r.to_json()}")