"""
pipeline_orchestrator.py

Connects the three independent pathways (P1/P2/P3) to the Ensemble Engine
and the FPSS Engine, WITHOUT modifying violence_detector.py or the P1/P2/P3
pathway code itself.

This file is intentionally a thin adapter layer: it calls your EXISTING
ViolenceDetector methods (_run_p1, _run_p2, _run_p3 or whatever your real
analyze method is), converts their raw output into PathwayResult objects,
runs them through the ensemble, then through FPSS, and returns a final
alert-ready decision.

>>> YOU WILL NEED TO ADJUST THE MARKED SECTIONS BELOW <<<
I don't have visibility into the exact return shape of your _run_p1 /
_run_p2 / _run_p3 methods (only their line numbers/signatures from
`findstr`), so the adapter functions below are written generically with
clear comments on what to change. Everything else (ensemble call, FPSS
call, final result shape) is complete and doesn't need edits.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

from modules.ensemble_engine import (
    EnsembleEngine,
    PathwayResult,
    Prediction,
    build_ensemble_engine_from_config,
)
from modules.violence.fpss import FPSSEngineRegistry, FPSSFrameInput, FPSSConfig


@dataclass
class OrchestratorFrameResult:
    camera_id: str
    ensemble_prediction: str
    ensemble_confidence: float
    alert: bool
    suppressed: bool
    suppression_reason: str
    votes: dict
    raw: dict  # full debug payload (ensemble + fpss combined)


class PipelineOrchestrator:
    """
    One instance per running system (not per camera) — internally manages
    a per-camera FPSS engine via FPSSEngineRegistry.
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self.ensemble_engine = (
            build_ensemble_engine_from_config(self.config)
            if self.config else EnsembleEngine()
        )
        fpss_cfg = self._build_fpss_config(self.config)
        self.fpss_registry = FPSSEngineRegistry(config=fpss_cfg)

    def _build_fpss_config(self, config: dict) -> FPSSConfig:
        vd_cfg = config.get("violence_detection", {}) if config else {}
        fpss_cfg = vd_cfg.get("fpss", {})
        return FPSSConfig(
            required_consecutive_frames=int(fpss_cfg.get("required_consecutive_frames", 3)),
            min_confidence=float(fpss_cfg.get("min_confidence", 0.5)),
            min_pathway_agreement=int(fpss_cfg.get("min_pathway_agreement", 1)),
        )

    # ------------------------------------------------------------------ #
    # >>> ADJUST THIS SECTION <<<
    # Wrap whatever your real P1/P2/P3 outputs look like into PathwayResult.
    # Replace the body of each function below to match your actual
    # ViolenceDetector method signatures/return values.
    # ------------------------------------------------------------------ #

    def _to_pathway_result(self, name: str, raw_score: Optional[float],
                            threshold: float, voted: bool) -> PathwayResult:
        """
        Generic converter: raw_score >= threshold -> Violence.
        Use this if your _run_p1/_run_p2/_run_p3 methods already return a
        single float score (which matches what we saw for P1: `_run_p1`
        returns `-> float`).
        """
        if not voted or raw_score is None:
            return PathwayResult(name=name, prediction=Prediction.UNKNOWN,
                                  confidence=0.0, voted=False)
        prediction = Prediction.VIOLENCE if raw_score >= threshold else Prediction.NON_VIOLENCE
        return PathwayResult(name=name, prediction=prediction,
                              confidence=raw_score, voted=True,
                              raw_score=raw_score, threshold=threshold)

    # ------------------------------------------------------------------ #
    # Main entry point
    # ------------------------------------------------------------------ #

    def process_frame(
        self,
        camera_id: str,
        p1_score: Optional[float], p1_threshold: float, p1_voted: bool,
        p2_score: Optional[float], p2_threshold: float, p2_voted: bool,
        p3_score: Optional[float], p3_threshold: float, p3_voted: bool,
    ) -> OrchestratorFrameResult:
        """
        Call this once per analyzed frame/clip, after you've already run
        P1/P2/P3 (via your existing violence_detector.py code) and have
        their raw scores in hand. This function does NOT run inference —
        it only fuses already-computed scores.
        """
        p1_result = self._to_pathway_result("P1", p1_score, p1_threshold, p1_voted)
        p2_result = self._to_pathway_result("P2", p2_score, p2_threshold, p2_voted)
        p3_result = self._to_pathway_result("P3", p3_score, p3_threshold, p3_voted)

        ensemble_result = self.ensemble_engine.decide(p1_result, p2_result, p3_result)

        fpss_result = self.fpss_registry.evaluate(
            camera_id,
            FPSSFrameInput(
                ensemble_decision=ensemble_result.prediction,
                ensemble_confidence=ensemble_result.confidence,
                pathway_votes=ensemble_result.votes,
            ),
        )

        return OrchestratorFrameResult(
            camera_id=camera_id,
            ensemble_prediction=ensemble_result.prediction,
            ensemble_confidence=fpss_result.final_confidence,
            alert=fpss_result.alert,
            suppressed=fpss_result.suppressed,
            suppression_reason=fpss_result.suppression_reason,
            votes=ensemble_result.votes,
            raw={
                "ensemble": ensemble_result.to_json(),
                "fpss": fpss_result.to_json(),
            },
        )

    def reset_camera(self, camera_id: str) -> None:
        """Call after an alert has been handled, or on camera reconnect."""
        self.fpss_registry.reset(camera_id)


# --------------------------------------------------------------------------- #
# Example usage (manual smoke test)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    orchestrator = PipelineOrchestrator()

    # Simulates 3 consecutive frames where P1 is down (voted=False, matching
    # your current real situation), P2 not built yet (voted=False), and only
    # P3 is active and firing high-confidence Violence each frame.
    for i in range(3):
        result = orchestrator.process_frame(
            camera_id="cam_dfcc25d3",
            p1_score=None, p1_threshold=0.72, p1_voted=False,
            p2_score=None, p2_threshold=0.5, p2_voted=False,
            p3_score=0.98, p3_threshold=0.40, p3_voted=True,
        )
        print(f"Frame {i+1}: alert={result.alert}  suppressed={result.suppressed}  "
              f"reason={result.suppression_reason}  votes={result.votes}")