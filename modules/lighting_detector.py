"""
modules/lighting_detector.py — Lighting condition detection for CCTV feeds.

Detects IR night-vision mode, sodium-vapour tinting, and normal lighting
so downstream pathways (especially P2 MediaPipe pose) can apply appropriate
confidence penalties.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import cv2
import numpy as np


class LightingCondition(enum.Enum):
    """Enumeration of detectable CCTV lighting conditions."""

    NORMAL = "normal"
    IR_NIGHT = "ir_night"       # Near-IR camera: almost greyscale
    SODIUM = "sodium"           # Sodium-vapour lamp: orange/yellow tint
    UNKNOWN = "unknown"         # Cannot determine (e.g. blank / corrupt frame)


@dataclass(frozen=True)
class LightingResult:
    """Result returned by LightingAnalyser.analyse().

    Attributes:
        condition: The detected lighting condition.
        ir_confidence: 0–1 confidence that frame is IR-mode.
        sodium_confidence: 0–1 confidence that frame has sodium tint.
        mean_rgb: Tuple of (R, G, B) channel means for diagnostics.
    """

    condition: LightingCondition
    ir_confidence: float
    sodium_confidence: float
    mean_rgb: tuple[float, float, float]


class LightingAnalyser:
    """Analyses a single video frame to classify the lighting condition.

    Detection logic
    ---------------
    IR mode   : all three per-channel standard deviations are below
                ``ir_channel_std_threshold`` (default 8.0).  An IR camera
                outputs near-greyscale frames even when colour processing
                is enabled.

    Sodium    : red-channel mean exceeds ``sodium_r_b_ratio`` × blue-channel
                mean (default 1.4).  Sodium-vapour and high-pressure sodium
                lamps produce a strong orange/yellow bias.

    Both conditions are evaluated independently; IR takes priority when both
    fire (an IR camera will sometimes also look "orange").

    Args:
        ir_channel_std_threshold: Per-channel std below which IR is declared.
        sodium_r_b_ratio: R/B mean ratio above which sodium is declared.
    """

    def __init__(
        self,
        ir_channel_std_threshold: float = 8.0,
        sodium_r_b_ratio: float = 1.4,
    ) -> None:
        self._ir_thresh = ir_channel_std_threshold
        self._sodium_ratio = sodium_r_b_ratio

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_ir_mode(self, frame: np.ndarray) -> bool:
        """Return True if *frame* appears to be from an IR camera.

        Args:
            frame: BGR uint8 numpy array (H, W, 3).

        Returns:
            True when all channel standard deviations are below the threshold.
        """
        if not self._is_valid(frame):
            return False
        b, g, r = cv2.split(frame.astype(np.float32))
        return (
            float(r.std()) < self._ir_thresh
            and float(g.std()) < self._ir_thresh
            and float(b.std()) < self._ir_thresh
        )

    def detect_sodium_tint(self, frame: np.ndarray) -> bool:
        """Return True if *frame* has a sodium-vapour orange/yellow tint.

        Args:
            frame: BGR uint8 numpy array (H, W, 3).

        Returns:
            True when R channel mean > ``sodium_r_b_ratio`` × B channel mean.
        """
        if not self._is_valid(frame):
            return False
        b_mean = float(frame[:, :, 0].mean())  # OpenCV: BGR
        r_mean = float(frame[:, :, 2].mean())
        if b_mean < 1.0:
            return False  # avoid division by zero on black frames
        return r_mean > self._sodium_ratio * b_mean

    def analyse(self, frame: np.ndarray) -> LightingResult:
        """Classify the lighting condition of a single frame.

        Args:
            frame: BGR uint8 numpy array (H, W, 3).

        Returns:
            LightingResult with condition, confidence scores, and channel means.
        """
        if not self._is_valid(frame):
            return LightingResult(
                condition=LightingCondition.UNKNOWN,
                ir_confidence=0.0,
                sodium_confidence=0.0,
                mean_rgb=(0.0, 0.0, 0.0),
            )

        f = frame.astype(np.float32)
        b_ch, g_ch, r_ch = cv2.split(f)

        r_mean = float(r_ch.mean())
        g_mean = float(g_ch.mean())
        b_mean = float(b_ch.mean())

        r_std = float(r_ch.std())
        g_std = float(g_ch.std())
        b_std = float(b_ch.std())

        # IR confidence: how far below threshold the worst channel is
        worst_std = max(r_std, g_std, b_std)
        ir_conf = max(0.0, min(1.0, 1.0 - worst_std / max(self._ir_thresh, 1e-6)))

        # Sodium confidence: how far above ratio R/B is
        ratio = r_mean / max(b_mean, 1e-6)
        sodium_conf = max(0.0, min(1.0, (ratio - 1.0) / max(self._sodium_ratio - 1.0, 1e-6) - 1.0 + 1.0))
        # Simpler linear scale: 0 at ratio=1, 1 at ratio=sodium_ratio*1.5
        sodium_conf = max(0.0, min(1.0, (ratio - 1.0) / max(self._sodium_ratio * 0.5, 0.1)))

        is_ir = self.detect_ir_mode(frame)
        is_sodium = self.detect_sodium_tint(frame)

        if is_ir:
            condition = LightingCondition.IR_NIGHT
        elif is_sodium:
            condition = LightingCondition.SODIUM
        else:
            condition = LightingCondition.NORMAL

        return LightingResult(
            condition=condition,
            ir_confidence=ir_conf,
            sodium_confidence=sodium_conf,
            mean_rgb=(r_mean, g_mean, b_mean),
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_valid(frame: np.ndarray) -> bool:
        return (
            isinstance(frame, np.ndarray)
            and frame.ndim == 3
            and frame.shape[2] == 3
            and frame.size > 0
        )