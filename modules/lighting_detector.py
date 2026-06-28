"""Lighting condition analysis for CCTV frames."""

from __future__ import annotations

from enum import Enum

import numpy as np


class LightingCondition(str, Enum):
    """Enumerates detected scene lighting conditions."""

    NORMAL = "NORMAL"
    IR_NIGHT = "IR_NIGHT"
    SODIUM = "SODIUM"
    UNKNOWN = "UNKNOWN"


class LightingAnalyser:
    """Detects lighting artifacts that impact model confidence."""

    def detect_ir_mode(self, frame: np.ndarray) -> bool:
        """Detects IR mode from low channel variance spread.

        Args:
            frame: Input BGR frame.

        Returns:
            True when all channel standard deviations are tightly clustered.
        """
        channel_stds = frame.astype(np.float32).std(axis=(0, 1))
        return bool(np.max(channel_stds) - np.min(channel_stds) < 8.0)

    def detect_sodium_tint(self, frame: np.ndarray) -> bool:
        """Detects sodium-vapor orange/yellow dominance.

        Args:
            frame: Input BGR frame.

        Returns:
            True when red channel mean dominates blue channel mean.
        """
        b_mean = float(np.mean(frame[:, :, 0])) + 1e-6
        r_mean = float(np.mean(frame[:, :, 2]))
        return bool(r_mean > 1.4 * b_mean)

    def detect(self, frame: np.ndarray) -> LightingCondition:
        """Returns aggregate lighting condition label."""
        if frame.size == 0:
            return LightingCondition.UNKNOWN
        if self.detect_ir_mode(frame):
            return LightingCondition.IR_NIGHT
        if self.detect_sodium_tint(frame):
            return LightingCondition.SODIUM
        return LightingCondition.NORMAL
