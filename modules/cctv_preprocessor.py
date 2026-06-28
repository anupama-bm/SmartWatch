"""CCTV preprocessing utilities for VPD inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import cv2
import numpy as np

from modules.lighting_detector import LightingAnalyser

class CCTVFeedError(RuntimeError):
    """Raised when CCTV feed health checks fail."""

    def __init__(self, message: str, metadata: Dict[str, float | str | bool]):
        super().__init__(message)
        self.metadata = metadata


@dataclass
class ProcessedBatch:
    """Container for processed CCTV frame batches.

    Attributes:
        frames: Preprocessed frame batch in BGR format.
        effective_fps: Effective FPS after interpolation or passthrough.
        health_flags: Feed-health diagnostics for observability.
        lighting_condition: Placeholder field set by later lighting analysis.
    """

    frames: np.ndarray
    effective_fps: float
    health_flags: Dict[str, bool] = field(default_factory=dict)
    lighting_condition: str = "UNKNOWN"


class CCTVPreprocessor:
    """Preprocesses frame batches for robust CCTV violence analysis."""

    def __init__(self, target_fps: float = 25.0, freeze_mse_threshold: float = 50.0):
        self.target_fps = target_fps
        self.freeze_mse_threshold = freeze_mse_threshold
        self._lighting = LightingAnalyser()

    def process(
        self,
        frames: np.ndarray,
        source_fps: float,
        source_res: Tuple[int, int],
    ) -> ProcessedBatch:
        """Preprocesses incoming frames before VPD pathways.

        Args:
            frames: Raw frame batch as [N, H, W, C] BGR numpy array.
            source_fps: Source camera FPS.
            source_res: Source resolution as (width, height).

        Returns:
            ProcessedBatch with transformed frames and feed-health flags.

        Raises:
            CCTVFeedError: If frozen frames or dropped feed conditions are detected.
        """
        if frames.size == 0:
            raise CCTVFeedError(
                "Empty CCTV batch",
                metadata={"reason": "empty_batch", "source_fps": float(source_fps)},
            )

        health_flags = self._health_check(frames, source_fps)
        working = self._denoise(frames)
        working = self._upscale_if_needed(working, source_res)

        effective_fps = float(source_fps)
        if source_fps > 0 and source_fps < 20.0:
            working = self._interpolate_to_target_fps(working, source_fps, self.target_fps)
            effective_fps = self.target_fps

        return ProcessedBatch(
            frames=working,
            effective_fps=effective_fps,
            health_flags=health_flags,
            lighting_condition=self._lighting.detect(working[-1]).value,
        )

    def _health_check(self, frames: np.ndarray, source_fps: float) -> Dict[str, bool]:
        """Runs frozen/drop health checks and raises on hard faults."""
        metadata: Dict[str, float | str | bool] = {"source_fps": float(source_fps)}
        if source_fps > 0 and (1.0 / source_fps) > 3.0:
            metadata["reason"] = "dropped_feed"
            metadata["frame_gap_secs"] = 1.0 / source_fps
            raise CCTVFeedError("Dropped CCTV feed detected", metadata=metadata)

        frozen = False
        if len(frames) > 1:
            for idx in range(1, len(frames)):
                diff = frames[idx].astype(np.float32) - frames[idx - 1].astype(np.float32)
                mse = float(np.mean(diff * diff))
                if mse < self.freeze_mse_threshold:
                    frozen = True
                    metadata["reason"] = "frozen_frame"
                    metadata["mse"] = mse
                    metadata["frame_index"] = float(idx)
                    raise CCTVFeedError("Frozen frame sequence detected", metadata=metadata)
        return {"frozen": frozen, "dropped_feed": False}

    def _denoise(self, frames: np.ndarray) -> np.ndarray:
        """Applies mild denoising for compression artifacts."""
        denoised = [
            cv2.fastNlMeansDenoisingColored(frame, None, 6, 6, 7, 21) for frame in frames
        ]
        return np.asarray(denoised, dtype=np.uint8)

    def _upscale_if_needed(self, frames: np.ndarray, source_res: Tuple[int, int]) -> np.ndarray:
        """Upscales to at least 480p height using bicubic interpolation."""
        _, source_h = source_res
        if source_h >= 480:
            return frames

        scale = 480.0 / max(float(source_h), 1.0)
        upscaled = []
        for frame in frames:
            height, width = frame.shape[:2]
            new_w = max(1, int(round(width * scale)))
            upscaled.append(
                cv2.resize(frame, (new_w, 480), interpolation=cv2.INTER_CUBIC)
            )
        return np.asarray(upscaled, dtype=np.uint8)

    def _interpolate_to_target_fps(
        self,
        frames: np.ndarray,
        source_fps: float,
        target_fps: float,
    ) -> np.ndarray:
        """Interpolates frame sequence with optical flow to target FPS."""
        if len(frames) < 2 or source_fps <= 0:
            return frames

        factor = max(1.0, target_fps / source_fps)
        expanded: list[np.ndarray] = []
        inserts_per_pair = max(0, int(round(factor)) - 1)

        for i in range(len(frames) - 1):
            a = frames[i]
            b = frames[i + 1]
            expanded.append(a)
            if inserts_per_pair > 0:
                expanded.extend(self._interpolate_pair(a, b, inserts_per_pair))
        expanded.append(frames[-1])
        return np.asarray(expanded, dtype=np.uint8)

    def _interpolate_pair(
        self, frame_a: np.ndarray, frame_b: np.ndarray, count: int
    ) -> list[np.ndarray]:
        """Generates in-between frames using optical flow warping."""
        if count <= 0:
            return []

        gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            gray_a,
            gray_b,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        h, w = gray_a.shape
        grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
        out: list[np.ndarray] = []

        for i in range(1, count + 1):
            alpha = i / float(count + 1)
            map_x = (grid_x + flow[..., 0] * alpha).astype(np.float32)
            map_y = (grid_y + flow[..., 1] * alpha).astype(np.float32)
            warped = cv2.remap(
                frame_a, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
            )
            blended = cv2.addWeighted(warped, 1.0 - alpha, frame_b, alpha, 0.0)
            out.append(blended)
        return out
