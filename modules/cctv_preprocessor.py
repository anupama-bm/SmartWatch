"""
modules/cctv_preprocessor.py — CCTV-specific pre-processing pipeline for VPD-1.4.

Every clip entering the violence-detection ensemble is normalised here before
reaching P1/P2/P3:

  1. **Feed-health check** — detect frozen frames and dropped feeds early.
  2. **Frame interpolation** — optical-flow-based frame insertion to reach 25 fps.
  3. **Denoising** — fastNlMeansDenoisingColored to remove H.264 block noise.
  4. **Upscaling** — bicubic resize to 480p minimum for small-resolution feeds.
  5. **Lighting detection** — classify IR / sodium / normal per batch.

The public entry point is::

    preprocessor = CCTVPreprocessor(config)
    batch: ProcessedBatch = preprocessor.process(frames, source_fps, source_res)

A per-frame helper ``process_frame()`` is also exposed for the live streaming
path used by main.py's ViolenceDetector.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from modules.lighting_detector import LightingAnalyser, LightingCondition

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CCTVFeedError(Exception):
    """Raised when the incoming feed has an unrecoverable health issue.

    Attributes:
        reason: Human-readable description of the fault.
        metadata: Dict with diagnostic values (camera_id, frame_index, …).
    """

    def __init__(self, reason: str, metadata: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.metadata = metadata or {}


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class HealthFlags:
    """Feed-health diagnostics populated during pre-processing.

    Attributes:
        frozen_frame_detected: True if consecutive frames were near-identical.
        dropped_feed_detected: True if the frame gap exceeded the threshold.
        frozen_frame_indices: Frame indices where freeze was detected.
        mean_mse: Mean MSE across consecutive frame pairs.
    """

    frozen_frame_detected: bool = False
    dropped_feed_detected: bool = False
    frozen_frame_indices: list[int] = field(default_factory=list)
    mean_mse: float = 0.0


@dataclass
class ProcessedBatch:
    """Output of CCTVPreprocessor.process().

    Attributes:
        frames: Pre-processed frames as uint8 BGR numpy array (N, H, W, 3).
        effective_fps: FPS of the output frame sequence (always ≥ target_fps).
        health_flags: Feed-health diagnostic information.
        lighting_condition: Dominant lighting condition across the batch.
    """

    frames: np.ndarray            # shape (N, H, W, 3), dtype uint8
    effective_fps: float
    health_flags: HealthFlags
    lighting_condition: LightingCondition


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class CCTVPreprocessor:
    """Pre-processing pipeline for raw CCTV frame batches.

    Reads all thresholds from the ``cctv_preprocessor`` section of the
    application config dict, with hard-coded safe defaults so it works
    even if the section is absent.

    Args:
        config: Full application config dict (from core.config.get_config()).
    """

    # Defaults (also documented in .env.example)
    _DEFAULT_TARGET_FPS: float = 25.0
    _DEFAULT_MIN_HEIGHT: int = 480
    _DEFAULT_DENOISE_H: int = 6
    _DEFAULT_FROZEN_MSE_THRESHOLD: float = 50.0
    _DEFAULT_DROP_GAP_SECS: float = 3.0
    _DEFAULT_RAISE_ON_FEED_ERROR: bool = False  # log warning; don't crash by default

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = (config or {}).get("cctv_preprocessor", {})

        self.target_fps: float = float(cfg.get("target_fps", self._DEFAULT_TARGET_FPS))
        self.min_height: int = int(cfg.get("min_height_px", self._DEFAULT_MIN_HEIGHT))
        self.denoise_h: int = int(cfg.get("denoise_h", self._DEFAULT_DENOISE_H))
        self.frozen_mse_threshold: float = float(
            cfg.get("frozen_mse_threshold", self._DEFAULT_FROZEN_MSE_THRESHOLD)
        )
        self.drop_gap_secs: float = float(
            cfg.get("drop_gap_secs", self._DEFAULT_DROP_GAP_SECS)
        )
        self.raise_on_feed_error: bool = bool(
            cfg.get("raise_on_feed_error", self._DEFAULT_RAISE_ON_FEED_ERROR)
        )

        self._lighting_analyser = LightingAnalyser()
        logger.info(
            "CCTVPreprocessor ready: target_fps=%.1f, min_height=%dpx, denoise_h=%d",
            self.target_fps,
            self.min_height,
            self.denoise_h,
        )

    # ------------------------------------------------------------------
    # Public API — batch
    # ------------------------------------------------------------------

    def process(
        self,
        frames: np.ndarray,
        source_fps: float,
        source_res: tuple[int, int] | None = None,
        camera_id: str = "unknown",
    ) -> ProcessedBatch:
        """Pre-process a batch of raw CCTV frames.

        Args:
            frames: Raw uint8 BGR frames, shape (N, H, W, 3).
            source_fps: Frames-per-second of the raw clip.
            source_res: Original resolution (W, H) — inferred from frames if None.
            camera_id: Camera identifier for logging / error metadata.

        Returns:
            ProcessedBatch with pre-processed frames and diagnostic metadata.

        Raises:
            CCTVFeedError: If a health fault is detected and raise_on_feed_error
                is True in config.
            ValueError: If frames array has an unexpected shape.
        """
        if frames.ndim != 4 or frames.shape[3] != 3:
            raise ValueError(
                f"Expected frames shape (N, H, W, 3), got {frames.shape}"
            )

        frames = frames.copy().astype(np.uint8)

        # 1. Feed-health check
        health = self._check_feed_health(frames, source_fps, camera_id)

        # 2. Frame interpolation (only if source is below target fps)
        if source_fps < self.target_fps:
            frames = self._interpolate_frames(frames, source_fps)
            effective_fps = self.target_fps
        else:
            effective_fps = float(source_fps)

        # 3. Denoising (H.264 compression artifact removal)
        frames = self._denoise_batch(frames)

        # 4. Upscaling to minimum resolution
        frames = self._upscale_batch(frames)

        # 5. Lighting detection (sample middle frame for speed)
        lighting = self._detect_lighting(frames)

        return ProcessedBatch(
            frames=frames,
            effective_fps=effective_fps,
            health_flags=health,
            lighting_condition=lighting,
        )

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Pre-process a single frame for the live streaming path.

        Applies denoising and upscaling only (no interpolation/health check
        for single frames).  Used by ViolenceDetector.analyze_frame().

        Args:
            frame: Raw uint8 BGR frame (H, W, 3).

        Returns:
            Pre-processed uint8 BGR frame.
        """
        frame = frame.copy().astype(np.uint8)
        frame = self._denoise_single(frame)
        frame = self._upscale_single(frame)
        return frame

    # ------------------------------------------------------------------
    # Feed-health check
    # ------------------------------------------------------------------

    def _check_feed_health(
        self,
        frames: np.ndarray,
        source_fps: float,
        camera_id: str,
    ) -> HealthFlags:
        """Detect frozen frames and impossible frame gaps.

        Args:
            frames: (N, H, W, 3) uint8 array.
            source_fps: Source frames per second.
            camera_id: For error metadata.

        Returns:
            HealthFlags dataclass.

        Raises:
            CCTVFeedError: When raise_on_feed_error is True and a fault fires.
        """
        flags = HealthFlags()
        n = len(frames)

        if n < 2:
            return flags

        mses: list[float] = []
        frozen_indices: list[int] = []

        for i in range(1, n):
            diff = frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)
            mse = float((diff ** 2).mean())
            mses.append(mse)
            if mse < self.frozen_mse_threshold:
                frozen_indices.append(i)

        flags.mean_mse = float(np.mean(mses)) if mses else 0.0
        flags.frozen_frame_indices = frozen_indices

        if frozen_indices:
            flags.frozen_frame_detected = True
            msg = (
                f"CCTVFeedError: frozen frames detected at indices "
                f"{frozen_indices[:10]} (camera={camera_id}, "
                f"threshold_mse={self.frozen_mse_threshold})"
            )
            logger.warning(msg)
            if self.raise_on_feed_error:
                raise CCTVFeedError(
                    "Frozen frames detected",
                    metadata={
                        "camera_id": camera_id,
                        "frozen_indices": frozen_indices,
                        "mean_mse": flags.mean_mse,
                    },
                )

        # Dropped feed: check if total clip duration implies a frame gap > threshold
        if source_fps > 0:
            clip_duration_s = n / source_fps
            expected_frames = clip_duration_s * source_fps
            # A gap of > drop_gap_secs is detected if frame count is far below expected
            # (simplified: use frozen runs as proxy)
            max_frozen_run = self._max_consecutive_run(frozen_indices, n)
            if max_frozen_run / max(source_fps, 1.0) > self.drop_gap_secs:
                flags.dropped_feed_detected = True
                msg = (
                    f"CCTVFeedError: possible dropped feed (camera={camera_id}, "
                    f"frozen_run={max_frozen_run} frames > "
                    f"{self.drop_gap_secs}s gap threshold)"
                )
                logger.warning(msg)
                if self.raise_on_feed_error:
                    raise CCTVFeedError(
                        "Dropped feed detected",
                        metadata={
                            "camera_id": camera_id,
                            "max_frozen_run_frames": max_frozen_run,
                            "gap_threshold_secs": self.drop_gap_secs,
                        },
                    )

        return flags

    @staticmethod
    def _max_consecutive_run(indices: list[int], n: int) -> int:
        """Return length of the longest consecutive run in *indices*.

        Args:
            indices: List of integer frame indices.
            n: Total frame count (upper bound).

        Returns:
            Length of the longest consecutive run.
        """
        if not indices:
            return 0
        idx_set = set(indices)
        max_run = 0
        run = 0
        for i in range(n):
            if i in idx_set:
                run += 1
                max_run = max(max_run, run)
            else:
                run = 0
        return max_run

    # ------------------------------------------------------------------
    # Frame interpolation (optical flow)
    # ------------------------------------------------------------------

    def _interpolate_frames(
        self, frames: np.ndarray, source_fps: float
    ) -> np.ndarray:
        """Insert synthetic frames via optical-flow blending to reach target_fps.

        For each pair of consecutive source frames we compute a dense Farneback
        optical-flow field and use it to warp an alpha-blended intermediate
        frame at each required fractional time step.

        Args:
            frames: (N, H, W, 3) uint8 source frames.
            source_fps: Source clip FPS (< target_fps).

        Returns:
            Interpolated (M, H, W, 3) uint8 array where M ≥ N.
        """
        if source_fps <= 0:
            return frames

        ratio = self.target_fps / source_fps   # e.g. 25/10 = 2.5
        n_insert = max(0, int(round(ratio)) - 1)  # intermediate frames per pair

        if n_insert == 0:
            return frames

        output: list[np.ndarray] = []
        h, w = frames.shape[1], frames.shape[2]

        # Pre-build flow params (Farneback)
        flow_params = dict(
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )

        for i in range(len(frames) - 1):
            output.append(frames[i])
            gray_a = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
            gray_b = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)

            try:
                flow = cv2.calcOpticalFlowFarneback(
                    gray_a, gray_b, None, **flow_params
                )
            except cv2.error:
                # Fallback: simple alpha blend if optical flow fails
                for k in range(1, n_insert + 1):
                    alpha = k / (n_insert + 1)
                    blended = cv2.addWeighted(frames[i], 1 - alpha, frames[i + 1], alpha, 0)
                    output.append(blended)
                continue

            # Build coordinate grids
            grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
            grid_x = grid_x.astype(np.float32)
            grid_y = grid_y.astype(np.float32)

            for k in range(1, n_insert + 1):
                alpha = k / (n_insert + 1)
                # Warp frame_a forward and frame_b backward, blend
                map_x_fwd = grid_x + alpha * flow[:, :, 0]
                map_y_fwd = grid_y + alpha * flow[:, :, 1]
                warped_a = cv2.remap(
                    frames[i], map_x_fwd, map_y_fwd,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                map_x_bwd = grid_x - (1 - alpha) * flow[:, :, 0]
                map_y_bwd = grid_y - (1 - alpha) * flow[:, :, 1]
                warped_b = cv2.remap(
                    frames[i + 1], map_x_bwd, map_y_bwd,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                blended = cv2.addWeighted(warped_a, 1 - alpha, warped_b, alpha, 0)
                output.append(blended)

        output.append(frames[-1])
        return np.stack(output, axis=0)

    # ------------------------------------------------------------------
    # Denoising
    # ------------------------------------------------------------------

    def _denoise_batch(self, frames: np.ndarray) -> np.ndarray:
        """Apply fastNlMeansDenoisingColored to every frame in the batch.

        Args:
            frames: (N, H, W, 3) uint8 BGR array.

        Returns:
            Denoised (N, H, W, 3) uint8 array.
        """
        return np.stack([self._denoise_single(f) for f in frames], axis=0)

    def _denoise_single(self, frame: np.ndarray) -> np.ndarray:
        """Denoise a single BGR frame.

        Args:
            frame: (H, W, 3) uint8 BGR frame.

        Returns:
            Denoised (H, W, 3) uint8 frame.
        """
        try:
            return cv2.fastNlMeansDenoisingColored(
                frame,
                None,
                h=self.denoise_h,
                hColor=self.denoise_h,
                templateWindowSize=7,
                searchWindowSize=21,
            )
        except cv2.error as exc:
            logger.debug("Denoising failed for frame (shape=%s): %s", frame.shape, exc)
            return frame

    # ------------------------------------------------------------------
    # Upscaling
    # ------------------------------------------------------------------

    def _upscale_batch(self, frames: np.ndarray) -> np.ndarray:
        """Bicubic upscale all frames to minimum height if needed.

        Args:
            frames: (N, H, W, 3) uint8 BGR array.

        Returns:
            Upscaled (N, H', W', 3) uint8 array (H' ≥ min_height).
        """
        h = frames.shape[1]
        if h >= self.min_height:
            return frames
        return np.stack([self._upscale_single(f) for f in frames], axis=0)

    def _upscale_single(self, frame: np.ndarray) -> np.ndarray:
        """Bicubic upscale a single frame to minimum height if needed.

        Args:
            frame: (H, W, 3) uint8 BGR frame.

        Returns:
            Upscaled frame (unchanged if already tall enough).
        """
        h, w = frame.shape[:2]
        if h >= self.min_height:
            return frame
        scale = self.min_height / h
        new_w = max(1, int(round(w * scale)))
        new_h = self.min_height
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # ------------------------------------------------------------------
    # Lighting detection
    # ------------------------------------------------------------------

    def _detect_lighting(self, frames: np.ndarray) -> LightingCondition:
        """Sample the middle frame and classify lighting condition.

        Args:
            frames: (N, H, W, 3) uint8 BGR array.

        Returns:
            LightingCondition for the batch.
        """
        if len(frames) == 0:
            return LightingCondition.UNKNOWN
        mid = frames[len(frames) // 2]
        result = self._lighting_analyser.analyse(mid)
        return result.condition