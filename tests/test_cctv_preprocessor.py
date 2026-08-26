"""
tests/test_cctv_preprocessor.py — Tests for CCTVPreprocessor.

Covers:
- Frozen frame detection (consecutive frame MSE < threshold)
- Dropped feed detection (frozen run > gap threshold)
- Frame interpolation output shape (source_fps < target_fps)
- Denoising does not crash
- Upscaling to minimum height
- ProcessedBatch dataclass fields populated correctly
- CCTVFeedError raised when raise_on_feed_error=True
"""

from __future__ import annotations

import numpy as np
import pytest

from modules.cctv_preprocessor import (
    CCTVFeedError,
    CCTVPreprocessor,
    HealthFlags,
    ProcessedBatch,
)
from modules.lighting_detector import LightingCondition


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_frames(n: int, h: int = 120, w: int = 160, noise: float = 10.0) -> np.ndarray:
    """Create a batch of random BGR frames with optional per-frame noise.

    Args:
        n: Number of frames.
        h: Frame height.
        w: Frame width.
        noise: Std of added per-frame Gaussian noise (0 = frozen).

    Returns:
        (n, h, w, 3) uint8 array.
    """
    base = (np.random.rand(h, w, 3) * 200 + 28).astype(np.float32)
    frames = []
    for _ in range(n):
        f = base + np.random.normal(0, noise, base.shape).astype(np.float32)
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return np.stack(frames, axis=0)


def _make_frozen_frames(n: int, h: int = 120, w: int = 160) -> np.ndarray:
    """Create a batch where all frames are identical (MSE = 0).

    Args:
        n: Number of frames.
        h: Frame height.
        w: Frame width.

    Returns:
        (n, h, w, 3) uint8 array of identical frames.
    """
    base = (np.random.rand(h, w, 3) * 200).astype(np.uint8)
    return np.stack([base.copy() for _ in range(n)], axis=0)


def _default_preprocessor(**overrides) -> CCTVPreprocessor:
    """Return a CCTVPreprocessor with fast / small settings for tests."""
    cfg = {
        "cctv_preprocessor": {
            "target_fps": 25.0,
            "min_height_px": 240,   # smaller for speed in tests
            "denoise_h": 3,
            "frozen_mse_threshold": 50.0,
            "drop_gap_secs": 3.0,
            "raise_on_feed_error": False,
            **overrides,
        }
    }
    return CCTVPreprocessor(cfg)


# ---------------------------------------------------------------------------
# Frozen frame detection
# ---------------------------------------------------------------------------


class TestFrozenFrameDetection:
    def test_frozen_frames_flagged(self):
        """All-identical frames must trigger frozen_frame_detected."""
        pre = _default_preprocessor()
        frames = _make_frozen_frames(10)
        batch = pre.process(frames, source_fps=25.0)
        assert batch.health_flags.frozen_frame_detected is True

    def test_frozen_frame_indices_populated(self):
        """Frozen frame indices should list the frames where freeze was found."""
        pre = _default_preprocessor()
        frames = _make_frozen_frames(10)
        batch = pre.process(frames, source_fps=25.0)
        assert len(batch.health_flags.frozen_frame_indices) > 0

    def test_normal_motion_not_frozen(self):
        """High-noise frames (large MSE) must NOT trigger frozen flag."""
        pre = _default_preprocessor()
        frames = _make_frames(10, noise=50.0)
        batch = pre.process(frames, source_fps=25.0)
        assert batch.health_flags.frozen_frame_detected is False

    def test_single_frame_no_frozen_check(self):
        """A single frame cannot be compared — no frozen flag."""
        pre = _default_preprocessor()
        frames = _make_frames(1)
        batch = pre.process(frames, source_fps=25.0)
        assert batch.health_flags.frozen_frame_detected is False

    def test_raise_on_feed_error_frozen(self):
        """CCTVFeedError must be raised when raise_on_feed_error=True."""
        pre = _default_preprocessor(raise_on_feed_error=True)
        frames = _make_frozen_frames(10)
        with pytest.raises(CCTVFeedError) as exc_info:
            pre.process(frames, source_fps=25.0, camera_id="cam_test")
        assert "frozen" in exc_info.value.reason.lower()
        assert exc_info.value.metadata["camera_id"] == "cam_test"


# ---------------------------------------------------------------------------
# Dropped feed detection
# ---------------------------------------------------------------------------


class TestDroppedFeedDetection:
    def test_long_frozen_run_triggers_dropped_feed(self):
        """A frozen run longer than drop_gap_secs × fps triggers dropped feed."""
        # 25fps, drop_gap_secs=3.0 → need >75 frozen frames
        pre = _default_preprocessor(drop_gap_secs=1.0)  # 1s threshold = 25 frames
        frames = _make_frozen_frames(30)  # 30 frozen = 1.2s > 1.0s
        batch = pre.process(frames, source_fps=25.0)
        assert batch.health_flags.dropped_feed_detected is True


# ---------------------------------------------------------------------------
# Frame interpolation shape
# ---------------------------------------------------------------------------


class TestFrameInterpolation:
    def test_interpolation_increases_frame_count(self):
        """process() with source_fps < target_fps must output more frames."""
        pre = _default_preprocessor()
        n_in = 10
        frames = _make_frames(n_in, noise=30.0)
        batch = pre.process(frames, source_fps=10.0)
        assert len(batch.frames) > n_in, (
            f"Expected > {n_in} frames after interpolation, got {len(batch.frames)}"
        )

    def test_interpolation_effective_fps_set(self):
        """effective_fps must equal target_fps after interpolation."""
        pre = _default_preprocessor()
        frames = _make_frames(10, noise=30.0)
        batch = pre.process(frames, source_fps=10.0)
        assert batch.effective_fps == pre.target_fps

    def test_no_interpolation_above_target_fps(self):
        """Frame count must not change when source_fps >= target_fps."""
        pre = _default_preprocessor()
        n_in = 10
        frames = _make_frames(n_in, noise=30.0)
        batch = pre.process(frames, source_fps=30.0)
        # Denoising and upscaling don't change frame count
        assert len(batch.frames) == n_in

    def test_output_shape_3d_correct(self):
        """Output frames must be (N, H, W, 3) uint8."""
        pre = _default_preprocessor()
        frames = _make_frames(8, h=100, w=120, noise=30.0)
        batch = pre.process(frames, source_fps=12.0)
        assert batch.frames.ndim == 4
        assert batch.frames.shape[3] == 3
        assert batch.frames.dtype == np.uint8


# ---------------------------------------------------------------------------
# Upscaling
# ---------------------------------------------------------------------------


class TestUpscaling:
    def test_small_frames_upscaled(self):
        """Frames below min_height must be upscaled."""
        pre = _default_preprocessor()   # min_height_px=240
        frames = _make_frames(5, h=100, w=133, noise=20.0)
        batch = pre.process(frames, source_fps=25.0)
        assert batch.frames.shape[1] >= pre.min_height

    def test_adequate_frames_not_modified_in_height(self):
        """Frames at or above min_height must not be resized."""
        pre = _default_preprocessor()
        frames = _make_frames(5, h=300, w=400, noise=20.0)
        batch = pre.process(frames, source_fps=25.0)
        assert batch.frames.shape[1] == 300


# ---------------------------------------------------------------------------
# Denoising
# ---------------------------------------------------------------------------


class TestDenoising:
    def test_denoising_does_not_crash(self):
        """Denoising must complete without exception for normal frames."""
        pre = _default_preprocessor()
        frames = _make_frames(4, h=120, w=160, noise=20.0)
        batch = pre.process(frames, source_fps=25.0)
        assert batch.frames is not None

    def test_denoising_output_is_uint8(self):
        """Denoised output must remain uint8."""
        pre = _default_preprocessor()
        frames = _make_frames(4, h=120, w=160, noise=20.0)
        batch = pre.process(frames, source_fps=25.0)
        assert batch.frames.dtype == np.uint8


# ---------------------------------------------------------------------------
# ProcessedBatch fields
# ---------------------------------------------------------------------------


class TestProcessedBatch:
    def test_lighting_condition_populated(self):
        """ProcessedBatch must always have a lighting_condition."""
        pre = _default_preprocessor()
        frames = _make_frames(5, noise=20.0)
        batch = pre.process(frames, source_fps=25.0)
        assert isinstance(batch.lighting_condition, LightingCondition)

    def test_health_flags_type(self):
        """health_flags must be a HealthFlags instance."""
        pre = _default_preprocessor()
        frames = _make_frames(5, noise=20.0)
        batch = pre.process(frames, source_fps=25.0)
        assert isinstance(batch.health_flags, HealthFlags)

    def test_invalid_shape_raises_value_error(self):
        """Passing a 3D array (single frame) must raise ValueError."""
        pre = _default_preprocessor()
        frame_3d = np.zeros((100, 100, 3), dtype=np.uint8)
        with pytest.raises(ValueError):
            pre.process(frame_3d, source_fps=25.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# process_frame (live path)
# ---------------------------------------------------------------------------


class TestProcessFrameLivePath:
    def test_process_frame_returns_uint8(self):
        """Single-frame live path must return uint8 array."""
        pre = _default_preprocessor()
        frame = _make_frames(1, h=100, w=133)[0]
        out = pre.process_frame(frame)
        assert out.dtype == np.uint8

    def test_process_frame_upscales(self):
        """Single frame below min_height must be upscaled."""
        pre = _default_preprocessor()
        frame = np.zeros((80, 100, 3), dtype=np.uint8)
        out = pre.process_frame(frame)
        assert out.shape[0] >= pre.min_height