"""Tests for CCTV preprocessing robustness utilities."""

import numpy as np
import pytest

from modules.cctv_preprocessor import CCTVFeedError, CCTVPreprocessor


def test_cctv_preprocessor_detects_frozen_frames() -> None:
    """Raises CCTVFeedError when consecutive frames are frozen."""
    preprocessor = CCTVPreprocessor()
    frame = np.full((240, 320, 3), 127, dtype=np.uint8)
    frames = np.stack([frame, frame.copy(), frame.copy()], axis=0)

    with pytest.raises(CCTVFeedError) as exc:
        preprocessor.process(frames=frames, source_fps=15.0, source_res=(320, 240))

    assert exc.value.metadata["reason"] == "frozen_frame"


def test_cctv_preprocessor_interpolates_low_fps_batch() -> None:
    """Upsamples low-FPS clips to 25 FPS equivalent length."""
    preprocessor = CCTVPreprocessor()
    frames = []
    for i in range(10):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:, i * 5 : i * 5 + 20, :] = 255
        frames.append(frame)
    clip = np.asarray(frames, dtype=np.uint8)

    processed = preprocessor.process(frames=clip, source_fps=10.0, source_res=(320, 240))

    assert processed.effective_fps == 25.0
    assert processed.frames.shape[0] > clip.shape[0]
    assert processed.frames.shape[1] >= 480
