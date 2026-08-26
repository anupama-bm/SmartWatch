"""
modules/slowfast_model.py — P1 pathway: SlowFast-R50 fine-tuned on RWF-2000.

Runs inference on raw in-memory frames (not a video file on disk). MMAction2's
inference_recognizer() only accepts a video file path or a pre-built pipeline
input dict — it does NOT accept a bare list of numpy frames. This wrapper
follows the same pattern MMAction2 uses internally in demo/webcam_demo.py for
real-time/raw-frame inference:

  1. Take the fine-tuned config's pipeline.
  2. Strip out the file-decoding steps (DecordInit/DecordDecode/etc.) and the
     SampleFrames step — we don't have a video file, and we do our own
     temporal sampling manually so it exactly matches training.
  3. Feed the already-sampled RGB frames in via data['imgs'], run them through
     the remaining steps (Resize -> CenterCrop -> FormatShape -> PackActionInputs).
  4. Call model.test_step() directly (same as inference_recognizer does under
     the hood).
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    from mmengine.dataset import Compose, pseudo_collate
    from mmaction.apis import init_recognizer
    from mmaction.utils import get_str_type
    HAS_MMACTION = True
except ImportError:
    torch = None
    Compose = None
    pseudo_collate = None
    init_recognizer = None
    get_str_type = None
    HAS_MMACTION = False

# Must match the fine-tuned config's SampleFrames step exactly
# (see training/slowfast_r50_rwf2000_v2.py -> val_pipeline / test_pipeline).
CLIP_LEN = 32
FRAME_INTERVAL = 2
REQUIRED_RAW_FRAMES = CLIP_LEN * FRAME_INTERVAL  # 64

# Fine-tuned checkpoint is 2-class: 0 = NonFight, 1 = Fight
NONFIGHT_CLASS_IDX = 0
FIGHT_CLASS_IDX = 1

# Steps we strip from cfg's pipeline because we already have raw frames in
# memory (no video file to decode) and do our own temporal sampling.
_STEPS_TO_STRIP = {
    'SampleFrames', 'DecordInit', 'DecordDecode', 'OpenCVInit',
    'OpenCVDecode', 'PyAVInit', 'PyAVDecode', 'RawFrameDecode',
}

# --- Auto-download for teammates who don't have the checkpoint locally ---
# TODO: replace with your real hosted URL (GitHub Release / direct-download
# link). If you're hosting on Google Drive instead, tell Claude and this
# will be swapped for `gdown`, since Drive blocks plain urllib downloads
# for files this large (258 MB).
CHECKPOINT_DOWNLOAD_URL = "PASTE_YOUR_DIRECT_DOWNLOAD_LINK_HERE"


def download_checkpoint(checkpoint_path: Path) -> None:
    """Downloads the fine-tuned checkpoint if a teammate doesn't have it yet."""
    if CHECKPOINT_DOWNLOAD_URL == "PASTE_YOUR_DIRECT_DOWNLOAD_LINK_HERE":
        raise FileNotFoundError(
            f"SlowFast checkpoint not found at {checkpoint_path}, and no "
            "download URL has been configured yet. Set CHECKPOINT_DOWNLOAD_URL "
            "in slowfast_model.py, or copy the checkpoint file manually."
        )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Checkpoint not found locally. Downloading to %s ...", checkpoint_path)
    urllib.request.urlretrieve(CHECKPOINT_DOWNLOAD_URL, str(checkpoint_path))
    logger.info("Download complete: %s", checkpoint_path)


class SlowFastModelWrapper:
    """Loads the fine-tuned SlowFast R50 (RWF-2000, 2-class) via MMAction2.

    Args:
        config_path: Path to the training config .py file used to fine-tune
            (defines model architecture + pipeline).
        checkpoint_path: Path to the fine-tuned .pth checkpoint.
        device: "cpu", "cuda:0", etc.

    Raises:
        ImportError: if mmaction2 is not installed in this environment.
        FileNotFoundError: if config_path doesn't exist, or checkpoint_path
            doesn't exist and no download URL is configured.
    """

    def __init__(self, config_path: str | Path, checkpoint_path: str | Path, device: str = "cpu") -> None:
        if not HAS_MMACTION:
            raise ImportError(
                "MMAction2 (mmaction) is not installed in this environment. "
                "Install it (see project setup docs) or disable the P1 pathway."
            )

        config_path = Path(config_path)
        checkpoint_path = Path(checkpoint_path)
        if not config_path.exists():
            raise FileNotFoundError(f"SlowFast config not found: {config_path}")
        if not checkpoint_path.exists():
            download_checkpoint(checkpoint_path)

        logger.info("Loading fine-tuned SlowFast R50 from %s (device=%s)", checkpoint_path, device)
        self.model = init_recognizer(str(config_path), str(checkpoint_path), device=device)
        self.device = device

        # Build a raw-frame-compatible pipeline once, at load time, by
        # stripping the file-decode + SampleFrames steps out of the
        # model's configured pipeline (same approach MMAction2 uses in
        # demo/webcam_demo.py for camera-frame inference). We prefer
        # val_pipeline (lighter: 1 clip, CenterCrop) over test_pipeline
        # (heavy 10-clip/ThreeCrop TTA meant for benchmark scoring, not
        # real-time use).
        cfg = self.model.cfg
        pipeline_cfg = list(cfg.val_pipeline) if 'val_pipeline' in cfg else list(cfg.test_pipeline)
        stripped = [
            step for step in pipeline_cfg
            if get_str_type(step['type']) not in _STEPS_TO_STRIP
        ]
        self._pipeline = Compose(stripped)
        logger.info(
            "SlowFast P1: raw-frame pipeline built (%d steps, stripped SampleFrames/decode).",
            len(stripped),
        )

    def predict(self, frames: np.ndarray) -> float:
        """Run inference on a clip and return the Fight-class probability.

        Args:
            frames: (N, H, W, 3) uint8 BGR frames (OpenCV convention).
                Needs at least REQUIRED_RAW_FRAMES (64) frames — if fewer
                are supplied, returns 0.0 (not enough temporal context).
                If more are supplied, only the most recent
                REQUIRED_RAW_FRAMES are used.

        Returns:
            Violence (Fight-class) probability in [0, 1]. Returns 0.0 on
            any inference error or insufficient frames (fails safe/quiet —
            caller decides whether that's alertable).
        """
        n = frames.shape[0]
        if n < REQUIRED_RAW_FRAMES:
            logger.debug(
                "SlowFast: only %d/%d frames available, skipping inference", n, REQUIRED_RAW_FRAMES
            )
            return 0.0

        try:
            # Use the most recent REQUIRED_RAW_FRAMES raw frames, then
            # stride by FRAME_INTERVAL to get exactly CLIP_LEN frames —
            # this reproduces what SampleFrames(clip_len=32,
            # frame_interval=2, test_mode=True) does during training/eval.
            raw_clip = frames[-REQUIRED_RAW_FRAMES:]
            sampled = raw_clip[::FRAME_INTERVAL][:CLIP_LEN]

            # BGR (OpenCV) -> RGB, since modality='RGB' pipelines expect it
            imgs = [f[:, :, ::-1] for f in sampled]

            data = dict(
                imgs=imgs,
                modality='RGB',
                label=-1,
                img_shape=imgs[0].shape[:2],
                original_shape=imgs[0].shape[:2],
                clip_len=CLIP_LEN,
                num_clips=1,
            )
            data = self._pipeline(data)
            data = pseudo_collate([data])

            with torch.no_grad():
                result = self.model.test_step(data)[0]

            scores = result.pred_score.detach().cpu().numpy()

            if scores.shape[0] != 2:
                logger.warning(
                    "SlowFast: expected a 2-class output (NonFight/Fight) but got "
                    "shape %s — check config_path points at the fine-tuned "
                    "2-class config.",
                    scores.shape,
                )
                return 0.0

            return float(scores[FIGHT_CLASS_IDX])
        except Exception as exc:
            logger.error("SlowFast inference failed: %s", exc)
            return 0.0