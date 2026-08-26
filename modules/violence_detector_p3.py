"""
modules/violence_detector_p3.py — P3 pathway: YOLOv8-Pose + MLP classifier.

Trained on RWF-2000 (see vpd_metadata.json for full training details,
known limitations, and threshold selection rationale).

Model input: 16 frames sampled uniformly across a whole video, up to 2
tracked people, 17 keypoints each, (x, y) position + (dx, dy) frame-to-frame
motion = 2176 features total. This is a WHOLE-VIDEO classifier, not a
single-frame one — it needs temporal context across the clip, so it can't
give a meaningful prediction from one live frame in isolation.

USAGE:
    from modules.violence_detector_p3 import P3ViolenceDetector

    p3 = P3ViolenceDetector(model_dir="training/")
    result = p3.predict("path/to/video.mp4")
    # result = {"label": "Fight"/"NonFight"/None, "score": 0.0-1.0, "error": None|str}

ENSEMBLE INTEGRATION NOTES (see violence_detector.py):
    - P3 vote weight: 20% (P1=50%, P2=30%, P3=20%)
    - Decision threshold: 0.40 (NOT 0.5 — tuned for recall, see vpd_metadata.json)
    - This threshold is already baked into result["label"]. For custom
      ensemble voting logic, use result["score"] directly instead.
    - Validation accuracy is ~68% — by design a secondary/tiebreaker
      signal, not a primary driver (P1 SlowFast is the primary pathway).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

try:
    import cv2
    import torch
    import torch.nn as nn
    from ultralytics import YOLO
    HAS_P3_DEPS = True
except ImportError:
    cv2 = None
    torch = None
    nn = None
    YOLO = None
    HAS_P3_DEPS = False


if HAS_P3_DEPS:
    class ViolenceMLPv2(nn.Module):
        """MLP architecture — must match training exactly. Do not modify."""

        def __init__(self, input_dim: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(128, 32),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            return self.net(x).squeeze(-1)
else:
    ViolenceMLPv2 = None  # type: ignore[assignment]


class P3ViolenceDetector:
    """YOLOv8-Pose + MLP violence classifier (whole-video prediction).

    Args:
        model_dir: Folder containing vpd_mlp_final.pth, vpd_feat_mean.npy,
            vpd_feat_std.npy, vpd_metadata.json. All four must be present.
        device: "cuda" or "cpu". Auto-detected if None.

    Raises:
        ImportError: if ultralytics/torch/opencv aren't installed.
        FileNotFoundError: if any of the 4 required model files are missing.
    """

    _REQUIRED_FILES = (
        "vpd_mlp_final.pth",
        "vpd_feat_mean.npy",
        "vpd_feat_std.npy",
        "vpd_metadata.json",
    )

    def __init__(self, model_dir: str | Path, device: str | None = None) -> None:
        if not HAS_P3_DEPS:
            raise ImportError(
                "P3 dependencies (ultralytics/torch/opencv) not installed in "
                "this environment. Run: pip install ultralytics torch opencv-python numpy"
            )

        model_dir = Path(model_dir)
        missing = [f for f in self._REQUIRED_FILES if not (model_dir / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"P3 model files missing from {model_dir}: {missing}"
            )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        with open(model_dir / "vpd_metadata.json") as f:
            self.metadata = json.load(f)

        self.threshold = self.metadata.get("decision_threshold", 0.40)
        self.num_frames = self.metadata["num_frames"]
        self.max_people = self.metadata["max_people"]

        self.model = ViolenceMLPv2(input_dim=self.metadata["input_dim"]).to(self.device)
        self.model.load_state_dict(
            torch.load(model_dir / "vpd_mlp_final.pth", map_location=self.device)
        )
        self.model.eval()

        self.feat_mean = np.load(model_dir / "vpd_feat_mean.npy")
        self.feat_std = np.load(model_dir / "vpd_feat_std.npy")

        self.pose_model = YOLO("yolov8n-pose.pt")
        self.pose_model.to(self.device)

        logger.info(
            "P3ViolenceDetector loaded (device=%s, threshold=%.2f, val_acc=%.2f)",
            self.device, self.threshold, self.metadata.get("best_val_acc", -1),
        )

    def _extract_keypoints(self, video_path: str, match_dist_threshold: float = 0.5) -> np.ndarray | None:
        """Sample num_frames frames from the video, track up to max_people
        people across them via nearest-center matching, and return
        normalized (x, y) keypoints per tracked person per frame.

        Returns:
            Array of shape (num_frames, max_people, 17, 2), or None if the
            video couldn't be opened / has no frames.
        """
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < 1:
            cap.release()
            return None

        frame_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        video_keypoints = []
        slot_last_center: list[tuple[float, float] | None] = [None] * self.max_people

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            frame_people = np.zeros((self.max_people, 17, 2))
            if not ret:
                video_keypoints.append(frame_people)
                continue

            frame_h, frame_w = frame.shape[:2]
            results = self.pose_model(frame, conf=0.25, verbose=False)
            kpts = results[0].keypoints
            boxes = results[0].boxes

            if kpts.xy.shape[0] == 0:
                video_keypoints.append(frame_people)
                continue

            xy = kpts.xy.cpu().numpy()
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()

            order = np.argsort(-confs)
            detections = []
            for i in order[:5]:
                x1, y1, x2, y2 = xyxy[i]
                cx, cy = (x1 + x2) / 2 / frame_w, (y1 + y2) / 2 / frame_h
                detections.append({"idx": i, "center": (cx, cy), "conf": confs[i]})

            # Match detections to existing tracked "slots" by nearest center
            assigned_slots: list[int | None] = [None] * len(detections)
            used_slots: set[int] = set()
            pairs = []
            for s in range(self.max_people):
                if slot_last_center[s] is None:
                    continue
                for di, det in enumerate(detections):
                    dx = det["center"][0] - slot_last_center[s][0]
                    dy = det["center"][1] - slot_last_center[s][1]
                    dist = (dx * dx + dy * dy) ** 0.5
                    pairs.append((dist, s, di))
            pairs.sort(key=lambda p: p[0])
            for dist, s, di in pairs:
                if s in used_slots or assigned_slots[di] is not None or dist > match_dist_threshold:
                    continue
                assigned_slots[di] = s
                used_slots.add(s)

            # Assign any remaining unmatched detections to free slots
            free_slots = [s for s in range(self.max_people) if s not in used_slots]
            remaining = sorted(
                [di for di in range(len(detections)) if assigned_slots[di] is None],
                key=lambda di: -detections[di]["conf"],
            )
            for di in remaining:
                if not free_slots:
                    break
                s = free_slots.pop(0)
                assigned_slots[di] = s
                used_slots.add(s)

            for di, s in enumerate(assigned_slots):
                if s is None:
                    continue
                det = detections[di]
                i = det["idx"]
                x1, y1, x2, y2 = xyxy[i]
                w, h = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
                norm_kpts = xy[i].copy()
                norm_kpts[:, 0] = (norm_kpts[:, 0] - x1) / w
                norm_kpts[:, 1] = (norm_kpts[:, 1] - y1) / h
                frame_people[s] = norm_kpts
                slot_last_center[s] = det["center"]

            video_keypoints.append(frame_people)

        cap.release()
        return np.array(video_keypoints)

    def predict(self, video_path: str) -> dict:
        """Run the full P3 pipeline on a video file.

        Args:
            video_path: Path to a video file (mp4, avi, etc.)

        Returns:
            {"label": "Fight"|"NonFight"|None, "score": float, "error": str|None}
            score is the raw sigmoid confidence (0-1); label applies
            self.threshold (0.40, not 0.5). label/error are None/None on
            success; on failure label is None and error explains why.
        """
        try:
            kpts = self._extract_keypoints(video_path)
        except Exception as exc:
            logger.error("P3: keypoint extraction crashed for %s: %s", video_path, exc)
            return {"label": None, "score": 0.0, "error": f"keypoint_extraction_error: {exc}"}

        if kpts is None:
            return {"label": None, "score": 0.0, "error": "keypoint_extraction_failed"}

        try:
            diffs = np.diff(kpts, axis=0)
            diffs = np.concatenate([np.zeros_like(diffs[:1]), diffs], axis=0)
            combined = np.concatenate([kpts, diffs], axis=-1)

            flat = combined.reshape(1, -1).astype(np.float32)
            if flat.shape[1] != self.metadata["input_dim"]:
                return {
                    "label": None,
                    "score": 0.0,
                    "error": (
                        f"feature_dim_mismatch: got {flat.shape[1]}, "
                        f"expected {self.metadata['input_dim']}"
                    ),
                }

            norm = (flat - self.feat_mean) / self.feat_std

            x_tensor = torch.tensor(norm, dtype=torch.float32).to(self.device)
            with torch.no_grad():
                logit = self.model(x_tensor)
                score = torch.sigmoid(logit).item()

            label = "Fight" if score >= self.threshold else "NonFight"
            return {"label": label, "score": score, "error": None}
        except Exception as exc:
            logger.error("P3: inference crashed for %s: %s", video_path, exc)
            return {"label": None, "score": 0.0, "error": f"inference_error: {exc}"}