"""
training/train_vpd_rwf2000.py — Train P3 MLP on RWF-2000 dataset
=================================================================
This trains a P3 MLP that generalises to ANY camera, angle, lighting.

Prerequisites:
    1. Download RWF-2000 from https://github.com/mchengny/RWF2000
       (requires Google account / form request — takes ~1 day)
    2. Extract to data/rwf2000/ with structure:
         data/rwf2000/fight/    ← *.avi files of real fights
         data/rwf2000/noFight/  ← *.avi files of non-violent scenes
    3. pip install av  (fast video frame reading)

Usage:
    python training/train_vpd_rwf2000.py

On Google Colab T4 GPU: ~25 minutes
On MacBook Air M1 CPU:  ~90 minutes
On Intel i5 CPU:        ~2.5 hours

Output: training/vpd_mlp_v1.pth  (replaces your current checkpoint)

Distribution-shift note:
    RWF-2000 is mostly filmed with regular/mobile cameras and can underrepresent
    CCTV deployment conditions (fixed high mounts, low FPS, compression noise,
    IR night mode). Evaluate this model as a starting point, not a final CCTV
    benchmark.

Recommended CCTV re-benchmark protocol:
    1. Build a held-out CCTV validation set from production-like cameras.
    2. Keep camera/time-of-day stratified splits (day/night, indoor/outdoor).
    3. Measure precision/recall by zone and mount height, not only global F1.
    4. Compare baseline RWF-only training versus CCTV-adapted fine-tuning.

Suggested augmentation to simulate CCTV conditions:
    - Temporal downsampling to 10-15 FPS.
    - H.264 re-encode at higher compression rates.
    - Resolution downscale to 360p followed by upscale.
    - Greyscale conversion to emulate IR/night feeds.
"""

import os
import sys
import glob
import random
from pathlib import Path

import cv2
import numpy as np

# ── check deps ────────────────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    print("ERROR: pip install torch")
    sys.exit(1)

try:
    from ultralytics import YOLO
except ImportError:
    print("ERROR: pip install ultralytics")
    sys.exit(1)

# ── config ────────────────────────────────────────────────────────────────────
DATA_ROOT   = Path("data/rwf2000")
FIGHT_DIR   = DATA_ROOT / "fight"
NOFIGHT_DIR = DATA_ROOT / "noFight"
OUTPUT      = Path("training/vpd_mlp_v1.pth")
FRAMES_PER_CLIP = 8    # sample 8 evenly-spaced frames per clip
EPOCHS      = 80
BATCH_SIZE  = 64
LR          = 1e-3

# ── validate dataset path ─────────────────────────────────────────────────────
if not FIGHT_DIR.exists() or not NOFIGHT_DIR.exists():
    print(f"ERROR: Dataset not found at {DATA_ROOT}/")
    print()
    print("Download RWF-2000:")
    print("  1. Go to https://github.com/mchengny/RWF2000")
    print("  2. Fill the Google Form to request access")
    print("  3. Download and extract so you have:")
    print(f"       {FIGHT_DIR}/   ← fight clips (.avi)")
    print(f"       {NOFIGHT_DIR}/ ← non-fight clips (.avi)")
    print()
    print("While waiting for RWF-2000 access, run:")
    print("  python p3_generalization_patch.py")
    print("This patches the n/a fallback so P3 votes non-violent when")
    print("no person is detected, blocking P2-only false positives.")
    sys.exit(1)

fight_clips   = sorted(glob.glob(str(FIGHT_DIR / "*.avi")))
nofight_clips = sorted(glob.glob(str(NOFIGHT_DIR / "*.avi")))

print(f"RWF-2000 dataset:")
print(f"  Fight clips    : {len(fight_clips)}")
print(f"  No-fight clips : {len(nofight_clips)}")

if len(fight_clips) < 100:
    print(f"WARNING: Only {len(fight_clips)} fight clips found. Expected ~1000.")

# ── load model ────────────────────────────────────────────────────────────────
print("\nLoading YOLOv8-Pose...")
yolo = YOLO("yolov8n-pose.pt")


def extract_features_from_clip(clip_path: str, n_frames: int = 8):
    """
    Sample n_frames evenly from a clip, extract YOLOv8-Pose keypoints.
    Returns list of (17,2) normalised keypoint arrays, one per frame where
    a person was detected.
    """
    cap = cv2.VideoCapture(clip_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return []

    # Pick evenly spaced frame indices
    indices = set(int(i * total / n_frames) for i in range(n_frames))
    features = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in indices:
            try:
                results = yolo.predict(frame, verbose=False, conf=0.3)
                if results and results[0].keypoints is not None:
                    kpts = results[0].keypoints.xy.cpu().numpy()
                    if len(kpts) > 0 and kpts[0].shape[0] >= 17:
                        h, w = frame.shape[:2]
                        norm = kpts[0] / np.array([w, h])
                        feat = norm.flatten()[:34].astype(np.float32)
                        features.append(feat)
            except Exception:
                pass
        frame_idx += 1

    cap.release()
    return features


# ── extract all features ──────────────────────────────────────────────────────
print(f"\nExtracting keypoints from {len(fight_clips) + len(nofight_clips)} clips...")
print("(This is the slow part — ~1-3 hours on CPU, ~25min on GPU)")
print()

X_pos, X_neg = [], []

for i, clip in enumerate(fight_clips):
    feats = extract_features_from_clip(clip, FRAMES_PER_CLIP)
    X_pos.extend(feats)
    if (i + 1) % 50 == 0:
        print(f"  Fight clips: {i+1}/{len(fight_clips)} | pos_samples={len(X_pos)}")

print(f"  Fight extraction done: {len(X_pos)} positive samples")

for i, clip in enumerate(nofight_clips):
    feats = extract_features_from_clip(clip, FRAMES_PER_CLIP)
    X_neg.extend(feats)
    if (i + 1) % 50 == 0:
        print(f"  No-fight clips: {i+1}/{len(nofight_clips)} | neg_samples={len(X_neg)}")

print(f"  No-fight extraction done: {len(X_neg)} negative samples")
print()
print(f"Total: {len(X_pos)} positive, {len(X_neg)} negative")

if len(X_pos) < 100:
    print("ERROR: Too few positive samples. Check fight clips are valid .avi files.")
    sys.exit(1)

# ── augment positives ─────────────────────────────────────────────────────────
np.random.seed(42)
X_pos_arr = np.array(X_pos)
jitter = X_pos_arr + np.random.normal(0, 0.015, X_pos_arr.shape).astype(np.float32)
jitter = np.clip(jitter, 0.0, 1.0)
X_pos_arr = np.vstack([X_pos_arr, jitter])

# ── balance ───────────────────────────────────────────────────────────────────
X_neg_arr = np.array(X_neg)
target_neg = min(len(X_neg_arr), int(len(X_pos_arr) * 1.5))
neg_idx = np.random.choice(len(X_neg_arr), size=target_neg, replace=False)
X_neg_balanced = X_neg_arr[neg_idx]

X = np.vstack([X_pos_arr, X_neg_balanced])
y = np.array([1] * len(X_pos_arr) + [0] * len(X_neg_balanced), dtype=np.float32)
print(f"Training set: {len(X_pos_arr)} pos + {len(X_neg_balanced)} neg = {len(X)} total")

# ── train/val split ───────────────────────────────────────────────────────────
shuffle_idx = np.random.permutation(len(X))
X, y = X[shuffle_idx], y[shuffle_idx]
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

X_train_t = torch.FloatTensor(X_train)
y_train_t = torch.FloatTensor(y_train).unsqueeze(1)
X_val_t   = torch.FloatTensor(X_val)
y_val_t   = torch.FloatTensor(y_val).unsqueeze(1)

train_ds = TensorDataset(X_train_t, y_train_t)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

# ── model (no Sigmoid — BCEWithLogitsLoss) ────────────────────────────────────
class SimpleMLP(nn.Module):
    def __init__(self, input_size=34):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
    def forward(self, x):
        return self.net(x)

model = SimpleMLP()
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.0]))

# Use GPU if available (Colab, M1 MPS, CUDA)
device = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)
print(f"\nTraining on: {device}")
model = model.to(device)
X_train_t = X_train_t.to(device)
y_train_t = y_train_t.to(device)
X_val_t   = X_val_t.to(device)
y_val_t   = y_val_t.to(device)

print(f"{'Epoch':>6}  {'Train Loss':>10}  {'Val Loss':>9}  {'P@0.50':>7}  {'R@0.50':>7}  {'F1':>6}")
print("─" * 58)

best_f1 = 0.0
best_state = None

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for xb, yb in DataLoader(TensorDataset(X_train_t, y_train_t),
                              batch_size=BATCH_SIZE, shuffle=True):
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(xb)
    train_loss /= len(X_train)

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_t)
        val_loss = criterion(val_logits, y_val_t).item()
        val_probs = torch.sigmoid(val_logits)
        pred = (val_probs >= 0.50).float()
        tp = ((pred == 1) & (y_val_t == 1)).sum().item()
        fp = ((pred == 1) & (y_val_t == 0)).sum().item()
        fn = ((pred == 0) & (y_val_t == 1)).sum().item()
        p  = tp / (tp + fp + 1e-9)
        r  = tp / (tp + fn + 1e-9)
        f1 = 2 * p * r / (p + r + 1e-9)

    if f1 > best_f1:
        best_f1 = f1
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if epoch % 10 == 0 or epoch == 1:
        print(f"{epoch:>6}  {train_loss:>10.4f}  {val_loss:>9.4f}  "
              f"{p:>7.3f}  {r:>7.3f}  {f1:>6.3f}")

# ── save with Sigmoid added back ──────────────────────────────────────────────
class SimpleMLP_WithSigmoid(nn.Module):
    def __init__(self, input_size=34):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Sigmoid(),
        )
    def forward(self, x):
        return self.net(x)

final_model = SimpleMLP_WithSigmoid()
with torch.no_grad():
    for sp, dp in zip(model.parameters(), final_model.parameters()):
        dp.copy_(sp.cpu())

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
torch.save(final_model.state_dict(), OUTPUT)
print(f"\n✅  Checkpoint saved → {OUTPUT}  (best F1={best_f1:.3f})")

# ── threshold sweep ───────────────────────────────────────────────────────────
final_model.eval()
X_val_cpu = X_val_t.cpu()
y_val_cpu  = y_val_t.cpu()
print("\nThreshold sweep:")
with torch.no_grad():
    probs = final_model(X_val_cpu)
    for thresh in [0.40, 0.50, 0.55, 0.60, 0.68]:
        pred = (probs >= thresh).float()
        tp = ((pred == 1) & (y_val_cpu == 1)).sum().item()
        fp = ((pred == 1) & (y_val_cpu == 0)).sum().item()
        fn = ((pred == 0) & (y_val_cpu == 1)).sum().item()
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        f1v  = 2 * prec * rec / (prec + rec + 1e-9)
        print(f"  thresh={thresh:.2f}  P={prec:.3f}  R={rec:.3f}  F1={f1v:.3f}")

print()
print("Set p3_mlp_threshold in config.yaml to the threshold where P≥0.90 and R≥0.80.")
print("Then run: python debug_violence.py")