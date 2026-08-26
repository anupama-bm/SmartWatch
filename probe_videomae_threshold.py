"""
probe_videomae_threshold.py
===========================
Runs VideoMAE on your fight video and prints scores every 2 seconds.
Shows what the model actually outputs during fight vs peaceful segments
so we can pick the right threshold.

Run from ~/Downloads/smartwatch/:
    python probe_videomae_threshold.py
"""
import sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))

from modules.violence_detector import P3VideoMAEClassifier

VIDEO = "data/videos/cam_c3bb68e6/039fa2ce96624ae48ad404e079b9ede0.mp4"

# Known fight segments from debug output history
FIGHT_SEGS = [(18,34),(150,156),(251,260),(272,278),(286,290),(293,297),(310,313)]

def is_fight(t):
    return any(s <= t <= e for s,e in FIGHT_SEGS)

print("Loading VideoMAE...")
p3 = P3VideoMAEClassifier()
p3._load()
if not p3.is_available:
    print("ERROR: VideoMAE not loaded")
    sys.exit(1)
print("Loaded.\n")

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video: {total} frames @ {fps}fps ({total/fps:.0f}s)")
print()
print(f"{'t(s)':>6}  {'score':>7}  {'label':>12}  {'segment'}")
print("─" * 50)

fight_scores = []
peace_scores = []
frame_num = 0
last_print = -2.0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1
    t = frame_num / fps

    # Stop after 320s (covers all known fight segments)
    if t > 320:
        break

    p3.add_frame(frame)

    # Print every 2s once buffer is full
    if t - last_print >= 2.0 and len(p3._frame_buffer) >= 16:
        score = p3.analyze()
        fight = is_fight(t)
        label = "FIGHT" if fight else "peaceful"
        marker = "<<<" if fight else ""
        print(f"{t:>6.1f}  {score:>7.4f}  {label:>12}  {marker}")
        last_print = t
        if fight:
            fight_scores.append(score)
        else:
            peace_scores.append(score)

cap.release()

print()
print("=" * 50)
if fight_scores:
    print(f"Fight segments   — min={min(fight_scores):.3f}  max={max(fight_scores):.3f}  mean={sum(fight_scores)/len(fight_scores):.3f}")
if peace_scores:
    print(f"Peaceful segments— min={min(peace_scores):.3f}  max={max(peace_scores):.3f}  mean={sum(peace_scores)/len(peace_scores):.3f}")
print()
if fight_scores and peace_scores:
    # Suggest threshold as midpoint between peaceful max and fight min
    suggested = (max(peace_scores) + min(fight_scores)) / 2
    print(f"Suggested threshold: {suggested:.3f}")
    print(f"Set p3_videomae_threshold: {suggested:.2f} in config.yaml")
    print(f"And P3_THRESH = {suggested:.2f} in debug_violence.py line ~34")