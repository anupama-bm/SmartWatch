import sys
sys.path.insert(0, r"C:\Users\lenovo\Desktop\SmartWatch")

import cv2
import numpy as np
from modules.slowfast_model import SlowFastModelWrapper, REQUIRED_RAW_FRAMES

video_path = r"data\videos\cam_33efc8ec\36a7fb07c81e4a6ca02c6ad1a4f8e87c.mp4"

cap = cv2.VideoCapture(video_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"Total raw frames in video: {total_frames} at {fps} fps ({total_frames/fps:.2f} sec)")
print(f"P1 needs {REQUIRED_RAW_FRAMES} buffered (sampled) frames before it can run inference")
print(f"At 1-in-3 sampling, that needs {REQUIRED_RAW_FRAMES * 3} raw frames to elapse first")

frames = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frames.append(frame)
cap.release()

print(f"\nActually read {len(frames)} frames from the file")

if len(frames) < REQUIRED_RAW_FRAMES:
    print("NOT ENOUGH FRAMES even without 1-in-3 sampling -- P1 cannot run on this clip at all.")
else:
    p1 = SlowFastModelWrapper("training/slowfast_r50_rwf2000_v2.py", "training/epoch_14.pth", device="cpu")
    last_64 = np.stack(frames[-REQUIRED_RAW_FRAMES:])
    print(f"\nP1 score using LAST {REQUIRED_RAW_FRAMES} consecutive frames: {p1.predict(last_64):.4f}")
    first_64 = np.stack(frames[:REQUIRED_RAW_FRAMES])
    print(f"P1 score using FIRST {REQUIRED_RAW_FRAMES} consecutive frames: {p1.predict(first_64):.4f}")
    mid_start = max(0, len(frames)//2 - REQUIRED_RAW_FRAMES//2)
    mid_64 = np.stack(frames[mid_start:mid_start + REQUIRED_RAW_FRAMES])
    print(f"P1 score using MIDDLE {REQUIRED_RAW_FRAMES} consecutive frames: {p1.predict(mid_64):.4f}")
