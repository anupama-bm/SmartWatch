# test_full_pipeline.py
from modules.analysis_engine import _run_p3_on_file
from modules.slowfast_model import SlowFastModelWrapper, REQUIRED_RAW_FRAMES
import cv2
import numpy as np

video_path = "mmaction2/demo/demo.mp4"  # swap for a real video once you have one

# Test P3 (whole-video)
p3_result = _run_p3_on_file(video_path)
print("P3 result:", p3_result)

# Test P1 (sliding window) on the same file
p1 = SlowFastModelWrapper("training/slowfast_r50_rwf2000_v2.py", "training/epoch_14.pth", device="cpu")
cap = cv2.VideoCapture(video_path)
frames = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frames.append(frame)
cap.release()
frames = np.stack(frames[:REQUIRED_RAW_FRAMES]) if len(frames) >= REQUIRED_RAW_FRAMES else None
if frames is not None:
    p1_score = p1.predict(frames)
    print("P1 (Fight-class probability):", p1_score)
else:
    print("Not enough frames for P1 (need", REQUIRED_RAW_FRAMES, ")")