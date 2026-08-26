# test_yolo_pose.py
from ultralytics import YOLO
import numpy as np

model = YOLO("yolov8n-pose.pt")
dummy = np.zeros((480, 640, 3), dtype="uint8")
results = model(dummy, verbose=False)
print("YOLOv8-Pose loaded and ran successfully.")
print("Keypoints shape for dummy frame:", results[0].keypoints.xy.shape)