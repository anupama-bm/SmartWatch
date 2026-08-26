import sys
sys.path.insert(0, r"C:\Users\lenovo\Desktop\SmartWatch")

video_path = r"data\videos\cam_c59f6fc1\ec2413c9e56d402dab0c0617cc8d31ff.mp4"

print("=== P3 (pose MLP) raw score on today upload ===")
from modules.violence_detector_p3 import P3ViolenceDetector
p3 = P3ViolenceDetector(model_dir="training")
result_p3 = p3.predict(video_path)
print(result_p3)

print()
print("=== P2 (pose rules) raw score on today upload ===")
from modules.pose_violence_detector import PoseViolenceDetector
p2 = PoseViolenceDetector(model_path="yolov8n-pose.pt", threshold=0.90, temporal_window=8)
result_p2 = p2.detect_video(video_path, sample_fps=6)
print("violence_detected:", result_p2.violence_detected)
print("confidence:", result_p2.confidence)
print("arm_extension:", result_p2.arm_extension)
print("wrist_velocity:", result_p2.wrist_velocity)
print("proximity:", result_p2.proximity)
print("torso_lean:", result_p2.torso_lean)
print("elbow_raise:", result_p2.elbow_raise)
print("n_persons:", result_p2.n_persons)
print("frames_analysed:", len(result_p2.frame_scores))

