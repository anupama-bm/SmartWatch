import sys
sys.path.insert(0, r"C:\Users\lenovo\Desktop\SmartWatch")

from modules.pose_violence_detector import PoseViolenceDetector

video_path = r"data\videos\cam_7adaadbc\8a0ead8a7087487bb8ebe50fac9eccda.mp4"

p2 = PoseViolenceDetector(model_path="yolov8n-pose.pt", threshold=0.90, temporal_window=8)
result = p2.detect_video(video_path, sample_fps=6)

print("=== P2 full breakdown for this video ===")
print("violence_detected:", result.violence_detected)
print("confidence:", result.confidence)
print("arm_extension:", result.arm_extension)
print("wrist_velocity:", result.wrist_velocity)
print("proximity:", result.proximity)
print("torso_lean:", result.torso_lean)
print("elbow_raise:", result.elbow_raise)
print("n_persons:", result.n_persons)
print("frames_analysed:", len(result.frame_scores))
