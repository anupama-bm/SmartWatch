# test_slowfast.py
import sys
sys.path.insert(0, ".")  # so `modules` is importable

import cv2
import numpy as np

from modules.slowfast_model import SlowFastModelWrapper, REQUIRED_RAW_FRAMES

print("Required raw frames per clip:", REQUIRED_RAW_FRAMES)


def load_video_frames(video_path, num_frames=REQUIRED_RAW_FRAMES, size=224):
    """
    Reads a video file and returns exactly `num_frames` frames, evenly
    spaced across the whole video, resized to (size, size).

    NOTE: frames are kept in BGR order (OpenCV's default) on purpose —
    SlowFastModelWrapper.predict() expects raw BGR frames and does its
    own BGR->RGB conversion internally. Do NOT convert color here, or
    the colors get flipped twice and end up wrong again.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        raise RuntimeError(f"Video has no readable frames: {video_path}")

    # Pick evenly spaced frame indices across the whole clip
    indices = np.linspace(0, total_frames - 1, num_frames).astype(int)

    frames = []
    current_idx = 0
    next_wanted = iter(indices)
    wanted = next(next_wanted, None)

    while wanted is not None:
        ret, frame = cap.read()
        if not ret:
            break
        if current_idx == wanted:
            frame = cv2.resize(frame, (size, size))
            # BGR->RGB conversion intentionally NOT done here.
            # slowfast_model.py's predict() does it for us.
            frames.append(frame)
            wanted = next(next_wanted, None)
        current_idx += 1

    cap.release()

    # If the video was shorter than expected and we came up short,
    # pad by repeating the last frame so shapes still line up.
    while len(frames) < num_frames:
        frames.append(frames[-1])

    return np.array(frames, dtype=np.uint8)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_slowfast.py <path_to_video.mp4>")
        sys.exit(1)

    video_path = sys.argv[1]

    wrapper = SlowFastModelWrapper(
        config_path="training/slowfast_r50_rwf2000_v2.py",
        checkpoint_path="training/epoch_14.pth",
        device="cpu",
    )
    print("Model loaded successfully.")

    print(f"Reading frames from: {video_path}")
    frames = load_video_frames(video_path)
    print("Frame array shape:", frames.shape)

    score = wrapper.predict(frames)
    print(f"Predicted Fight-class probability for '{video_path}':", score)