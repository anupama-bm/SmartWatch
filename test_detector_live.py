"""
test_detector_live.py — Run this directly to verify the detector works.

    python test_detector_live.py

It creates a synthetic fight video (person throwing rapid punches),
runs PoseViolenceDetector on it, and prints the result.
If it prints VIOLENCE DETECTED — the detector works.
If it prints "no violence" — there is a real problem to debug.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import tempfile
import time

def make_fight_video(path: str, n_frames: int = 60, fps: int = 15):
    """
    Draw two stick figures. One throws rapid punches at the other.
    YOLOv8-pose will pick up the skeleton and the detector will score it.
    We use actual pixel-drawn figures so YOLO has something real to detect.
    """
    h, w = 480, 640
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, fps, (w, h))

    for i in range(n_frames):
        frame = np.ones((h, w, 3), dtype=np.uint8) * 200  # light grey background

        t = i / fps  # time in seconds
        punch_phase = (i % 10) / 10.0  # cycles 0→1 every 10 frames

        # ── Person A (attacker, left side) ──
        ax, ay = 200, 180  # torso centre

        # Head
        cv2.circle(frame, (ax, ay - 60), 25, (80, 60, 50), -1)

        # Torso
        cv2.line(frame, (ax, ay - 35), (ax, ay + 50), (80, 60, 50), 6)

        # Left arm — static guard
        cv2.line(frame, (ax, ay - 20), (ax - 40, ay + 10), (80, 60, 50), 5)
        cv2.line(frame, (ax - 40, ay + 10), (ax - 50, ay - 10), (80, 60, 50), 5)

        # Right arm — PUNCHING (rapid extension toward person B)
        if punch_phase < 0.5:
            # arm extending: wrist moves from shoulder toward target
            extend = punch_phase * 2.0  # 0→1
        else:
            # arm retracting
            extend = (1.0 - punch_phase) * 2.0

        shoulder = (ax + 20, ay - 20)
        # Wrist travels 120px to the right when fully extended
        wrist_x = int(ax + 20 + extend * 130)
        wrist_y = ay - 10
        elbow_x = int(ax + 20 + extend * 65)
        elbow_y = ay
        cv2.line(frame, shoulder, (elbow_x, elbow_y), (80, 60, 50), 5)
        cv2.line(frame, (elbow_x, elbow_y), (wrist_x, wrist_y), (80, 60, 50), 5)
        # Fist
        cv2.circle(frame, (wrist_x, wrist_y), 8, (50, 40, 30), -1)

        # Legs
        cv2.line(frame, (ax, ay + 50), (ax - 20, ay + 110), (80, 60, 50), 5)
        cv2.line(frame, (ax, ay + 50), (ax + 20, ay + 110), (80, 60, 50), 5)

        # ── Person B (victim, right side) ──
        bx, by = 370, 180

        # Head — jolts slightly when punched
        jolt = int(8 * max(0, extend - 0.7)) if punch_phase < 0.5 else 0
        cv2.circle(frame, (bx + jolt, by - 60), 25, (50, 80, 120), -1)

        # Torso
        cv2.line(frame, (bx, by - 35), (bx, by + 50), (50, 80, 120), 6)

        # Arms in defensive posture
        cv2.line(frame, (bx, by - 20), (bx + 30, by + 5), (50, 80, 120), 5)
        cv2.line(frame, (bx + 30, by + 5), (bx + 20, by - 20), (50, 80, 120), 5)
        cv2.line(frame, (bx, by - 20), (bx - 25, by + 5), (50, 80, 120), 5)
        cv2.line(frame, (bx - 25, by + 5), (bx - 15, by - 15), (50, 80, 120), 5)

        # Legs
        cv2.line(frame, (bx, by + 50), (bx - 20, by + 110), (50, 80, 120), 5)
        cv2.line(frame, (bx, by + 50), (bx + 20, by + 110), (50, 80, 120), 5)

        # Distance indicator
        dist_px = bx - wrist_x
        cv2.putText(frame, f"Frame {i:03d}  punch_ext={extend:.2f}  gap={dist_px}px",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1)

        out.write(frame)

    out.release()
    print(f"Synthetic fight video written: {path} ({n_frames} frames @ {fps}fps)")


def run_test():
    print("=" * 60)
    print("PoseViolenceDetector — live smoke test")
    print("=" * 60)

    # 1. Create synthetic fight video
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False, prefix="fight_test_")
    tmp.close()
    make_fight_video(tmp.name, n_frames=90, fps=15)

    # 2. Run detector
    print("\nLoading PoseViolenceDetector...")
    try:
        from modules.pose_violence_detector import PoseViolenceDetector
    except ImportError:
        print("ERROR: Cannot import PoseViolenceDetector.")
        print("Make sure modules/pose_violence_detector.py exists.")
        return

    detector = PoseViolenceDetector(
        model_path="yolov8n-pose.pt",
        threshold=0.35,   # lower threshold for synthetic test
        temporal_window=8,
    )

    print("Running detection on fight video...")
    t0 = time.time()
    result = detector.detect_video(tmp.name, sample_fps=6)
    elapsed = time.time() - t0

    os.unlink(tmp.name)

    # 3. Print results
    print(f"\n{'=' * 60}")
    print(f"RESULT: {'🚨 VIOLENCE DETECTED' if result.violence_detected else '✗ No violence detected'}")
    print(f"{'=' * 60}")
    print(f"  Confidence:      {result.confidence:.4f}  (threshold=0.35)")
    print(f"  Arm extension:   {result.arm_extension:.4f}")
    print(f"  Wrist velocity:  {result.wrist_velocity:.4f}")
    print(f"  Proximity:       {result.proximity:.4f}")
    print(f"  Torso lean:      {result.torso_lean:.4f}")
    print(f"  Elbow raise:     {result.elbow_raise:.4f}")
    print(f"  Persons found:   {result.n_persons}")
    print(f"  Frames scored:   {len(result.frame_scores)}")
    if result.frame_scores:
        print(f"  Score range:     {min(result.frame_scores):.3f} – {max(result.frame_scores):.3f}")
    print(f"  Time taken:      {elapsed:.1f}s")

    if not result.violence_detected:
        print("\n⚠  The synthetic video was NOT detected as violent.")
        print("   This usually means yolov8n-pose.pt found 0 persons in the frames.")
        print("   Check that yolov8n-pose.pt is in the project root.")
        print(f"   Persons detected: {result.n_persons}")
        if result.n_persons == 0:
            print("\n   DIAGNOSIS: YOLO found no people. The stick figures may be too")
            print("   simple for the model. Try uploading a REAL fight video instead.")

    print()


if __name__ == "__main__":
    run_test()