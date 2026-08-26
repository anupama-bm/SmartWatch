"""
scripts/test_p2_single_clip.py

Quick sanity check — run P2 on one local video file and print the
frame-by-frame results, plus a final summary that explains WHY the score
was low/high (person counts detected, which rules fired) so you don't have
to scroll back through hundreds of lines to find that out yourself.

Usage:
    python scripts/test_p2_single_clip.py path/to/clip.mp4
    python scripts/test_p2_single_clip.py path/to/clip.mp4 --zone main_entrance --show
    python scripts/test_p2_single_clip.py path/to/clip.mp4 --quiet   (skip per-frame printing)
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `modules` imports work

from modules.violence import P2Detector
from modules.violence.visualize import draw_overlay
from modules.violence.pose_features import extract_joints, compute_angles


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P2 on a single video clip.")
    parser.add_argument("video_path", help="Path to a video file")
    parser.add_argument("--zone", default=None, help="Zone name for threshold overrides")
    parser.add_argument("--show", action="store_true", help="Show a live preview window with overlay")
    parser.add_argument("--quiet", action="store_true", help="Skip per-frame printing, show only the summary")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        print(f"ERROR: could not open '{args.video_path}'")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    detector = P2Detector(zone_name=args.zone, fps=fps)

    violent_frames = 0
    total_frames = 0
    peak_score = 0
    peak_frame_number = 0

    # --- Tracks WHY the score stayed low/high across the whole clip ---
    persons_seen_counter: Counter = Counter()   # how many frames had 0 / 1 / 2+ people detected
    reasons_seen_counter: Counter = Counter()    # which rule reasons ever fired, and how often
    frames_with_zero_people = 0
    highest_score_frames = []                     # every frame's (score, frame#, persons, reasons)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        total_frames += 1

        result = detector.predict_frame(frame)

        persons_seen_counter[result.persons] += 1
        if result.persons == 0:
            frames_with_zero_people += 1
        for reason in result.reason:
            reasons_seen_counter[reason] += 1

        if result.violence_score > peak_score:
            peak_score = result.violence_score
            peak_frame_number = result.frame_number

        highest_score_frames.append((result.violence_score, result.frame_number, result.persons, tuple(result.reason)))

        if result.prediction == "Violence":
            violent_frames += 1

        if not args.quiet:
            print(
                f"frame={result.frame_number:5d}  score={result.violence_score:3d}  "
                f"conf={result.confidence:.2f}  decision={result.prediction:12s}  "
                f"persons={result.persons}  reasons={result.reason}"
            )

        if args.show:
            people = detector.pose_detector.detect(frame)
            joints_list = [extract_joints(p) for p in people]
            angles_list = [compute_angles(j) for j in joints_list]
            overlay_frame = draw_overlay(frame, joints_list, angles_list, result)
            cv2.imshow("P2 Preview (press q to quit)", overlay_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    # Summary — explains WHY, not just what
    # ------------------------------------------------------------------
    print("\n================  SUMMARY  ================")
    print(f"Total frames processed: {total_frames}")
    print(f"Frames flagged Violence: {violent_frames} ({100 * violent_frames / max(1, total_frames):.1f}%)")
    print(f"Peak violence score: {peak_score}  (at frame {peak_frame_number})")

    print("\n--- How many people did MediaPipe detect, frame by frame? ---")
    for num_people in sorted(persons_seen_counter):
        count = persons_seen_counter[num_people]
        pct = 100 * count / max(1, total_frames)
        print(f"  {num_people} person(s) detected: {count} frames ({pct:.1f}%)")

    if frames_with_zero_people > total_frames * 0.3:
        print(
            "\n  WARNING: MediaPipe failed to detect anyone in a large chunk of frames.\n"
            "    This usually means: video too dark/blurry, people too small/far from camera,\n"
            "    or heavy motion blur. This alone can explain a low score, since no person =\n"
            "    no rules can fire at all."
        )

    two_plus_pct = 100 * sum(v for k, v in persons_seen_counter.items() if k >= 2) / max(1, total_frames)
    if two_plus_pct < 20:
        print(
            f"\n  NOTE: Only {two_plus_pct:.1f}% of frames had 2+ people detected.\n"
            "    Several rules (fast_strike, closing_fast) ONLY fire when 2 people are visible\n"
            "    at once. If your video mostly shows 1 person (attacker filling the frame, or\n"
            "    the other person off-screen/occluded), those rules can never trigger — which\n"
            "    would explain a capped, lower-than-expected score."
        )

    print("\n--- Which rules fired at least once, and how often? ---")
    if reasons_seen_counter:
        for reason, count in reasons_seen_counter.most_common():
            print(f"  \"{reason}\" -- fired on {count} frame(s)")
    else:
        print("  None. No rule fired on any frame in this clip.")
        print(
            "  This means: either the movement never crossed ANY rule's threshold, or\n"
            "  MediaPipe wasn't detecting people/joints reliably enough for rules to evaluate."
        )

    print("\n--- Top 5 highest-scoring frames (score, frame#, persons, reasons) ---")
    for score, frame_num, persons, reasons in sorted(highest_score_frames, reverse=True)[:5]:
        print(f"  score={score:3d}  frame={frame_num:5d}  persons={persons}  reasons={list(reasons)}")

    print("\n=============================================")


if __name__ == "__main__":
    main()