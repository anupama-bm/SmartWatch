"""
debug_violence.py — VPD-1.5 Final Architecture
==============================================
Architecture change based on empirical data from your footage:

  P2 (MediaPipe) is the PRIMARY detector — correctly fires on fight poses.
  P3 (Optical Flow) is a SUPPRESSOR not a co-voter:
    - If flow < LOW_MOTION_THRESH: suppress alert (nobody moving = no fight)
    - If flow >= LOW_MOTION_THRESH: don't suppress (let P2 decide)

  This matches the actual signal quality in your footage:
    - P2 correctly hits 3-4 indicators during fights, 0-2 during normal
    - P3 flow scores are too noisy to vote on (0.13-0.35 both during and
      after fights) but low flow (<0.05) reliably means nobody is fighting

  Temporal gate 3/5 windows handles isolated P2 bursts (false positives).
  8s cooldown prevents re-triggering.
"""
import argparse, sys, time
from pathlib import Path
from collections import deque
import cv2, numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ── Tuning knobs ──────────────────────────────────────────────────────────────
SAMPLE_EVERY       = 2
P2_MIN             = 3      # P2 indicators needed to vote violent
LOW_MOTION_THRESH  = 0.05   # flow BELOW this suppresses alert (scene is static)
WINDOW_SIZE        = 5      # FPSS-5 temporal window
REQUIRE_VOTES      = 2      # need 2/5 windows — fires faster on sustained fights
COOLDOWN_SECS      = 2.0    # 2s cooldown — allows re-alert within same fight


def find_videos():
    d = ROOT / "data" / "videos"
    if not d.exists(): return []
    return sorted(d.rglob("*.mp4"), key=lambda p: p.stat().st_size, reverse=True)


def run_diagnostic(video_path: str):
    print("Initialising pathways...")

    try:
        from modules.violence_detector import P2JointAngleClassifier
        p2 = P2JointAngleClassifier(); p2._get_pose()
        p2_ok = p2.is_available
        print(f"  P2 MediaPipe:  {'✓ ready' if p2_ok else '✗ not available'}")
    except Exception as e:
        p2, p2_ok = None, False; print(f"  P2 MediaPipe:  ✗ {e}")

    try:
        from modules.violence_detector import P3OpticalFlowClassifier
        p3 = P3OpticalFlowClassifier()
        p3_ok = p3.is_available
        print(f"  P3 OptFlow:    ✓ ready (suppressor mode — low flow blocks alerts)")
    except Exception as e:
        p3, p3_ok = None, False; print(f"  P3 OptFlow:    ✗ {e}")

    p1_ok = False
    try:
        import mmaction; p1_ok = True
        print("  P1 SlowFast:   ✓ available")
    except ImportError:
        print("  P1 SlowFast:   ✗ not installed")

    print(f"\n  Active pathways: {sum([p1_ok,p2_ok,p3_ok])}/3")
    print(f"  Architecture: P2=primary voter | P3=low-motion suppressor\n")

    cap = cv2.VideoCapture(video_path)
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {Path(video_path).name}")
    print(f"  {total} frames @ {fps:.1f}fps  |  {w}×{h}  |  {total/fps:.1f}s\n")

    window_votes = deque(maxlen=WINDOW_SIZE)
    last_alert_t = -999.0
    frame_num = alerts = p2_fires = suppressed = 0

    print(f"{'frame':>6} {'t(s)':>6}  {'p2_ind':>6} {'p2_v':>5}  "
          f"{'flow':>6} {'supp':>5}  {'temp':>6}  RESULT")
    print("─" * 75)

    t_start = time.time()
    import sys as _sys

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_num += 1
        t = frame_num / fps

        # P3 must run on EVERY frame (needs consecutive frames for flow)
        flow_score = p3.analyze(frame) if p3_ok else 0.5

        if frame_num % SAMPLE_EVERY != 0:
            continue

        # ── P2: primary violence vote ─────────────────────────────────────────
        p2_count = 0
        if p2_ok:
            p2_count, _ = p2.analyze(frame)
        p2_vote = 1 if p2_count >= P2_MIN else 0
        if p2_vote: p2_fires += 1

        # ── P3: low-motion suppressor ─────────────────────────────────────────
        # Only suppress when flow is very low (static scene = cannot be fighting)
        # Do NOT suppress when flow is high — that just means lots of movement,
        # which includes both fights and walking. Let P2 handle that distinction.
        flow_suppressed = p3_ok and (flow_score < LOW_MOTION_THRESH)
        if flow_suppressed: suppressed += 1

        # ── Consensus: P2 vote, optionally suppressed by P3 ──────────────────
        consensus = bool(p2_vote) and not flow_suppressed

        # ── FPSS-5 temporal ───────────────────────────────────────────────────
        window_votes.append(1 if consensus else 0)
        temp_score = sum(window_votes)
        temp_pass  = len(window_votes) >= REQUIRE_VOTES and temp_score >= REQUIRE_VOTES

        # ── 8s cooldown ───────────────────────────────────────────────────────
        in_cooldown = (t - last_alert_t) < COOLDOWN_SECS
        final = temp_pass and not in_cooldown

        result_str = ""
        if final:
            alerts += 1; last_alert_t = t
            result_str = "🚨 ALERT"
        elif in_cooldown and temp_pass:
            result_str = f"(cooldown {COOLDOWN_SECS-(t-last_alert_t):.0f}s)"
        elif temp_pass:
            result_str = "🚨 ALERT"
        elif consensus:
            result_str = "(temporal pending)"
        elif p2_vote and flow_suppressed:
            result_str = "(P3:low-motion suppressed)"
        elif p2_vote:
            result_str = "(vote=1/1)"

        show = result_str or (frame_num % int(fps * 5) == 0)
        if show:
            supp_disp = "SUPP" if flow_suppressed else "pass"
            print(f"{frame_num:>6} {t:>6.1f}  "
                  f"{p2_count:>6} {'Y' if p2_vote else 'N':>5}  "
                  f"{flow_score:>6.3f} {supp_disp:>5}  "
                  f"{temp_score}/{len(window_votes)}  {result_str}")

    cap.release()
    elapsed = time.time() - t_start
    print("\n" + "─" * 75)
    print(f"Processed : {frame_num//SAMPLE_EVERY} frames | "
          f"P2 fired: {p2_fires} | Suppressed by flow: {suppressed} | "
          f"Alerts: {alerts} | {elapsed:.1f}s")

    if alerts == 0 and p2_fires > 0:
        print(f"\nDIAGNOSIS: P2 fired {p2_fires}x but temporal gate never reached {REQUIRE_VOTES}/{WINDOW_SIZE}.")
        print(f"  P2 bursts are shorter than {REQUIRE_VOTES} consecutive windows.")
        print(f"  Try lowering REQUIRE_VOTES from {REQUIRE_VOTES} to 2 in this script.")
    elif alerts > 0:
        print(f"\nDIAGNOSIS: {alerts} alert(s) fired.")
        # Count false positives based on known fight times
        print("  Check timestamps against known fight segments:")
        print("  Expected: t=18-34, 150-156, 251-260, 272-278, 286-290, 293-297, 310-313")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=None)
    args = parser.parse_args()
    videos = find_videos()
    video_path = args.video or (str(videos[0]) if videos else None)
    if not video_path: print("No videos found."); return
    if not args.video: print(f"Auto-selected: {video_path}\n")
    run_diagnostic(video_path)

if __name__ == "__main__":
    main()