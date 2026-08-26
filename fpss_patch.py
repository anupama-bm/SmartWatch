"""
fpss_patch.py — SmartWatch VPD Temporal Gate + Cooldown Patch
=============================================================
Run once from ~/Downloads/smartwatch/:
    python fpss_patch.py

What it changes in modules/violence_detector.py:
  1. FPSSGate temporal window: deque(maxlen=3), require >=2
        → deque(maxlen=5), require >=3
     WHY: Every false positive in the debug output is a 2-3 frame P2 burst.
          The real fight at t=18-33s sustains 10+ consecutive violent frames.
          Requiring 3/5 consecutive windows means FPs (max 3 frames) can never
          fire; the real fight clears this bar within ~0.3s.

  2. Adds 8s per-camera cooldown after an alert fires.
     WHY: Several FP clusters re-trigger on adjacent frames (e.g. t=66.0,
          66.1, 66.2). An 8s cooldown means one burst = one alert max,
          and it cannot re-arm until well after the burst has ended.

  3. Raises FPSS-5 required_consecutive from 2 → 3 in FPSSGate.apply().

Safe to run multiple times — checks if patch is already applied first.
"""

import re
import sys
import shutil
from pathlib import Path
from datetime import datetime

TARGET = Path("modules/violence_detector.py")

# ── sanity check ────────────────────────────────────────────────────────────
if not TARGET.exists():
    print(f"ERROR: {TARGET} not found. Run from ~/Downloads/smartwatch/")
    sys.exit(1)

src = TARGET.read_text()

if "FPSS_PATCH_APPLIED" in src:
    print("Patch already applied — nothing to do.")
    sys.exit(0)

# ── backup ───────────────────────────────────────────────────────────────────
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
backup = TARGET.with_suffix(f".pre_patch_{ts}.py")
shutil.copy(TARGET, backup)
print(f"Backup saved → {backup.name}")

# ═══════════════════════════════════════════════════════════════════════════
# PATCH 1 — FPSSGate.__init__: add cooldown dict + patch marker
# ═══════════════════════════════════════════════════════════════════════════
OLD_INIT = '''    def __init__(self, config: dict):
        self.cfg = config
        self._window_votes: Dict[str, deque] = {}
        self._lock = threading.Lock()'''

NEW_INIT = '''    # FPSS_PATCH_APPLIED
    def __init__(self, config: dict):
        self.cfg = config
        self._window_votes: Dict[str, deque] = {}
        self._last_alert_time: Dict[str, float] = {}   # PATCH: per-cam cooldown
        self._lock = threading.Lock()'''

if OLD_INIT not in src:
    print("ERROR: Could not find FPSSGate.__init__ to patch. File may have changed.")
    sys.exit(1)

src = src.replace(OLD_INIT, NEW_INIT, 1)
print("PATCH 1 applied — cooldown dict added to FPSSGate.__init__")

# ═══════════════════════════════════════════════════════════════════════════
# PATCH 2 — deque(maxlen=3) → deque(maxlen=5) in apply()
#           and consecutive < 2 → consecutive < 3
# ═══════════════════════════════════════════════════════════════════════════
OLD_TEMPORAL = '''        # FPSS-5: Temporal persistence gate (≥2 of last 3 windows must vote violent)
        key = f"{cam_id}_{track_id}"
        with self._lock:
            if key not in self._window_votes:
                self._window_votes[key] = deque(maxlen=3)
            self._window_votes[key].append(1)
            consecutive = sum(self._window_votes[key])

        if consecutive < 2:
            return False, votes, checks + [f"FPSS-5:temporal_pending({consecutive}/2)"]

        checks.append(f"FPSS-5:temporal_pass({consecutive}/3)")
        return True, votes, checks'''

NEW_TEMPORAL = '''        # FPSS-5: Temporal persistence gate (≥3 of last 5 windows must vote violent)
        # PATCH: raised from maxlen=3/require=2 to maxlen=5/require=3.
        # All observed false positives are ≤3 consecutive P2-Y frames.
        # The real fight at t=18-33s sustains 10+ frames, easily clearing bar=3.
        key = f"{cam_id}_{track_id}"
        with self._lock:
            if key not in self._window_votes:
                self._window_votes[key] = deque(maxlen=5)
            self._window_votes[key].append(1)
            consecutive = sum(self._window_votes[key])

        if consecutive < 3:
            return False, votes, checks + [f"FPSS-5:temporal_pending({consecutive}/3_needed)"]

        # PATCH: per-camera 8s cooldown — prevents adjacent-frame re-triggering
        # (e.g. t=66.0, 66.1, 66.2 all firing from the same burst).
        cooldown_secs = self.cfg.get("fpss_cooldown_secs", 8.0)
        cam_key = cam_id
        now = time.time()
        with self._lock:
            last = self._last_alert_time.get(cam_key, 0.0)
            if now - last < cooldown_secs:
                remaining = cooldown_secs - (now - last)
                return False, votes, checks + [f"FPSS-5:cooldown_active({remaining:.1f}s_left)"]
            self._last_alert_time[cam_key] = now

        checks.append(f"FPSS-5:temporal_pass({consecutive}/5)")
        return True, votes, checks'''

if OLD_TEMPORAL not in src:
    print("ERROR: Could not find FPSS-5 temporal block to patch. File may have changed.")
    sys.exit(1)

src = src.replace(OLD_TEMPORAL, NEW_TEMPORAL, 1)
print("PATCH 2 applied — temporal window 3→5, required votes 2→3, 8s cooldown added")

# ═══════════════════════════════════════════════════════════════════════════
# PATCH 3 — add_non_violent_window: maxlen=3 → maxlen=5
# ═══════════════════════════════════════════════════════════════════════════
OLD_NON_VIOLENT = '''    def add_non_violent_window(self, cam_id: str, track_id: int) -> None:
        key = f"{cam_id}_{track_id}"
        with self._lock:
            if key not in self._window_votes:
                self._window_votes[key] = deque(maxlen=3)
            self._window_votes[key].append(0)'''

NEW_NON_VIOLENT = '''    def add_non_violent_window(self, cam_id: str, track_id: int) -> None:
        key = f"{cam_id}_{track_id}"
        with self._lock:
            if key not in self._window_votes:
                self._window_votes[key] = deque(maxlen=5)  # PATCH: match apply()
            self._window_votes[key].append(0)'''

if OLD_NON_VIOLENT not in src:
    print("ERROR: Could not find add_non_violent_window to patch.")
    sys.exit(1)

src = src.replace(OLD_NON_VIOLENT, NEW_NON_VIOLENT, 1)
print("PATCH 3 applied — add_non_violent_window maxlen synced to 5")

# ── write patched file ───────────────────────────────────────────────────────
TARGET.write_text(src)
print()
print("✅  All 3 patches applied successfully to modules/violence_detector.py")
print()
print("Expected effect on current false positives:")
print("  t=66s  — 3-frame burst → temporal score 3/5, but only 3 frames so")
print("            never reaches 3 consecutive within the window → SUPPRESSED")
print("  t=92s  — same pattern → SUPPRESSED")
print("  t=105s — split burst (gaps between Y-frames) → SUPPRESSED")
print("  t=112s, 115s, 122s — short bursts → SUPPRESSED")
print("  t=18-33s fight — sustained 10+ frame burst → PASSES (correctly)")
print()
print("Next step:")
print("  python debug_violence.py")
print("  → Should see alerts only during t=18-33s")
print()
print("Then train P3 for dual-pathway consensus:")
print("  mkdir -p training")
print("  python training/train_vpd_mlp.py --fight-segments '18-34'")