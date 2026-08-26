"""
p3_generalization_patch.py
==========================
Fixes two problems that prevent violence detection from working on any video:

PROBLEM 1 — P3 abstains when YOLOv8 can't detect a person (returns n/a).
  When P3 returns -1.0 (no person detected), it's excluded from the vote.
  This leaves only P2 voting, which is the broken single-pathway state.
  FIX: When P3 is loaded/trained but returns -1.0 (no person detected),
  treat it as a CONFIDENT NON-VIOLENT vote (score=0.0), not abstention.
  Reasoning: if YOLOv8-Pose can't find a person in the frame, there is
  almost certainly no fight happening. This is valid signal, not missing data.

PROBLEM 2 — P3 MLP trained on 166 samples from one camera won't generalise.
  FIX: Download RWF-2000 (2000 real CCTV fight clips, multiple cameras)
  and retrain. Instructions printed at the end of this script.

Run from ~/Downloads/smartwatch/:
    python p3_generalization_patch.py
"""

import re
import sys
import shutil
from pathlib import Path
from datetime import datetime

TARGET = Path("modules/violence_detector.py")

if not TARGET.exists():
    print(f"ERROR: {TARGET} not found. Run from ~/Downloads/smartwatch/")
    sys.exit(1)

src = TARGET.read_text()

if "P3_GENERALIZATION_PATCH" in src:
    print("Patch already applied — nothing to do.")
    sys.exit(0)

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
backup = TARGET.with_suffix(f".pre_gen_patch_{ts}.py")
shutil.copy(TARGET, backup)
print(f"Backup saved → {backup.name}")

# ═══════════════════════════════════════════════════════════════════════════
# PATCH — FPSSGate.apply(): change P3 -1.0 from "exclude" to "vote 0"
# when P3 model IS available (loaded + trained) but just can't see a person.
#
# BEFORE:
#   if p3_available and p3_adj >= 0:
#       available_votes.append(1 if p3_adj >= p3_threshold else 0)
#   else:
#       checks.append("P3:excluded(unavailable)")
#
# AFTER:
#   if p3_available:
#       if p3_score < 0:   # YOLOv8 found no person → treat as non-violent
#           available_votes.append(0)
#           checks.append("P3:no_person_detected→vote_nonviolent")
#       else:
#           available_votes.append(1 if p3_adj >= p3_threshold else 0)
#   else:
#       checks.append("P3:excluded(model_unavailable)")
# ═══════════════════════════════════════════════════════════════════════════

OLD_P3_VOTE = '''        if p3_available and p3_adj >= 0:
            available_votes.append(1 if p3_adj >= p3_threshold else 0)
        else:
            checks.append("P3:excluded(unavailable)")'''

NEW_P3_VOTE = '''        # P3_GENERALIZATION_PATCH
        if p3_available:
            if p3_score < 0:
                # YOLOv8-Pose found no person in frame.
                # Original code excluded P3 entirely, falling back to P2-only
                # voting (the broken single-pathway state).
                # FIX: treat no-person-detected as a confident non-violent vote.
                # If YOLOv8 can't find a person, there is almost certainly no
                # fight. This is valid signal, not missing data.
                available_votes.append(0)
                checks.append("P3:no_person_detected→vote_nonviolent")
            else:
                available_votes.append(1 if p3_adj >= p3_threshold else 0)
        else:
            checks.append("P3:excluded(model_unavailable)")'''

if OLD_P3_VOTE not in src:
    print("ERROR: Could not find P3 vote block to patch.")
    print("The violence_detector.py may have been modified. Check manually.")
    sys.exit(1)

src = src.replace(OLD_P3_VOTE, NEW_P3_VOTE, 1)
TARGET.write_text(src)

print("✅  Patch applied — P3 no-person-detected now votes non-violent")
print()
print("Effect on false positives:")
print("  t=92s, 105s, 112s, 115s, 122s — P3 was returning n/a (excluded).")
print("  Now P3 votes 0 (non-violent). Since P2 and P3 must both agree,")
print("  these P2-only bursts will be blocked. ✓")
print()
print("Effect on true positives (t=18-34s fight):")
print("  During the fight, P3 was returning 1.00 (confident violent).")
print("  No change — those frames still fire correctly. ✓")
print()

# ═══════════════════════════════════════════════════════════════════════════
# INSTRUCTIONS: Train on RWF-2000 for real generalisation
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("FOR GENERALISATION TO ANY VIDEO — Train P3 on RWF-2000")
print("=" * 70)
print()
print("The PRD specifies RWF-2000 + UCF-Crime for P3 training.")
print("RWF-2000 has 2000 real CCTV fight clips from many cameras/angles.")
print("A model trained on it will work on any camera, not just yours.")
print()
print("Step 1 — Download RWF-2000 (requires Google account):")
print("  https://github.com/mchengny/RWF2000")
print("  Request access → download → extract to data/rwf2000/")
print("  Structure: data/rwf2000/fight/*.avi  +  data/rwf2000/noFight/*.avi")
print()
print("Step 2 — Install av for video reading:")
print("  pip install av")
print()
print("Step 3 — Run the RWF-2000 trainer (creates a new script):")
print("  python training/train_vpd_rwf2000.py")
print()
print("For now, run debug_violence.py to verify the n/a patch works:")
print("  python debug_violence.py")
print()
print("Expected: FPs at t=92, 105, 112, 115, 122s should now be suppressed")
print("because P3 votes non-violent (no person detected) on those frames.")