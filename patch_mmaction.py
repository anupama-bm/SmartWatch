"""
patch_mmaction.py — one-time setup script.

MMAction2 hardcodes an assertion in mmaction/__init__.py requiring
mmcv < 2.2.0. On Windows, the only prebuilt (non-source-build) wheel
available is mmcv==2.2.0 exactly, so we relax that ceiling to 2.3.0.

Note: this script deliberately does NOT `import mmaction` directly,
because mmaction/__init__.py itself raises the assertion we're trying
to patch — importing it would crash before we ever got to fix it.
Instead we locate the package on disk via importlib.util.find_spec(),
which finds the file without executing its code.

Run once, after installing mmaction2:
    python patch_mmaction.py
"""
import importlib.util
import os
import subprocess
import sys

spec = importlib.util.find_spec("mmaction")
if spec is None or spec.origin is None:
    print("[error] Could not locate the 'mmaction' package on disk. "
          "Is it installed in this environment?")
    sys.exit(1)

init_path = spec.origin  # path to mmaction/__init__.py
print(f"[info] Found mmaction package at: {init_path}")

with open(init_path, "r") as f:
    content = f.read()

if "mmcv_maximum_version = '2.3.0'" in content:
    print("[skip] Already patched.")
else:
    old = "mmcv_maximum_version = '2.2.0'"
    if old not in content:
        print(f"[warn] Expected string not found in {init_path} — "
              "mmaction2 version may differ from what this script expects. "
              "Open the file and check the mmcv_maximum_version line manually.")
        sys.exit(1)
    content = content.replace(old, "mmcv_maximum_version = '2.3.0'")
    with open(init_path, "w") as f:
        f.write(content)
    print("[ok] Patched mmcv_maximum_version: 2.2.0 -> 2.3.0")

# Verify in a fresh subprocess (current process may have partial import state)
result = subprocess.run(
    [sys.executable, "-c", "import mmaction; print('mmaction', mmaction.__version__, 'imports OK')"],
    capture_output=True, text=True,
)
if result.returncode == 0:
    print(f"[verify] {result.stdout.strip()}")
else:
    print("[verify] FAILED — mmaction still does not import cleanly:")
    print(result.stderr)
    sys.exit(1)