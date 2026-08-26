import importlib.util
import sys

spec = importlib.util.find_spec("mmaction.models")
if spec is None or spec.origin is None:
    print("[error] Could not locate mmaction.models package on disk.")
    sys.exit(1)

init_path = spec.origin
print(f"[info] Found mmaction/models/__init__.py at: {init_path}")

with open(init_path, "r") as f:
    content = f.read()

old = "from .multimodal import *  # noqa: F401,F403"
guarded_marker = "try:\n    from .multimodal import *"

if guarded_marker in content:
    print("[skip] Already patched.")
elif old not in content:
    print(f"[warn] Expected import line not found in {init_path}")
    sys.exit(1)
else:
    new = (
        "try:\n"
        "    from .multimodal import *  # noqa: F401,F403\n"
        "except ImportError:\n"
        "    pass\n"
    )
    content = content.replace(old, new)
    with open(init_path, "w") as f:
        f.write(content)
    print("[ok] Patched: multimodal import now optional.")

import subprocess
result = subprocess.run(
    [sys.executable, "-c", "import mmaction.models; print(chr(39)+chr(39)+chr(39))"],
    capture_output=True, text=True,
)
print(result.stdout.strip() or result.stderr)
