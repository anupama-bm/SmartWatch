# scripts/patch_mmaction.py — run once after pip install
import mmaction
import os

init_path = os.path.join(os.path.dirname(mmaction.__file__), '__init__.py')
with open(init_path) as f:
    content = f.read()
content = content.replace(
    "mmcv_maximum_version = '2.2.0'",
    "mmcv_maximum_version = '2.3.0'"
)
with open(init_path, 'w') as f:
    f.write(content)

# also patch the broken multimodal import
models_init = os.path.join(os.path.dirname(mmaction.__file__), 'models', '__init__.py')
with open(models_init) as f:
    content = f.read()
content = content.replace(
    "from .multimodal import *  # noqa: F401,F403",
    "try:\n    from .multimodal import *  # noqa: F401,F403\nexcept ImportError:\n    pass"
)
with open(models_init, 'w') as f:
    f.write(content)

print("mmaction2 patched successfully.")