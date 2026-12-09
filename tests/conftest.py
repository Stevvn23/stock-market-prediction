"""
Shared test setup.

The scripts live in src/<area>/ and import each other by plain module name (predict.py does
`from baseline_vol import ...`), so those folders go on sys.path here.

predict.py imports keras at module level. None of these tests loads a model (they replace predict_seeds), so when
keras is not installed a stand-in module is used. That keeps the test job light: no TensorFlow download.
"""

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

for sub in ("src/data", "src/features", "src/models"):
    path = str(ROOT / sub)
    if path not in sys.path:
        sys.path.insert(0, path)

try:
    import keras  # noqa: F401
except ImportError:
    sys.modules["keras"] = types.ModuleType("keras")
