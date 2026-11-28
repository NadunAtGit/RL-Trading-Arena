"""Import this first in any experiment script to make the starter kit (Assignment/) importable.

    import kit_path  # noqa: F401
    from eval_harness import run_bandit_eval
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KIT_DIR = ROOT / "Assignment"
for p in (KIT_DIR, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
