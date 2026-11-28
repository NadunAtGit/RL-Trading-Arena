"""Makes the starter kit in Assignment/ importable when running pytest from the repo root."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT / "Assignment", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
