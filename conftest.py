from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
for path in (str(RUNTIME), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)
