"""Make `blue_lakehouse` importable without installation (PYTHONPATH=src fallback)."""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
