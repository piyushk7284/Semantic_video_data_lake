"""Thin entry point: `streamlit run app.py` (real app: src/blue_lakehouse/ui/app.py)."""
import runpy
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "src"))
runpy.run_path(str(_ROOT / "src" / "blue_lakehouse" / "ui" / "app.py"), run_name="__main__")
