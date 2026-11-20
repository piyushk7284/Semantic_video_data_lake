"""Make `vitasense` importable without installation (PYTHONPATH=src fallback)."""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


import pytest  # noqa: E402


@pytest.fixture
def enable_6_19(monkeypatch):
    """Scenario 6 is demoted in the real registry (only 19 validated); tests needing two enabled ids patch BOTH copies of
    enabled.py (scenarios.enabled and the by-path copy inside vitasense.alerts)."""
    import vitasense.alerts as A
    from vitasense.scenarios import enabled as en
    for mod in (en, A._enabled):
        orig = mod.is_enabled
        monkeypatch.setattr(mod, "is_enabled", lambda sid, *a, _o=orig, **k: sid in (6, 19) or _o(sid, *a, **k))
