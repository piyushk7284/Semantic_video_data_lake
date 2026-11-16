"""Tiny JSON persistence for UI state (prompts, alert rules, investigations, settings)."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

_LOCK = threading.Lock()


def state_dir() -> Path:
    base = os.environ.get("BLUE_STATE_DIR")
    if base:
        return Path(base)
    return Path(os.environ.get("BLUE_UPLOAD_DIR", "vitasense_uploads")).resolve().parent / ".vitasense"


def load(name: str, default):
    try:
        return json.loads((state_dir() / f"{name}.json").read_text())
    except (OSError, ValueError):
        return default


def save(name: str, obj) -> None:
    with _LOCK:
        d = state_dir()
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{name}.json.tmp"
        tmp.write_text(json.dumps(obj, default=str))
        tmp.replace(d / f"{name}.json")


def upsert_investigation(inv: dict) -> None:
    items = [i for i in load("investigations", []) if i.get("id") != inv["id"]]
    items.insert(0, inv)
    save("investigations", items[:200])
