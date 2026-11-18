"""Reader API for pre-computed, verifier-confirmed alerts (written by scenarios.run_for_video / scripts/build_demo.py).

Every alert carries verifier_score / verifier_threshold / verifier_method / verifier_reason (vlm_reason is a legacy alias).
Rejected candidates (with the same fields) live in audit_rejected.json."""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path


def _load_enabled():
    """Load scenarios/enabled.py by path: importing the scenarios package would pull heavy deps."""
    import importlib.util
    p = Path(__file__).resolve().parent.parent / "scenarios" / "enabled.py"
    spec = importlib.util.spec_from_file_location("_blue_enabled", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_enabled = _load_enabled()
# derived from the registry (scenarios/enabled.json): withdrawn scenario id -> reason
SUPPRESSED: dict[int, str] = {i: _enabled.reason(i) for i in _enabled.load() if _enabled.status(i) == "withdrawn"}
# (video file name, scenario id) -> reason: individual alerts withdrawn after manual review
SUPPRESSED_PAIRS: dict[tuple[str, int], str] = {
    ("factory_press_line_camA_compilation.mp4", 28): "withdrawn by reviewer: spurious loitering (seated machine operator, normal work)",
    ("night-intruder.mp4", 38): "withdrawn by reviewer: whole-frame IR flash on night video, not a firework/explosion",
    ("night_home_invasion_cam11.mp4", 38): "withdrawn by reviewer: whole-frame IR flash on night video, not a firework/explosion",
    ("factory_press_line_camA_compilation.mp4", 26): "withdrawn by reviewer: intrusion alert not valid on this compilation",
}


def _suppressed(a: dict) -> bool:
    sid = int(a.get("scenario_id", -1))
    return not _enabled.is_alerting(sid) or (str(a.get("video_id")), sid) in SUPPRESSED_PAIRS


def db_dir(db_dir: str | None = None) -> Path:
    return Path(db_dir or os.environ.get("VITASENSE_LAKE_DB") or "demo_lancedb")


def _read(name: str, d: str | None) -> list:
    p = db_dir(d) / name
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def load_alerts(db_dir: str | None = None) -> list[dict]:
    """Verified alerts from <db_dir>/alerts.json ([] if missing/corrupt)."""
    from .boxes import ensure_bbox
    return [ensure_bbox(a) for a in _read("alerts.json", db_dir) if not _suppressed(a)]


def load_rejected(db_dir: str | None = None) -> list[dict]:
    return _read("audit_rejected.json", db_dir)


def summarize(alerts: list[dict] | None = None, db_dir: str | None = None) -> dict:
    """{total, by_scenario:{id:{name,count}}, by_category, by_video, by_status}."""
    alerts = load_alerts(db_dir) if alerts is None else alerts
    by_s: dict = {}
    for a in alerts:
        e = by_s.setdefault(int(a["scenario_id"]), {"name": a.get("scenario_name", ""), "count": 0})
        e["count"] += 1
    return {
        "total": len(alerts),
        "by_scenario": dict(sorted(by_s.items())),
        "by_category": dict(Counter(a.get("category", "") for a in alerts)),
        "by_video": dict(Counter(a.get("video_id", "") for a in alerts)),
        "by_status": dict(Counter(a.get("status", "") for a in alerts)),
    }


def merge_alerts(alerts: list[dict], gap: float = 3.0) -> list[dict]:
    """Merge alerts of the same (video, scenario) whose windows are within `gap` seconds."""
    out: list[dict] = []
    alerts = [a for a in alerts if not _suppressed(a)]
    for a in sorted(alerts, key=lambda x: (x["video_id"], x["scenario_id"], x["start"])):
        p = out[-1] if out else None
        if p and p["video_id"] == a["video_id"] and p["scenario_id"] == a["scenario_id"] \
                and a["start"] - p["end"] <= gap:
            p["end"] = max(p["end"], a["end"])
            p["evidence_paths"] = list(dict.fromkeys(p["evidence_paths"] + a["evidence_paths"]))
            p["bbox_timeline"] = list(p.get("bbox_timeline") or []) + list(a.get("bbox_timeline") or [])
            if a["confidence"] > p["confidence"]:
                for k in ("confidence", "vlm_reason", "verifier_score", "verifier_threshold", "verifier_method", "verifier_reason",
                          "verifier_scores", "bbox", "bbox_source", "sheet_path"):
                    if k in a:
                        p[k] = a[k]
            continue
        out.append(dict(a))
    return out
