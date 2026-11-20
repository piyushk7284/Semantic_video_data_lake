"""Driver-phone events (51) as a per-source result set for dashcam sources.

The generic tracklet search can only say "a person/phone box here"; in a cabin it also returns the passenger's phone and a
driver waving a hand. For sources in the dashcam pack the verified windows of the driver rule (rules_driver) are the
authoritative answer to a "driver using phone" query, with the driver's upper-body box as the overlay.
`compute` runs the rule + its verdict once per video (observations are cached); `load`/`events` are light (json only).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

NAME = "driver_phone.json"


def _db(db_dir=None) -> Path:
    return Path(db_dir or os.environ.get("VITASENSE_LAKE_DB") or "demo_lancedb")


def path(db_dir=None) -> Path:
    return _db(db_dir) / NAME


def load(db_dir=None) -> dict:
    try:
        return json.loads(path(db_dir).read_text())
    except (OSError, ValueError):
        return {}


def version(db_dir=None) -> float:
    try:
        return path(db_dir).stat().st_mtime
    except OSError:
        return 0.0


def compute(video_path: str, db_dir=None) -> list:
    """Rule + verdict for one video; replaces its entry in driver_phone.json and returns the events."""
    import gc
    import tempfile
    from . import detect, prepare_observations
    from . import verifier as V
    db = _db(db_dir)
    vp = str(Path(video_path).resolve())
    cfg = {"sample_fps": 5.0}
    prepare_observations(vp, cfg, cache_dir=str(db / "obs_cache"), passes={"coco"})
    cands = detect(51, vp, None, cfg, include_candidates=True)
    out = []
    with tempfile.TemporaryDirectory() as ev:
        for c in cands:
            v = V.verify_candidate(c, ev, None)
            if v.verdict != "yes":
                continue
            out.append({"start": c.start_ts, "end": c.end_ts, "score": round(float(v.confidence) * 100, 1),
                        "bbox": [float(x) for x in (c.box or [])], "bbox_timeline": c.meta.get("timeline") or [], "reason": c.reason})
    V.unload()
    gc.collect()
    data = load(db)
    data[Path(vp).name] = out
    db.mkdir(parents=True, exist_ok=True)
    tmp = path(db).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=float))
    tmp.replace(path(db))
    return out


def events(video_id: str, db_dir=None) -> list | None:
    """Stored events for a video (None = never computed)."""
    d = load(db_dir)
    return d.get(video_id)
