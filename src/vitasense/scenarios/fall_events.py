"""Fall events (scenario 6) as a per-source result set for fall / care sources.

Scenario 6 is not validated, so it never reaches alerts.json; for a source the user explicitly put in the fall pack the
verified windows of the learned pose-sequence rule (rules_fall_ml) are the answer to "person falling" queries, clearly labelled
as an unvalidated candidate. `compute` runs rule + verifier once per video (observations are cached); `events`/`load` are light.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

NAME = "fall_events.json"
# temporal state machine (upright -> drop -> lying-still) post-filter, fit on dev at the sensitive point (evals/results/fall_sm.md):
# test false-alarm videos 41 -> 23, precision 0.62 -> 0.72, recall 0.75 -> 0.60
STATE_MACHINE = dict(drop_max=3.0, still_s=1.0, still_min_s=0.0, still_q=0.0, travel_max=1.5)
SENSITIVE_THRESHOLD = 0.5   # demo operating point: more recall, more false alarms (shipped/precise point is fall_model.json threshold, 0.8)
QUERY_WORDS = ("fall", "fell", "falling", "collapse", "collapsed", "person down", "slip", "trip", "man down", "lying on the floor", "on the ground")


def _db(db_dir=None) -> Path:
    return Path(db_dir or os.environ.get("VITASENSE_LAKE_DB") or "demo_lancedb")


def path(db_dir=None) -> Path:
    return _db(db_dir) / NAME


def is_fall_query(query: str) -> bool:
    q = query.lower()
    return any(re.search(rf"\b{re.escape(w)}", q) for w in QUERY_WORDS)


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


def events(video_id: str, db_dir=None) -> list | None:
    return load(db_dir).get(video_id)


def compute(video_path: str, db_dir=None, threshold: float = SENSITIVE_THRESHOLD, use_verifier: bool = False) -> list:
    """Learned fall rule at the `threshold` operating point (default: the sensitive one, held-out test P 0.64 / R 0.72) for one video;
    replaces its entry in fall_events.json. The model score is the verdict (a CLIP stage 2 did not help); `use_verifier=True` applies
    the scenario-6 verifier gate (specialist mode: peak p >= the precise threshold 0.8) on top."""
    import gc
    import tempfile
    from . import detect, prepare_observations
    from . import verifier as V
    db = _db(db_dir)
    vp = str(Path(video_path).resolve())
    cfg = {"sample_fps": 6.0, "threshold": float(threshold), "sm": dict(STATE_MACHINE)}
    prepare_observations(vp, cfg, cache_dir=str(db / "obs_cache"), passes={"coco", "pose"})
    cands = detect(6, vp, None, cfg, include_candidates=True)
    out = []
    with tempfile.TemporaryDirectory() as ev:
        for c in cands:
            conf, verdict = float(c.score), "yes"
            if use_verifier:
                v = V.verify_candidate(c, ev, None)
                verdict, conf = v.verdict, float(v.confidence)
                if verdict != "yes":
                    continue
            out.append({"start": c.start_ts, "end": c.end_ts, "score": round(float(c.score) * 100, 1), "verifier": round(conf, 3),
                        "bbox": [float(x) for x in (c.box or [])], "bbox_timeline": c.meta.get("bbox_timeline") or [], "reason": c.reason})
    if use_verifier:
        V.unload()
    gc.collect()
    data = load(db)
    data[Path(vp).name] = out
    db.mkdir(parents=True, exist_ok=True)
    tmp = path(db).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=float))
    tmp.replace(path(db))
    return out
