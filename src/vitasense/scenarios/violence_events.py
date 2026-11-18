"""Fight / aggression / vandalism events (scenarios 30, 53, 54) as a per-source result set, like fall_events.py.

None of the three is validated for alerts (see enabled.json), so they never reach alerts.json; for a source whose pack contains them the
events of the learned pose-interaction model (rules_violence) / the person-at-parked-object rule (rules_vandal) answer fight,
aggression and vandalism queries, clearly labelled as candidates. `compute` runs rule (+ optional CLIP verifier) once per video
(observations are cached); `events`/`load` are light. Entry per video: {"fight": [...], "aggression": [...], "vandalism": [...]}.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

NAME = "violence_events.json"
SCENARIOS = {"fight": 30, "aggression": 53, "vandalism": 54}
QUERY_WORDS = {
    "fight": ("fight", "fighting", "brawl", "scuffle", "altercation", "punch", "punching", "wrestling", "physical violence", "violence"),
    "aggression": ("aggress", "attack", "assault", "hitting someone", "pushing", "shoving", "kicking someone", "threaten", "abuse"),
    "vandalism": ("vandal", "graffiti", "smash", "property damage", "damaging", "kicking a car", "keying", "break a window", "breaking a window", "tamper"),
}


def _db(db_dir=None) -> Path:
    return Path(db_dir or os.environ.get("VITASENSE_LAKE_DB") or "demo_lancedb")


def path(db_dir=None) -> Path:
    return _db(db_dir) / NAME


def query_kind(query: str) -> str | None:
    """'fight' | 'aggression' | 'vandalism' when the query asks for one of them (most specific first), else None."""
    q = query.lower()
    for kind in ("vandalism", "aggression", "fight"):
        if any(re.search(rf"\b{re.escape(w)}", q) for w in QUERY_WORDS[kind]):
            return kind
    return None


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


def events(video_id: str, kind: str, db_dir=None) -> list | None:
    """Events of `kind` for a video; None when `compute` has not run for it."""
    ent = load(db_dir).get(video_id)
    return None if ent is None else ent.get(kind, [])


def compute(video_path: str, db_dir=None, kinds=("fight", "aggression", "vandalism"), use_verifier: bool = False) -> dict:
    """Run the three candidate rules on one video and replace its entry in violence_events.json. With `use_verifier` each candidate
    must also pass the scenario's CLIP verifier (needs the model; observations are cached either way)."""
    import gc
    import tempfile
    from . import detect, prepare_observations
    from . import verifier as V
    db = _db(db_dir)
    vp = str(Path(video_path).resolve())
    # fuse_clip: the fight point averages the pose model with a CLIP zero-shot fight score (rules_violence.FUSED). Off in the rule by default so
    # evals stay reproducible; on here for the UI, like the fall event-state filter.
    cfg = {"sample_fps": 6.0, "fuse_clip": True, "clip_cache": str(db / "clip_cache")}
    prepare_observations(vp, cfg, cache_dir=str(db / "obs_cache"), passes={"coco", "pose"})
    out = {}
    with tempfile.TemporaryDirectory() as ev:
        for kind in kinds:
            sid, rows = SCENARIOS[kind], []
            for c in detect(sid, vp, None, cfg, include_candidates=True):
                conf = float(c.score)
                if use_verifier:
                    v = V.verify_candidate(c, ev, None)
                    if v.verdict != "yes":
                        continue
                    conf = float(v.confidence)
                rows.append({"start": c.start_ts, "end": c.end_ts, "score": round(float(c.score) * 100, 1), "verifier": round(conf, 3),
                             "bbox": [float(x) for x in (c.box or [])], "bbox_timeline": c.meta.get("bbox_timeline") or [], "reason": c.reason})
            out[kind] = rows
    try:
        from . import fight_clip
        fight_clip.unload()
    except Exception:
        pass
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
