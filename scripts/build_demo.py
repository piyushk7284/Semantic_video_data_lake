#!/usr/bin/env python
"""Build the demo lake (demo_lancedb/) from verified clips and compute verifier-confirmed alerts.

  PYTHONPATH=src .venv/bin/python scripts/build_demo.py [--ingest-only|--alerts-only] [--limit-clips N]

Stages (sequential, 8GB-safe): ingest -> per video: observations (only the passes its scenarios need) -> rules ->
lightweight CLIP verifier (scenarios/verifier.py) -> alerts.json / audit_rejected.json (merged per video).
Resumable: ingest skips indexed videos; observations are cached by content hash (demo_lancedb/obs_cache) and
verifier embeddings in demo_lancedb/verifier_cache.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DB = ROOT / "demo_lancedb"
CROPS = ROOT / "demo_lancedb_crops"
EVID = DB / "alerts_evidence"
DEMO = ROOT / "demo_dataset"
MIN_CONF = 0.6
TOP_K = 4
MAX_SECONDS = None  # no analysis window: every frame range of every video is checked
INCLUDE_CANDIDATES = False   # set by --include-candidates (validation runs only)
SKIP = {21, 22, 23, 24, 25, 30, 46, 47, 48, 49, 50}  # user dropped (spec: 21-25, 30, 46-50)
EXTRA = [  # (path, mapped scenarios, tags)
    ("demo_videos_hq/night-intruder.mp4", [19], []),
    ("demo_videos_hq/elderly-wandering-night.mp4", [18], []),
    ("sample_videos_demo/02_warehouse_fire_outbreak_clear.mp4", [11, 45, 38], []),
    ("sample_videos/worker-zone-detection.mp4", [41, 42], []),
    ("test_dataset/06_explosions/Explosion001_x264.mp4", [38], ["low-res"]),
    ("test_dataset/10_weapons_shooting/Shooting002_x264.mp4", [27], ["low-res"]),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clip_set(videos=None, scenarios=None):
    """videos: explicit list of paths (from --videos file/args); mapped scenarios = `scenarios` (or none)."""
    if videos:
        return [dict(path=str(Path(v).resolve()), mapped=list(scenarios or []), tags=[]) for v in videos]
    m = json.loads((DEMO / "manifest.json").read_text())
    clips = []
    for c in m["clips"]:
        if str(c.get("verified", "yes")).lower() in ("no", "false", "rejected", "unverified"):
            continue
        sc = [s for s in c["scenario_numbers"]]
        clips.append(dict(path=str(DEMO / c["file"]), mapped=sc, tags=[]))
    for p, sc, tags in EXTRA:
        if (ROOT / p).exists():
            clips.append(dict(path=str(ROOT / p), mapped=sc, tags=tags))
        else:
            log(f"MISSING extra clip {p}")
    return clips


def jload(p, default):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def _jdefault(o):
    if hasattr(o, "item"):          # numpy scalar -> python number (str() turned boxes into strings before)
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def jsave(p, obj):
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_jdefault))
    tmp.replace(p)


def ingest_stage(clips):
    from vitasense.lake import service
    from vitasense.scenarios import observations
    service.configure(db_path=str(DB), crops_dir=str(CROPS))
    res = {}
    rpath = DB / "ingest_log.json"
    res = jload(rpath, {})
    for i, c in enumerate(clips, 1):
        name = Path(c["path"]).name
        t0 = time.time()
        try:
            r = service.ingest(c["path"])
            res[name] = dict(num_tracklets=r.get("num_tracklets"), skipped=r.get("skipped"),
                             seconds=round(time.time() - t0, 1), duration=r.get("duration"), tags=c["tags"])
            log(f"[{i}/{len(clips)}] ingest {name}: {res[name]}")
        except Exception as e:
            traceback.print_exc()
            res[name] = dict(error=str(e), seconds=round(time.time() - t0, 1))
            log(f"[{i}/{len(clips)}] ingest FAILED {name}: {e}")
        jsave(rpath, res)
        observations.free_models()
        gc.collect()
    try:
        vids = {v["video_id"]: v.get("n_events") for v in service.list_videos()}
        log(f"lake videos: {len(vids)} {vids}")
        jsave(DB / "lake_videos.json", vids)
    except Exception as e:
        log(f"list_videos failed: {e}")


def _rss_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**30
    except Exception:
        return 0.0


def scenario_scope(include_candidates=False):
    """Scenario ids that may run: implemented/proxy specs that pass the enabled.json gate (minus the user-dropped SKIP set)."""
    from vitasense.scenarios import list_scenarios
    meta = {s["id"]: s for s in list_scenarios()}
    ok = ("validated", "candidate") if include_candidates else ("validated",)
    return sorted(i for i in meta if i not in SKIP and 1 <= i <= 45 and meta[i]["status"] in ("implemented", "proxy")
                  and meta[i]["registry_status"] in ok)


def alerts_stage(clips, verbose_mem=True):
    """One scenarios.run_for_video() per clip. Per-video scenario subset = the clip's `mapped` column (all in-scope
    scenarios when it is empty). alerts.json / audit_rejected.json are merged per video (other videos untouched)."""
    from collections import Counter
    from vitasense.scenarios import run_for_video
    scope = scenario_scope(INCLUDE_CANDIDATES)
    log(f"in-scope scenarios ({len(scope)}): {scope}")
    failures = jload(DB / "alert_failures.json", [])
    T0 = time.time()
    peak = _rss_gb()
    n_alerts = Counter()
    for i, c in enumerate(clips, 1):
        name = Path(c["path"]).name
        ids = [s for s in scope if not c["mapped"] or s in c["mapped"]]
        t0 = time.time()
        try:
            al = run_for_video(c["path"], ids, db_dir=str(DB), include_candidates=INCLUDE_CANDIDATES, tags=c["tags"])
            n_alerts.update(a["scenario_id"] for a in al)
            log(f"[{i}/{len(clips)}] {name}: scenarios {ids} -> {len(al)} alerts, {time.time()-t0:.0f}s rss={_rss_gb():.1f}GB")
        except Exception as e:
            traceback.print_exc()
            failures.append(dict(video=name, scenario=0, stage="run_for_video", error=str(e)))
            jsave(DB / "alert_failures.json", failures)
            log(f"[{i}/{len(clips)}] FAILED {name}: {e}")
        peak = max(peak, _rss_gb())
        gc.collect()
    log(f"alerts-stage wall {time.time()-T0:.0f}s; peak RSS {peak:.2f}GB; alerts per scenario: {dict(sorted(n_alerts.items()))}")
    rej = jload(DB / "audit_rejected.json", [])
    log(f"rejected/uncertain in audit_rejected.json: {len(rej)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ingest-only", action="store_true")
    ap.add_argument("--alerts-only", action="store_true")
    ap.add_argument("--videos", nargs="*", default=None,
                    help="explicit video paths, or a text file (one path per line; optional 'path<TAB>1,2,3' mapped scenarios)")
    ap.add_argument("--include-candidates", action="store_true",
                    help="validation runs: also run candidate scenarios (alerts still hidden from the UI until promoted)")
    ap.add_argument("--limit-clips", type=int, default=0)
    a = ap.parse_args()
    global INCLUDE_CANDIDATES
    INCLUDE_CANDIDATES = a.include_candidates
    DB.mkdir(exist_ok=True)
    clips = None
    if a.videos:
        paths = []
        for v in a.videos:
            if v.endswith((".txt", ".lst")):
                for ln in Path(v).read_text().splitlines():
                    ln = ln.strip()
                    if ln and not ln.startswith("#"):
                        paths.append(ln)
            else:
                paths.append(v)
        clips = []
        for ln in paths:
            p, _, sc = ln.partition("\t")
            clips.append(dict(path=str(Path(p).resolve()), tags=[],
                              mapped=[int(x) for x in sc.split(",") if x.strip()]))
    else:
        clips = clip_set()
    if a.limit_clips:
        clips = clips[: a.limit_clips]
    log(f"{len(clips)} clips")
    if not a.alerts_only:
        ingest_stage(clips)
    if not a.ingest_only:
        from vitasense.lake import service
        service.configure(db_path=str(DB), crops_dir=str(CROPS))
        alerts_stage(clips)
    log("done")


if __name__ == "__main__":
    main()
