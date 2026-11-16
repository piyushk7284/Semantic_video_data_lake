#!/usr/bin/env python
"""Build the demo lake (demo_lancedb/) from verified clips and compute VLM-verified alerts.

  PYTHONPATH=src .venv/bin/python scripts/build_demo.py [--ingest-only|--alerts-only] [--limit-clips N]

Stages (sequential, 8GB-safe): ingest -> detect (rules, all scenarios) -> VLM verify -> write alerts.
Resumable: ingest skips indexed videos; candidates.json / verdicts.json cache detect + VLM work.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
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
    from blue_lakehouse.lake import service
    from blue_lakehouse.scenarios import observations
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
        try:
            service.get_lake().unload_vlm()
        except Exception:
            pass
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


def _ck(k, d):
    return k + "|" + hashlib.sha1(json.dumps([d["start_ts"], d["end_ts"]]).encode()).hexdigest()[:8]


def alerts_stage(clips, combine=False, verbose_mem=True):
    from blue_lakehouse.alerts import merge_alerts
    from blue_lakehouse.alerts.boxes import alert_fields
    from blue_lakehouse.scenarios import SPECS, Candidate, detect, list_scenarios, observations, prepare_observations
    from blue_lakehouse.scenarios import verify_batch as VB
    meta = {s["id"]: s for s in list_scenarios()}
    ok = ("validated", "candidate") if INCLUDE_CANDIDATES else ("validated",)   # enabled.json gate
    scope = sorted(i for i in meta if i not in SKIP and 1 <= i <= 45 and meta[i]["status"] in ("implemented", "proxy")
                   and meta[i]["registry_status"] in ok)
    log(f"in-scope scenarios ({len(scope)}): {scope}")
    EVID.mkdir(parents=True, exist_ok=True)
    cpath = DB / "candidates.json"
    cands = jload(cpath, {})     # key "video|sid" -> [candidate dicts]
    failures = jload(DB / "alert_failures.json", [])
    peak = [_rss_gb()]
    T0 = time.time()

    # ---- phase 1: rule detection. ONE decode + shared model passes per video (cached on disk by content hash) ----
    t_rules = 0.0
    for i, c in enumerate(clips, 1):
        name = Path(c["path"]).name
        if all(f"{name}|{sid}" in cands for sid in scope):
            continue
        t0 = time.time()
        tm = {}
        try:
            prepare_observations(c["path"], {}, cache_dir=str(DB / "obs_cache"), timings=tm)
        except Exception as e:
            traceback.print_exc()
            failures.append(dict(video=name, scenario=0, stage="observe", error=str(e)))
            log(f"observe FAIL {name}: {e}")
        for sid in scope:
            key = f"{name}|{sid}"
            if key in cands:
                continue
            try:
                cs = detect(sid, c["path"], None, {}, include_candidates=INCLUDE_CANDIDATES)
                cands[key] = [x.to_dict() for x in cs[:TOP_K]]
            except Exception as e:
                failures.append(dict(video=name, scenario=sid, stage="detect", error=str(e)))
                log(f"detect FAIL {name} s{sid}: {e}")
                cands[key] = []
        jsave(cpath, cands)
        n = sum(len(cands.get(f"{name}|{s}", [])) for s in scope)
        peak[0] = max(peak[0], _rss_gb())
        t_rules += time.time() - t0
        log(f"[{i}/{len(clips)}] detect {name}: {n} candidates, {time.time()-t0:.0f}s {tm} rss={_rss_gb():.1f}GB")
    observations.free_models()
    gc.collect()
    log(f"rule stage wall {t_rules:.0f}s")

    # ---- phase 2: VLM verify, single model load, shared-sheet batching, sanity scope never calls the VLM ----
    from blue_lakehouse.scenarios import AgentQueryVLMClient
    vpath = DB / "verdicts.json"
    verd = jload(vpath, {})
    byname_v = {Path(c["path"]).name for c in clips}
    items = []
    for k, ds in cands.items():
        if k.split("|")[0] not in byname_v:
            continue
        for d in ds:
            if _ck(k, d) not in verd:
                items.append((_ck(k, d), Candidate(**d)))
    groups, skipped = VB.plan(items)
    n_single = sum(len(g) for g in groups)
    log(f"VLM verify: {n_single} pending candidates in {len(groups)} calls-groups; {len(skipped)} sanity-scope skipped (no VLM)")
    client = AgentQueryVLMClient()
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor
    pre = ThreadPoolExecutor(1)       # contact sheets for upcoming calls are built while the VLM is busy
    ahead = {}
    for j, g in enumerate(groups, 1):
        for jj in range(j - 1, min(len(groups), j + 2)):
            if jj not in ahead:
                ahead[jj] = pre.submit(VB.prefetch, groups[jj], str(EVID), combine)
        ahead.pop(j - 2, None)
        try:
            res = VB.verify_group(g, client, str(EVID), combine=combine)
            model_name = getattr(client._verifier, "model_id", "") or ""
            for ck, v in res.items():
                verd[ck] = dict(v.to_dict(), model=model_name)
        except Exception as e:
            for ck, cand in g:
                failures.append(dict(video=Path(cand.video_path).name, scenario=cand.scenario_id, stage="verify", error=str(e)))
                verd[ck] = dict(verdict="uncertain", confidence=0.0, reason=f"error: {e}", evidence_paths=[],
                                sheet_path="", scope="verify", scenario_id=cand.scenario_id, model="")
        for ck, cand in g:
            verd[ck]["_k"] = f"{Path(cand.video_path).name}|{cand.scenario_id}"
        if j % 4 == 0 or j == len(groups):
            jsave(vpath, verd)
            peak[0] = max(peak[0], _rss_gb())
            log(f"verify {j}/{len(groups)} groups ({time.time()-t0:.0f}s) rss={_rss_gb():.1f}GB")
    pre.shutdown()
    jsave(vpath, verd)
    t_vlm = time.time() - t0
    jsave(DB / "alert_failures.json", failures)
    client._verifier = None
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass
    log(f"VLM stage wall {t_vlm:.0f}s; total alerts-stage wall {time.time()-T0:.0f}s; peak RSS {peak[0]:.2f}GB")

    # ---- assemble ----
    byname = {Path(c["path"]).name: c for c in clips}
    alerts, rejected, unconfirmed = [], [], []
    for k, ds in cands.items():
        name, sid = k.split("|")[0], int(k.split("|")[1])
        if name not in byname:
            continue
        for d in ds:
            ck = _ck(k, d)
            v = verd.get(ck)
            if meta[sid]["vlm_scope"] != "verify":      # VLM cannot confirm these: rule-only, listed as unconfirmed
                v = dict(verdict="yes", confidence=float(d.get("score") or 0.0), reason="rule-only (sanity scope, VLM not run)",
                         evidence_paths=[], sheet_path="", model="")
            if not v:
                continue
            m = meta[sid]
            rec = dict(alert_id=ck, scenario_id=sid, scenario_name=m["name"], category=m["category"], env=m["env"],
                       status=m["status"], video_id=name, video_path=byname[name]["path"],
                       start=round(d["start_ts"], 2), end=round(d["end_ts"], 2),
                       confidence=float(v.get("confidence", 0)), vlm_reason=v.get("reason", ""),
                       vlm_model=v.get("model", ""), **alert_fields(d), evidence_paths=v.get("evidence_paths", []),
                       sheet_path=v.get("sheet_path", ""), sources="rule+vlm", rule_reason=d.get("reason", ""),
                       rule_score=d.get("score"), verdict=v.get("verdict"), tags=byname[name]["tags"],
                       mapped=sid in byname[name]["mapped"])
            if v.get("verdict") == "yes" and rec["confidence"] >= MIN_CONF:
                if m["vlm_scope"] == "verify":
                    alerts.append(rec)
                else:
                    rec.update(sources="rule-only", verdict="unverified")
                    unconfirmed.append(rec)
            else:
                rejected.append(rec)
    alerts = merge_alerts(alerts)
    jsave(DB / "alerts.json", alerts)
    jsave(DB / "audit_rejected.json", rejected)
    jsave(DB / "unconfirmed.json", unconfirmed)
    log(f"alerts={len(alerts)} rejected/uncertain={len(rejected)} unconfirmed(sanity)={len(unconfirmed)}")
    from collections import Counter
    log("alerts per scenario: " + str(dict(sorted(Counter(a['scenario_id'] for a in alerts).items()))))
    log("zero-alert scenarios: " + str([s for s in scope if s not in {a['scenario_id'] for a in alerts}]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ingest-only", action="store_true")
    ap.add_argument("--alerts-only", action="store_true")
    ap.add_argument("--videos", nargs="*", default=None,
                    help="explicit video paths, or a text file (one path per line; optional 'path<TAB>1,2,3' mapped scenarios)")
    ap.add_argument("--combine", action="store_true",
                    help="fast mode: ask all scenario questions that share one evidence sheet in ONE VLM call "
                         "(measured: ~9%% faster, 87%% alert-level agreement with single-question verdicts -> off by default)")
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
        from blue_lakehouse.lake import service
        service.configure(db_path=str(DB), crops_dir=str(CROPS))
        alerts_stage(clips, combine=a.combine)
    log("done")


if __name__ == "__main__":
    main()
