#!/usr/bin/env python
"""Eval harness for the security-event FLAGS: weapon (27, tiered 'possible weapon' flag), intrusion/burglary (26, 19),
loitering/dwell (28) and abandoned object (29).

    PYTHONPATH=src .venv/bin/python scripts/eval_flags.py extract [--only weapon,loiter,...]   # heavy: take heavy.lock
    PYTHONPATH=src .venv/bin/python scripts/eval_flags.py report                               # cheap, offline on caches

extract: ONE bounded pass per video (yolo11n ByteTrack + the weapon specialist, 2 fps, windowed around the labelled
         interval for positives, first 90 s for negatives) -> evals/results/_cache/flags_obs/<key>.pkl.gz
         (camera-static check is computed from gray frames then the frames are dropped).
report:  runs BEFORE (legacy rules, kept verbatim below) and AFTER (current scenarios rules) on the cached observations,
         event-level temporal IoU >= 0.3, dev-fit / test-report, positives and negatives reported separately for
         exact-label sets vs coarse/derived-label sets. Writes evals/results/flags_<scenario>.{json,md}.
Honesty: weapon positives from UCF-Crime/XD-Violence are 'shooting' EVENT labels (often movies, weapon not always
visible): they are a DERIVED label. Only the 3 demo_sources clips are real CCTV with a visible weapon (coarse windows).
Heavy runs: mkdir /private/tmp/claude-501/heavy.lock first, never while Streamlit is running.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")

DATASETS = ROOT / "evals" / "datasets"
RESULTS = ROOT / "evals" / "results"
CACHE = RESULTS / "_cache" / "flags_obs"
NEG_CAP_S, POS_CAP = 90.0, {"weapon": 40.0, "burglary_intrusion": 90.0, "loitering_dwell": 120.0, "abandoned_object": 120.0}
N_NORMAL_PER_SPLIT = 40      # demo time-box: small capped negatives
N_DERIVED_WEAPON_POS = 30     # per split: UCF/XD 'shooting' derived-label positives (cap)
N_OTHER_POS = 12


def load(name):
    out = []
    for ln in (DATASETS / f"{name}.jsonl").read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            r.setdefault("negative", not r.get("intervals"))
            out.append(r)
    return out


def vpath(r):
    p = Path(r["video"])
    return p if p.is_absolute() else next((b / p for b in (ROOT, ROOT / "eval_data") if (b / p).exists()), ROOT / p)


def key(r):
    return hashlib.md5(str(r["video"]).encode()).hexdigest()[:12]


def normal_sample():
    """Deterministic mixed-source sample of normal-scene negatives (cost cap): md5-ordered, N per split."""
    rs = load("normal")
    out = []
    for sp in ("dev", "test"):
        c = sorted([r for r in rs if r["split"] == sp and r.get("duration", 0) >= 20], key=lambda r: hashlib.md5(r["video"].encode()).hexdigest())
        out += c[:N_NORMAL_PER_SPLIT]
    return out


def window_for(r, scenario):
    if r["negative"] or not r["intervals"]:
        return (0.0, min(NEG_CAP_S, r.get("duration") or NEG_CAP_S))
    a = min(i["start"] for i in r["intervals"]); b = max(i["end"] for i in r["intervals"])
    cap = POS_CAP[scenario]
    lo = max(0.0, a - 6.0 if scenario in ("weapon", "burglary_intrusion") else a)
    hi = b + 6.0 if scenario in ("weapon", "burglary_intrusion") else b
    if hi - lo > cap:
        hi = lo + cap
    return (lo, hi)


def capped(sc):
    """Deterministic md5-ordered cap of derived-label positives (per split) to keep the demo run small."""
    if sc in _CAP:
        return _CAP[sc]
    n = N_DERIVED_WEAPON_POS if sc == "weapon" else N_OTHER_POS
    rs = [r for r in load(sc) if not r["negative"] and not r["video"].startswith("demo_")]
    keep = set()
    for sp in ("dev", "test"):
        c = sorted([r for r in rs if r["split"] == sp], key=lambda r: hashlib.md5(r["video"].encode()).hexdigest())
        keep |= {key(r) for r in c[:n]}
    _CAP[sc] = keep
    return keep


_CAP: dict = {}


def manifest(only=None):
    jobs = {}
    for sc in ("weapon", "burglary_intrusion", "loitering_dwell", "abandoned_object"):
        if only and sc not in only:
            continue
        for r in load(sc):
            if not r["negative"] and sc in ("weapon", "burglary_intrusion") and not r["video"].startswith("demo_"):
                if not r["video"].startswith("demo_") and key(r) not in capped(sc):
                    continue
            w = window_for(r, sc)
            j = jobs.setdefault(key(r), dict(rec=r, win=w))
            j["win"] = (min(j["win"][0], w[0]), max(j["win"][1], w[1]))
    if not only or "normal" in only:
        for r in normal_sample():
            w = window_for(r, "weapon")
            jobs.setdefault(key(r), dict(rec=r, win=w))
    return jobs


def extract(a):
    import numpy as np
    from vitasense.scenarios import observations as O
    from vitasense.scenarios import rules_site as RS
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = manifest(set(a.only.split(",")) if a.only else None)
    if a.shard:   # "i/n": run every n-th video (concurrent shards share the cache dir; files are written atomically)
        i0, n0 = (int(x) for x in a.shard.split("/"))
        jobs = {k: v for j, (k, v) in enumerate(jobs.items()) if j % n0 == i0}
    print(f"{len(jobs)} videos", flush=True)
    t00 = time.time()
    for i, (k, j) in enumerate(jobs.items()):
        f = CACHE / f"{k}.pkl.gz"
        if f.exists():
            continue
        vp = vpath(j["rec"])
        if not vp.exists():
            print("missing", vp); continue
        t0 = time.time()
        try:
            obs = O.new_obs(str(vp), 2.0, None, None)
            O.run_shared_pass(obs, ["coco", "weapon"], None, [tuple(j["win"])], flash=False, gray=True)
            static, shift = RS.camera_is_static(obs)
            obs.extras["camera_static"] = (static, shift)
            obs.extras["window"] = tuple(j["win"])
            obs.gray, obs.gray_t = [], []
            O.save_obs(obs, f)
        except Exception as e:   # one bad video must not stop the run
            print("FAILED", vp, e, flush=True); continue
        print(f"[{i + 1}/{len(jobs)}] {vp.name} win={tuple(round(x) for x in j['win'])} {time.time() - t0:.1f}s total {time.time() - t00:.0f}s", flush=True)
        O.free_models()


def static_pass(a):
    """CPU only (decode, no model): class-agnostic static-object events for the abandoned-object positives + the normal sample."""
    import cv2
    from collections import defaultdict
    from vitasense.detectors.static_object import find_static_objects
    from vitasense.scenarios import observations as O
    recs = load("abandoned_object") + normal_sample() + [r for r in load("burglary_intrusion") if r["negative"]]
    for r in recs:
        f = CACHE / f"{key(r)}.pkl.gz"
        obs = O.load_obs(f) if f.exists() else None
        if obs is None or "static_objects" in obs.extras and not a.force:
            continue
        t0 = time.time()
        win = obs.extras["window"]
        ts, gs = [], []
        for t, fr in O.iter_frames(str(vpath(r)), 2.0, [tuple(win)], None, 320):
            ts.append(t); gs.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        pa = defaultdict(list)
        for d in obs.dets.get("coco", []):
            if d.cls == "person" and d.conf >= 0.25:
                pa[d.t].append(d.box)
        obs.extras["static_objects"] = find_static_objects(gs, ts, pa)
        O.save_obs(obs, f)
        print(r["video"][-40:], len(obs.extras["static_objects"]), "events", f"{time.time() - t0:.1f}s", flush=True)


# ------------------------------------------------------------------ report (filled in by report section below)
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--only", default=""); e.add_argument("--shard", default=""); e.set_defaults(fn=extract)
    st = sub.add_parser("static"); st.add_argument("--force", action="store_true"); st.set_defaults(fn=static_pass)
    r = sub.add_parser("report"); r.add_argument("--only", default=""); r.add_argument("--no-verifier", action="store_true")
    r.set_defaults(fn=lambda a: __import__("eval_flags_report").report(a))
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
