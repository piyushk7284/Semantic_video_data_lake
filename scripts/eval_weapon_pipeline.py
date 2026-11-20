#!/usr/bin/env python
"""Eval harness for the small-object weapon pipeline (scenarios/weapon_hr.py, scenario 27).

    scripts/heavy.sh env PYTHONPATH=src .venv/bin/python scripts/eval_weapon_pipeline.py extract [--only name,..] [--force]
    PYTHONPATH=src .venv/bin/python scripts/eval_weapon_pipeline.py report            # offline, from the caches

extract: per video, ONE bounded window; (a) the legacy passes (coco yolo11n + weapon @640, 2 fps) and (b) the new person-anchored
         high-res pass, each timed, plus the process's peak RSS. -> evals/results/_cache/weapon_hr/<key>.pkl.gz
report:  BEFORE (legacy tiered flags on the legacy obs) vs AFTER (rule_weapon with the hr observations) on the same videos,
         per-video flags / false alarms, runtime, RSS -> evals/results/weapon_pipeline.{md,json}
Video sets (see SETS): real CCTV guns (vitasense_uploads/cctv_gun_*), demo weapon positives, derived hi-res 'shooting' positives
(movies; weapon not always visible; >= 300 px tall), negatives (demo non-weapon clips, hq demo videos, night/dog clips, hi-res normal).
Thresholds are chosen from `tune` videos (non-gun positives + negatives); the two gun clips are held out ('heldout').
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")
DATASETS, RESULTS = ROOT / "evals" / "datasets", ROOT / "evals" / "results"
CACHE = RESULTS / "_cache" / "weapon_hr"
NEG_CAP_S, POS_CAP_S = 45.0, 40.0
N_DERIVED_POS, N_NORMAL_NEG = 10, 16


def _load(name):
    return [json.loads(x) for x in (DATASETS / f"{name}.jsonl").read_text().splitlines() if x.strip()]


def _vpath(v):
    p = Path(v)
    return next((b / p for b in (ROOT, ROOT / "eval_data") if (b / p).exists()), ROOT / p)


def _key(v):
    return hashlib.md5(v.encode()).hexdigest()[:12]


def _height(p):
    import cv2
    c = cv2.VideoCapture(str(p))
    h = int(c.get(4))
    c.release()
    return h


def manifest():
    """-> list of dict(name, video, set, label('pos'|'neg'), role('heldout'|'tune'), win)."""
    jobs = []

    def add(video, st, label, role, win, intervals=None):
        jobs.append(dict(name=Path(video).name, video=video, set=st, label=label, role=role, win=win, key=_key(video),
                         intervals=[(i["start"], i["end"]) for i in (intervals or [])]))
    for n in (1, 2):
        add(f"vitasense_uploads/cctv_gun_{n}.mp4", "gun_clip", "pos", "heldout", None)
    wp = {r["video"]: r for r in _load("weapon")}
    for v in ("demo_sources/weapon_nashville_church_hall_rifle.mp4", "demo_sources/weapon_nashville_lobby_rifle.mp4",
              "demo_sources/weapon_store_counter_handgun_robbery.mp4"):
        iv = wp[v]["intervals"]
        a, b = min(i["start"] for i in iv), max(i["end"] for i in iv)
        add(v, "demo_pos", "pos", "tune", [max(0.0, a - 6.0), min(a - 6.0 + POS_CAP_S, b + 6.0)] if b - a + 12 > POS_CAP_S else [max(0.0, a - 6.0), b + 6.0], iv)
    derived = [r for r in wp.values() if not r["negative"] and r["video"].startswith("eval_data/xd_violence") and _vpath(r["video"]).exists()
               and _height(_vpath(r["video"])) >= 300]
    derived.sort(key=lambda r: hashlib.md5(r["video"].encode()).hexdigest())
    for r in derived[:N_DERIVED_POS]:
        iv = r["intervals"]
        a, b = min(i["start"] for i in iv), max(i["end"] for i in iv)
        add(r["video"], "derived_pos", "pos", "tune", [max(0.0, a - 4.0), min(a - 4.0 + 30.0, b + 4.0)], iv)
    named = ["demo_sources/nonweapon_*.mp4", "demo_videos_hq/*.mp4", "demo_sources/night-intruder.mp4", "demo_sources/night_home_invasion_cam11.mp4",
             "demo_sources/dogs_cctv_yard.mp4"]
    seen = set()
    import glob
    for pat in named:
        for f in sorted(glob.glob(str(ROOT / pat))):
            rel = str(Path(f).relative_to(ROOT))
            if rel in seen:
                continue
            seen.add(rel)
            if rel.startswith("demo_videos_hq/night-intruder.mp4") and "demo_sources/night-intruder.mp4" in seen:
                continue
            add(rel, "neg_demo", "neg", "tune", [0.0, NEG_CAP_S])
    normal = [r for r in _load("normal") if r["video"] not in seen and r.get("duration", 0) >= 20 and _vpath(r["video"]).exists()
              and _height(_vpath(r["video"])) >= 300]
    normal.sort(key=lambda r: hashlib.md5(r["video"].encode()).hexdigest())
    for r in normal[:N_NORMAL_NEG]:
        add(r["video"], "neg_normal", "neg", "tune", [0.0, NEG_CAP_S])
    return jobs


def _rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def extract(a):
    from vitasense.scenarios import observations as O, weapon_hr as W
    CACHE.mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    cfg = json.loads(a.cfg) if a.cfg else {}
    jobs = manifest()
    print(len(jobs), "videos", flush=True)
    for i, j in (reversed(list(enumerate(jobs))) if a.reverse else enumerate(jobs)):
        if a.shard:   # "i/n": every n-th video (concurrent shards write distinct files)
            s0, n0 = (int(x) for x in a.shard.split("/"))
            if i % n0 != s0:
                continue
        if only and j["name"] not in only:
            continue
        f = CACHE / f"{j['key']}{a.suffix}.pkl.gz"
        if f.exists() and not a.force:
            if not a.reuse_legacy:
                continue
            import gzip
            import pickle
            with gzip.open(f, "rb") as fh:
                if pickle.load(fh).get("tag") == a.tag:      # already done by this run (second worker walks backwards)
                    continue
        vp = _vpath(j["video"])
        if not vp.exists():
            print("missing", vp)
            continue
        win = [tuple(j["win"])] if j["win"] else None
        try:
            obs = O.new_obs(str(vp), 2.0, None, None)
            res = dict(job=j, dur=obs.duration, size=obs.size, fps=obs.fps, tag=a.tag)
            old = None
            if a.reuse_legacy and f.exists():
                import gzip
                import pickle
                with gzip.open(f, "rb") as fh:
                    old = pickle.load(fh)
            if old is not None and "legacy_dets" in old:
                res.update({k: old[k] for k in ("legacy_s", "legacy_rss_mb", "legacy_dets")})
            elif not a.skip_legacy:
                t0 = time.time()
                O.run_shared_pass(obs, ["coco", "weapon"], None, win, flash=False, gray=False)
                res["legacy_s"] = round(time.time() - t0, 2)
                res["legacy_rss_mb"] = round(_rss_mb(), 0)
                res["legacy_dets"] = {k: obs.dets.get(k, []) for k in ("coco", "weapon")}
                O.free_models()
            t0 = time.time()
            W.run_pass(obs, win, None, cfg)
            res["hr_s"] = round(time.time() - t0, 2)
            res["hr_rss_mb"] = round(_rss_mb(), 0)
            res["hr"] = obs.extras["weapon_hr"]
            O.free_models()
            import gzip
            import pickle
            with gzip.open(f, "wb") as fh:
                pickle.dump(res, fh)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("FAILED", j["name"], e, flush=True)
            continue
        st = res["hr"]["stats"]
        print(f"[{i + 1}/{len(jobs)}] {j['name'][:48]:48s} win={j['win']} legacy {res.get('legacy_s', '-')}s hr {res['hr_s']}s rss {res['hr_rss_mb']:.0f}MB "
              f"frames {st['frames']} det {st['det_frames']} crops {st['crops']} hits {st['hit_boxes']}", flush=True)


def _load_cache(suffix=""):
    import gzip
    import pickle
    out = {}
    for j in manifest():
        f = CACHE / f"{j['key']}{suffix}.pkl.gz"
        if f.exists():
            with gzip.open(f, "rb") as fh:
                out[j["key"]] = pickle.load(fh)
    return out


def _mkobs(r, hr=True, legacy=True, real_path=False):
    from vitasense.scenarios.observations import VideoObs
    o = VideoObs(video_path=str(_vpath(r["job"]["video"])) if real_path else "/nonexistent/" + r["job"]["name"], duration=r["dur"], fps=r["fps"], size=tuple(r["size"]), sample_fps=2.0)
    o.done |= {"basic", "coco", "weapon"}
    if legacy:
        o.dets = {k: list(v) for k, v in r["legacy_dets"].items()}
    if hr:
        o.done.add("weapon_hr")
        o.extras["weapon_hr"] = r["hr"]
    return o


def flags_for(r, cfg, mode, real_path=False):
    """Candidates (flags) the scenario rule produces for a cached video. mode: legacy | hr | union."""
    from vitasense.scenarios.specs import SPECS
    c = {**cfg, "weapon_hr_mode": {"legacy": "off", "hr": "replace", "union": "union"}[mode]}
    obs = _mkobs(r, hr=mode != "legacy", legacy=True, real_path=real_path)
    if mode == "hr":                   # hr only: drop the legacy hits so only the new path can fire
        obs.dets = {"coco": [], "weapon": []}
    return SPECS[27].rule(obs, c, 27)


def judge(r, cands):
    """-> (tp:bool|None, n_flags, n_fa_flags). Positives: a flag overlapping the labelled interval (+-3 s) is a hit; any other flag is
    an off-interval flag. Whole-clip positives (gun clips) have no interval. Negatives: every flag is a false alarm."""
    j = r["job"]
    n = len(cands)
    if j["label"] == "neg":
        return None, n, n
    ivs = j.get("intervals")
    if not ivs:
        return n > 0, n, 0
    hit = [c for c in cands if any(c.start_ts <= b + 3 and c.end_ts >= a - 3 for a, b in ivs)]
    return bool(hit), n, n - len(hit)


def _tiers(cs):
    return "+".join(sorted({c.meta.get("tier", "?")[0] for c in cs})) or "-"


def report(cfg_over=None):
    """BEFORE (legacy tiered flags on legacy obs) vs AFTER (hr only, and union with legacy). Writes weapon_pipeline.{md,json}."""
    cfg = dict(cfg_over or {})
    R = _load_cache()
    rows = []
    for key, r in R.items():
        j = r["job"]
        res = {}
        for mode in ("legacy", "hr", "union"):
            cs = flags_for(r, cfg, mode)
            res[mode] = dict(n=len(cs), tiers=_tiers(cs), hit=judge(r, cs)[0], fa=judge(r, cs)[2],
                             flags=[dict(tier=c.meta["tier"], start=c.start_ts, end=c.end_ts, votes=c.meta.get("hits"), conf=c.meta.get("detector_conf")) for c in cs])
        win_s = (j["win"][1] - j["win"][0]) if j["win"] else r["dur"]
        rows.append(dict(name=j["name"], set=j["set"], label=j["label"], role=j["role"], win_s=round(win_s, 1), size=r["size"],
                         legacy_s=r.get("legacy_s"), hr_s=r["hr_s"], hr_rss_mb=r["hr_rss_mb"], stats=r["hr"]["stats"], **res))
    order = {"gun_clip": 0, "demo_pos": 1, "derived_pos": 2, "neg_demo": 3, "neg_normal": 4}
    rows.sort(key=lambda x: (order[x["set"]], x["name"]))
    out = ["# Small-object weapon pipeline (scenario 27)", "",
           "BEFORE = legacy tiered flags (specialist weights on 640-px full frames + COCO persons, `flags.weapon_flags`).",
           "AFTER = `weapon_hr` (pillarbox crop, motion-gated person detection, person-anchored crops, static suppression, per-track voting),",
           "alone ('hr') and OR-ed with the legacy flags ('union'). Flags are FLAGS (tiers possible/probable), before the CLIP verifier.", ""]
    sets = [("gun_clip", "held-out real CCTV guns (2 clips)"), ("demo_pos", "demo weapon positives (3 clips)"),
            ("derived_pos", "derived hi-res 'shooting' positives (movies, weapon not always visible)"), ("neg_demo", "negatives: demo non-weapon / hq demo / night / dog"),
            ("neg_normal", "negatives: hi-res normal.jsonl sample")]
    out += ["## Summary", "", "| set | n | legacy flagged | hr flagged | union flagged | legacy flags | hr flags | union flags |", "|---|---|---|---|---|---|---|---|"]
    for k, lab in sets:
        rr = [x for x in rows if x["set"] == k]
        if not rr:
            continue
        hit = (lambda m: sum(1 for x in rr if x[m]["n"] > 0)) if k.startswith("neg") else (lambda m: sum(1 for x in rr if x[m]["hit"]))
        out.append(f"| {lab} | {len(rr)} | {hit('legacy')} | {hit('hr')} | {hit('union')} | {sum(x['legacy']['n'] for x in rr)} | {sum(x['hr']['n'] for x in rr)} | {sum(x['union']['n'] for x in rr)} |")
    negs = [x for x in rows if x["label"] == "neg"]
    hrs = sum(x["win_s"] for x in negs) / 3600
    out += ["", f"Negative footage: {hrs:.2f} h. False-alarm videos: legacy {sum(1 for x in negs if x['legacy']['n'])}, hr {sum(1 for x in negs if x['hr']['n'])}, "
            f"union {sum(1 for x in negs if x['union']['n'])}; flags/hour: legacy {sum(x['legacy']['n'] for x in negs) / hrs:.1f}, hr {sum(x['hr']['n'] for x in negs) / hrs:.1f}, "
            f"union {sum(x['union']['n'] for x in negs) / hrs:.1f}.", ""]
    out += ["## Per video", "", "| set | video | size | window s | legacy | hr | union | hr s | x realtime | RSS MB |", "|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        f = lambda m: f"{x[m]['n']} ({x[m]['tiers']})" + (" HIT" if x[m]["hit"] else "")
        out.append(f"| {x['set']} | {x['name'][:42]} | {x['size'][0]}x{x['size'][1]} | {x['win_s']} | {f('legacy')} | {f('hr')} | {f('union')} | {x['hr_s']} | {x['hr_s'] / max(x['win_s'], 0.1):.2f} | {x['hr_rss_mb']:.0f} |")
    (RESULTS / "weapon_pipeline.md").write_text("\n".join(out) + "\n")
    (RESULTS / "weapon_pipeline.json").write_text(json.dumps(rows, indent=1, default=str))
    print("\n".join(out))


def verify(a):
    """CLIP verifier (scenarios/verifier.py, UNCHANGED) on every flag of the chosen mode -> verdict/score per flag. Heavy (CLIP)."""
    import tempfile
    from vitasense.scenarios import verifier as V
    cfg = json.loads(a.cfg) if a.cfg else {}
    R = _load_cache()
    ev = Path(a.evidence or tempfile.mkdtemp(prefix="weapon_ev_"))
    cache = V.EmbCache(None)
    out = []
    for r in sorted(R.values(), key=lambda r: r["job"]["name"]):
        cs = flags_for(r, cfg, a.mode, real_path=True)
        for c in cs:
            v = V.verify_candidate(c, str(ev), cache)
            out.append(dict(name=r["job"]["name"], set=r["job"]["set"], label=r["job"]["label"], tier=c.meta["tier"], start=c.start_ts, end=c.end_ts,
                            detector=c.meta.get("detector"), verdict=v.verdict, score=v.confidence, thr=v.threshold, reason=v.reason,
                            hit=judge(r, [c])[0]))
            print(out[-1], flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("--only")
    e.add_argument("--force", action="store_true")
    e.add_argument("--skip-legacy", action="store_true")
    e.add_argument("--reuse-legacy", action="store_true", help="re-run only the hr pass; keep legacy dets/timings from the existing cache file")
    e.add_argument("--cfg", help="json overrides of weapon_hr.PASS_DEFAULTS")
    e.add_argument("--suffix", default="")
    e.add_argument("--shard")
    e.add_argument("--tag", default="v3", help="marks cache entries produced by this run (with --reuse-legacy: skip entries already carrying it)")
    e.add_argument("--reverse", action="store_true", help="walk the manifest backwards (second worker meets the first in the middle)")
    sp.add_parser("report")
    v = sp.add_parser("verify")
    v.add_argument("--mode", default="hr", choices=["legacy", "hr", "union"])
    v.add_argument("--cfg")
    v.add_argument("--evidence")
    v.add_argument("--out", default=str(RESULTS / "weapon_pipeline_verifier.json"))
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a)
    elif a.cmd == "verify":
        verify(a)
    else:
        report()


if __name__ == "__main__":
    main()
