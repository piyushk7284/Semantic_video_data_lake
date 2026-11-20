#!/usr/bin/env python
"""Offline RULE-ONLY event eval (no CLIP verifier): runs a stage-1 rule on cached observations and scores candidates
against dataset intervals (event IoU >= 0.3, dev/test, normal.jsonl negatives, source-stratified cap).

    PYTHONPATH=src .venv/bin/python scripts/eval_rules.py --scenario fall --cap 30 --compute-missing
    PYTHONPATH=src .venv/bin/python scripts/eval_rules.py --scenario fight --cap 40 --compute-missing

Observations are cached in evals/results/_cache/obs_shared (same cache as eval_pipeline). Take
/private/tmp/claude-501/heavy.lock before --compute-missing. Results: evals/results/rules_<scenario>[_tag].{json,md}.
"""
from __future__ import annotations

import argparse
import json
import hashlib
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_pipeline as E  # noqa: E402
from vitasense.evals import metrics as M  # noqa: E402

FIGHT_LABELS = {"fighting", "assault", "abuse", "fight"}


def source_cap(recs, cap):
    """Per (split, pos/neg) keep <= cap clips, round-robin over sources, md5 order inside a source (deterministic)."""
    if not cap:
        return recs
    g = defaultdict(lambda: defaultdict(list))
    for r in recs:
        g[(r.get("split", "test"), bool(r.get("negative")))][r["source"].split(" (")[0]].append(r)
    out = []
    for srcs in g.values():
        for v in srcs.values():
            v.sort(key=lambda r: hashlib.md5(Path(r["video"]).name.encode()).hexdigest())
        pick, i = [], 0
        while len(pick) < cap and any(len(v) > i for v in srcs.values()):
            pick += [v[i] for v in srcs.values() if len(v) > i][: cap - len(pick)]
            i += 1
        out += pick
    return out


def load_records(scenario, cap, max_duration):
    if scenario == "fall":
        recs = E.load_dataset("fall")
    else:
        recs = []
        for r in E.load_dataset("robbery_assault"):
            if r.get("negative"):
                continue
            labs = {i["label"].lower() for i in r["intervals"]}
            if labs & FIGHT_LABELS:
                recs.append(r)
    recs += [r for r in E.load_dataset("normal") if r.get("negative")]
    recs = [r for r in recs if not (r.get("duration") and r["duration"] > max_duration)]
    return source_cap(recs, cap)


def get_obs(rec, passes, fps, compute):
    from vitasense.scenarios import observations as O, prepare_observations
    vp = E.vid_path(rec)
    if not vp.exists():
        return None
    shared = E.CACHE / "obs_shared"
    p = O.obs_cache_path(shared, vp, fps, tuple(sorted(passes)))
    if p.exists():
        return O.load_obs(p, str(vp))
    if not compute:
        return None
    prepare_observations(str(vp), {"sample_fps": fps}, cache_dir=str(shared), passes=set(passes))
    return O.load_obs(p, str(vp)) if p.exists() else None


def run_rule(scenario, obs, tag_cfg):
    from vitasense.scenarios import rules_person as RP
    if scenario == "fall":
        cfg = {**tag_cfg}
        return RP.rule_fall(obs, cfg, 6) if tag_cfg.get("impl") != "v2" else __import__("vitasense.scenarios.rules_fall", fromlist=["x"]).rule_fall_v2(obs, cfg, 6)
    if tag_cfg.get("impl") == "legacy":          # the pre-redesign proxy for scenario 30: 3+ persons with high frame motion
        from vitasense.scenarios import candidates as CD
        return CD.rule_count(obs, {}, 30)
    from vitasense.scenarios import rules_fight as RF
    return RF.rule_fight(obs, dict(tag_cfg), 31)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["fall", "fight"], required=True)
    ap.add_argument("--cap", type=int, default=30)
    ap.add_argument("--max-duration", type=float, default=150.0)
    ap.add_argument("--compute-missing", action="store_true")
    ap.add_argument("--impl", default="v1", help="fall: v1 (legacy rule_fall) | v2 (multi-cue)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--only-split", default=None, help="extract/score only this split (run dev and test extraction concurrently)")
    ap.add_argument("--set", action="append", default=[], help="cfg override k=v (float)")
    a = ap.parse_args()
    cfg = {"impl": a.impl}
    for kv in a.set:
        k, v = kv.split("=")
        cfg[k] = float(v)
    fps = 6.0 if a.scenario == "fall" else float(cfg.get("sample_fps", 6.0))
    passes = ("coco", "pose")
    recs = load_records(a.scenario, a.cap, a.max_duration)
    items = {"dev": [], "test": []}
    miss = 0
    t0 = time.time()
    for r in recs:
        if a.only_split and r.get('split', 'test') != a.only_split:
            continue
        obs = get_obs(r, passes, fps, a.compute_missing)
        if obs is None:
            miss += 1
            continue
        try:
            cs = run_rule(a.scenario, obs, cfg)
        except Exception as e:
            print("rule error", r["video"], repr(e)); cs = []
        items[r.get("split", "test")].append((r, [dict(start=c.start_ts, end=c.end_ts, score=c.score, method="rule_only", published=True, reason=c.reason, meta=c.meta.get("score_parts")) for c in cs]))
    print(f"videos {sum(map(len, items.values()))} (missing obs {miss}) in {time.time() - t0:.0f}s")
    rows, out = [], {}
    for sp, its in items.items():
        if not its:
            continue
        m = E.evaluate_split(its, None)
        out[sp] = m
        by = defaultdict(lambda: [0, 0, 0, 0])      # per source: pos, pos_hit, neg, neg_fa
        for r, cs in its:
            s = r["source"].split(" (")[0][:12]
            if r.get("negative"):
                by[s][2] += 1; by[s][3] += bool(cs)
            else:
                by[s][0] += 1
                by[s][1] += bool(M.match_events([(c["start"], c["end"]) for c in cs], [(i["start"], i["end"]) for i in r["intervals"]])["pairs"])
        pv = []
        for r, cs in its:
            mm = M.match_events([(c["start"], c["end"]) for c in cs], [(i["start"], i["end"]) for i in r["intervals"]])
            pv.append((len(mm["pairs"]), len(mm["fp"]), len(mm["fn"])))
        out[sp]["ci95"] = {k: [round(x, 3) for x in v] for k, v in M.bootstrap_ci(pv).items()}
        out[sp]["by_source"] = {k: dict(pos=v[0], pos_hit=v[1], neg=v[2], neg_fa=v[3]) for k, v in by.items()}
        rows.append(dict(split=sp, **m))
    cols = ["split", "n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour", "video_recall"]
    md = [f"# Rule-only eval: {a.scenario} {a.tag}", "", f"impl={a.impl} cfg={cfg} cap={a.cap} max_duration={a.max_duration}; missing obs: {miss}", "", E.md_table(rows, cols), ""]
    for sp in out:
        md.append(f"{sp} 95% bootstrap CI over videos: " + json.dumps(out[sp]["ci95"]))
        md.append(f"{sp} by source: " + "; ".join(f"{k}: pos {v['pos_hit']}/{v['pos']}, neg FA {v['neg_fa']}/{v['neg']}" for k, v in out[sp]["by_source"].items()))
    name = f"rules_{a.scenario}{('_' + a.tag) if a.tag else ''}"
    E.jdump(E.RESULTS / f"{name}.json", out)
    (E.RESULTS / f"{name}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
