#!/usr/bin/env python
"""Offline verifier calibration from `eval_pipeline.py alerts --raw` rows. Fits on DEV only, reports DEV and TEST.

    PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py alerts --scenario fall --raw --refresh   # heavy, once
    PYTHONPATH=src .venv/bin/python scripts/eval_fit.py --scenario fall [--write] [--max-duration 150]

A --raw run stores, for every candidate the rule produced, the zero-shot CLIP score plus every numeric rule fact and
colour/flicker feature (verifier.temporal_features). This script then simulates the cascade
(persistence -> specialist -> feature gates -> threshold) offline for any calibration, greedily searches gates on DEV
(maximise dev event recall at 0 false-alarm negative videos, ties -> fewest gates / widest margins), and writes
evals/results/fit_<scenario>.{json,md}. --write stores the winner in src/vitasense/scenarios/verifier_cal.json.
TEST is never used for any choice. Promotion bar identical to eval_pipeline (>=5 pos, >=8 neg, 0 FA videos, recall >= 0.5).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_pipeline as E  # noqa: E402

CAL_PATH = ROOT / "src" / "vitasense" / "scenarios" / "verifier_cal.json"
# scenario -> features the greedy gate search may use: (feature, 'min'|'max')
SPACE = {
    6: [("drop_bh_per_s", "min"), ("down_s", "min"), ("rule_score", "min"), ("duration", "min"), ("travel_bh", "max"), ("clip_max", "min")],
    30: [("rule_score", "min"), ("pose_interaction", "min"), ("duration", "min"), ("clip_max", "min")],
    11: [("shot_dur", "min"), ("agree_hits", "min"), ("cue_red_ratio", "max"), ("fire_motion", "min"), ("hits", "min"), ("duration", "min"), ("fire_frac", "min"), ("red_ratio", "max"), ("flicker", "min")],
    38: [("fire_motion", "min"), ("smoke_motion", "min"), ("cue_flicker", "min"), ("cue_red_ratio", "max"), ("fire_frac", "min"), ("red_ratio", "max"), ("flicker", "min"), ("peak_area", "min"), ("duration", "min"), ("rule_score", "min")],
    27: [("rule_score", "min"), ("hits", "min"), ("span", "min")],
    26: [("rule_score", "min"), ("duration", "min")],
}


def load_items(sid: int, dname: str, max_duration: float, pos_filter: str | None = None, cap: int | None = None):
    recs = E.load_dataset(dname)
    if pos_filter:
        import re
        recs = [r for r in recs if r.get("negative") or re.search(pos_filter, r["video"])]
    if dname != "normal":
        recs += [r for r in E.load_dataset("normal") if r.get("negative")]
    items = {"dev": [], "test": []}
    recs = [r for r in E.stratified_cap([r for r in recs if not (r.get("duration") and r["duration"] > max_duration)], cap)]
    for r in recs:
        if r.get("duration") and r["duration"] > max_duration:
            continue
        vp = E.vid_path(r)
        c = E.jload(E.CACHE / "alerts_db" / str(sid) / E.key(vp) / "eval_candidates.json")
        if c is None:
            continue
        items[r.get("split", "test")].append((r, c["cands"]))
    return items


def passes(c: dict, cal: dict) -> bool:
    s = c.get("scores") or {}
    if (c["end"] - c["start"]) < cal.get("min_duration", 0.0):
        return False
    if cal.get("min_hits") and s.get("hits", 0) < cal["min_hits"]:
        return False
    if cal.get("specialist_min") and (c.get("rule_score") or 0.0) < cal["specialist_min"]:
        return False
    for k, lo in (cal.get("min") or {}).items():
        if k in s and s[k] < lo:
            return False
    for k, hi in (cal.get("max") or {}).items():
        if k in s and s[k] > hi:
            return False
    return best_score(c, cal) >= cal.get("threshold", 0.5)


def evaluate(items, cal: dict) -> dict:
    sim = [(r, [dict(start=c["start"], end=c["end"], score=1.0, method="sim") for c in cs if passes(c, cal)]) for r, cs in items]
    return E.evaluate_split(sim, 0.5)


def best_score(c: dict, cal: dict) -> float:
    s = c.get("scores") or {}
    return s.get("probe", 0.0) if cal.get("mode") == "probe" else c["score"]


def fit_threshold(dev, cal: dict) -> float:
    """Midpoint between the highest score of any candidate in a NEGATIVE video that passes the gates and the next higher
    positive-video score (so the operating point sits in the gap, not on the last dev negative)."""
    base = dict(cal, threshold=-1.0)
    neg_max = max((best_score(c, cal) for r, cs in dev if r.get("negative") for c in cs if passes(c, base)), default=None)
    pos = sorted({best_score(c, cal) for r, cs in dev if not r.get("negative") for c in cs if passes(c, base)})
    if neg_max is None:
        return round(min(pos) - 1e-3, 4) if pos else 0.5
    above = [p for p in pos if p > neg_max]
    return round((neg_max + above[0]) / 2, 4) if above else round(neg_max + 1e-3, 4)


def objective(m: dict) -> tuple:
    return (-m["fa_videos"], (m["recall"] or 0.0), (m["video_recall"] or 0.0), -(m["fp"]))


def fit(dev, space, persist_grid, max_gates: int = 2, probe: bool = False):
    cands = [c for _, cs in dev for c in cs]
    cal = dict(mode="probe" if probe else "zeroshot")
    cal["threshold"] = fit_threshold(dev, cal)
    best = (objective(evaluate(dev, cal)), cal)
    for _ in range(max_gates + 1):
        improved = False
        trials = []
        for feat, kind in space:
            vals = sorted({round(c["scores"][feat], 4) for c in cands if feat in (c.get("scores") or {})})
            if len(vals) < 2:
                continue
            for lo, hi in zip(vals, vals[1:]):                       # gate between two observed values
                v = round((lo + hi) / 2, 4)
                c2 = json.loads(json.dumps(best[1]))
                c2.setdefault(kind, {})[feat] = v
                trials.append(c2)
        for pg in persist_grid:
            c2 = json.loads(json.dumps(best[1]))
            c2.update(pg)
            trials.append(c2)
        for c2 in trials:
            c2["threshold"] = fit_threshold(dev, c2)
            o = objective(evaluate(dev, c2))
            n_gates = len(c2.get("min", {})) + len(c2.get("max", {})) + sum(1 for k in ("min_duration", "min_hits", "specialist_min") if c2.get(k))
            n_best = len(best[1].get("min", {})) + len(best[1].get("max", {})) + sum(1 for k in ("min_duration", "min_hits", "specialist_min") if best[1].get(k))
            if o > best[0] or (o == best[0] and n_gates < n_best and False):
                best, improved = (o, c2), True
        if not improved:
            break
    return best[1]


def add_probe_scores(sid: int, dev, test, write: bool):
    """Few-shot probe on CLIP evidence embeddings, trained on DEV candidates only (label 1 = candidate overlaps a GT event
    of a positive video, 0 = any candidate of a negative video / non-overlapping). Dev rows get 5-fold out-of-fold scores
    (grouped by video, so the dev threshold is not fit on training-set probabilities); test rows get the final model.
    Stores row['scores']['probe']. Returns (n_pos_train, n_neg_train, C) or None."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from vitasense.scenarios import verifier as V
    cache = V.EmbCache(None)

    def label(r, c):
        if r.get("negative"):
            return 0
        return int(any(min(c["end"], i["end"]) - max(c["start"], i["start"]) > 0 for i in r["intervals"]))

    def embed(c):
        ps = [p for p in c.get("evidence") or [] if Path(p).exists()]
        return cache.get(ps) if ps else None

    rows = []                                   # (split_list, video_idx, cand, label, emb)
    for vi, (r, cs) in enumerate(dev):
        for c in cs:
            e = embed(c)
            if e is not None:
                rows.append((vi, c, label(r, c), e))
    y = np.array([x[2] for x in rows])
    if len(rows) < 8 or y.sum() < 3 or (1 - y).sum() < 3:
        return None
    frames = [(x[0], x[2], f) for x in rows for f in x[3]]
    Xf = np.stack([f for _, _, f in frames]); yf = np.array([l for _, l, _ in frames]); gf = np.array([g for g, _, _ in frames])

    def mk(C):
        return LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    best = None
    for C in (1.0, 10.0, 100.0):
        oof = np.zeros(len(yf))
        for tr, te in GroupKFold(n_splits=min(5, len(set(gf)))).split(Xf, yf, gf):
            if len(set(yf[tr])) < 2:
                continue
            oof[te] = mk(C).fit(Xf[tr], yf[tr]).predict_proba(Xf[te])[:, 1]
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(yf, oof) if len(set(yf)) > 1 else 0.5
        if best is None or auc > best[0]:
            best = (auc, C, oof)
    auc, C, oof = best
    k = 0
    for (vi, c, l, e) in rows:                  # write OOF per-candidate mean (frames are in the same order)
        n = len(e); c.setdefault("scores", {})["probe"] = round(float(oof[k:k + n].mean()), 4); k += n
    final = mk(C).fit(Xf, yf)
    for r, cs in test:
        for c in cs:
            e = embed(c)
            if e is not None:
                c.setdefault("scores", {})["probe"] = round(float(final.predict_proba(e)[:, 1].mean()), 4)
    if write:
        V.fit_probe(sid, Xf, yf, save=True, C=C)
    return int(yf.sum()), int((1 - yf).sum()), C, round(float(auc), 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--max-duration", type=float, default=150.0)
    ap.add_argument("--dataset", help="dataset file (default: the scenario's own)")
    ap.add_argument("--pos-filter", dest="pos_filter")
    ap.add_argument("--probe", action="store_true", help="also fit the few-shot CLIP-embedding probe on dev candidates (mode=probe)")
    ap.add_argument("--cap", type=int, default=None)
    ap.add_argument("--write", action="store_true", help="store the dev-fitted calibration in verifier_cal.json")
    ap.add_argument("--no-gates", action="store_true", help="threshold only (zero-shot CLIP score), no feature gates")
    a = ap.parse_args()
    sid, dname = E.resolve_scenario(a.scenario)
    out_name = dname
    if a.dataset:
        dname, out_name = a.dataset, f"{a.dataset}__s{sid}"
    items = load_items(sid, dname, a.max_duration, a.pos_filter, a.cap)
    dev, test = items["dev"], items["test"]
    space = [] if a.no_gates else SPACE.get(sid, [])
    persist = [dict(min_duration=d) for d in (0.5, 1.0, 2.0, 3.0)] if sid in (27, 38, 11) else []
    persist += [dict(min_hits=h) for h in (2, 3, 4)] if sid in (27, 11) else []
    persist += [dict(specialist_min=v) for v in (0.5, 0.6, 0.7)] if sid == 27 else []
    probe_info = add_probe_scores(sid, dev, test, a.write) if a.probe else None
    if a.probe and probe_info is None:
        print("probe: not enough dev candidates of both classes; zero-shot used")
    cal = fit(dev, space, persist, probe=bool(probe_info))
    out = dict(scenario=out_name, scenario_id=sid, cal=cal, probe=probe_info, max_duration=a.max_duration, fitted_on="dev", ts=time.strftime("%Y-%m-%d"))
    rows = []
    for nm, its in (("dev", dev), ("test", test)):
        if not its:
            continue
        m = evaluate(its, cal)
        out[nm] = m
        rows.append(dict(split=nm, **m))
    # reference: threshold-only
    base = dict(mode="zeroshot")                       # reference: plain zero-shot CLIP threshold, no gates, no probe
    base["threshold"] = fit_threshold(dev, base)
    out["threshold_only"] = dict(cal=base, **{nm: evaluate(its, base) for nm, its in (("dev", dev), ("test", test)) if its})
    out["promotion_verdict"] = E.verdict_of(out.get("test"))
    E.jdump(E.RESULTS / f"fit_{out_name}.json", out)
    cols = ["split", "n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour", "video_recall"]
    md = [f"# Verifier fit: {out_name} (id {sid})", "", f"Fitted on DEV only. Calibration: `{json.dumps(cal)}`", "", E.md_table(rows, cols), "",
          "Threshold-only reference (no gates): " + json.dumps({k: {x: v[x] for x in ('tp', 'fp', 'fn', 'recall', 'fa_videos')} for k, v in out['threshold_only'].items() if k in ('dev', 'test')}),
          "", f"Promotion verdict: **{'PROMOTE' if out['promotion_verdict']['promote'] else 'NOT YET'}** ({'; '.join(out['promotion_verdict']['reasons'])})", ""]
    (E.RESULTS / f"fit_{out_name}.md").write_text("\n".join(md))
    print("\n".join(md))
    if a.write:
        d = E.jload(CAL_PATH, {"version": 1, "scenarios": {}})
        n_pos = sum(1 for r, _ in dev if not r.get("negative"))
        n_neg = sum(1 for r, _ in dev if r.get("negative"))
        entry = dict(cal, n_pos=n_pos, n_neg=n_neg, fit_split="dev", calibrated=out["ts"],
                     test_recall=(out.get("test") or {}).get("recall"), test_fa_videos=(out.get("test") or {}).get("fa_videos"))
        if sid in (11, 38, 15, 13, 45):
            entry["temporal"] = True
        d["scenarios"][str(sid)] = entry
        if sid == 11:
            d["scenarios"]["45"] = dict(entry)
        E.jdump(CAL_PATH, d)
        print("wrote", CAL_PATH)


if __name__ == "__main__":
    main()
