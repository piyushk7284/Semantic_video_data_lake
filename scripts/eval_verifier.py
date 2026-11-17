#!/usr/bin/env python
"""Validate scenarios WITHOUT a VLM: rule candidates -> lightweight CLIP verifier -> clip-level precision/recall.

Stages (run one at a time; heavy: take /private/tmp/claude-501/heavy.lock first):
  scores     per labelled clip: observations (cached) -> rule -> verifier scores for the top candidates
             -> evals/validation/verifier_scores.json  (resumable per (scenario, clip))
  calibrate  per scenario: threshold = lowest value with 0 false-alarm clips; writes scenarios/verifier_cal.json,
             evals/validation/<id>.md records and (with --promote) enabled.json statuses
  probe      optional few-shot logistic-regression probe from the candidate crops of the scores stage (grouped CV)

    PYTHONPATH=src .venv/bin/python scripts/eval_verifier.py scores --ids 6,11,38
    PYTHONPATH=src .venv/bin/python scripts/eval_verifier.py calibrate --ids 6,11,38 [--promote]

Labels: evals/validation/verifier_labels.json {"<id>": {"pos": [...], "neg": [...], "note": "..."}} (paths relative to the repo);
created by `labels` from person_labels.json, the demo_dataset manifest and the UCF/stock clips in test_dataset/.
Calibration and evaluation use the SAME clips: reported precision/recall are optimistic (no held-out split exists).
Promotion bar (enabled.json): >= 5 positive and >= 8 negative clips, 0 false-alarm clips, recall >= 50%.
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
sys.path.insert(0, str(ROOT / "scripts"))

VAL = ROOT / "evals" / "validation"
LABELS = VAL / "verifier_labels.json"
SCORES = VAL / "verifier_scores.json"
EVID = VAL / "verifier_evidence"
CACHE = VAL / "_cache"
OBS = VAL / "_obs_full"
PERSON_IDS = (6, 10)
MIN_POS, MIN_NEG, MIN_RECALL = 5, 8, 0.5
SAME_RULE = {45: 11}            # 45 shares scenario 11's detector and verifier prompts


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def jload(p, d):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return d


def jsave(p, o):
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(o, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    tmp.replace(p)


# ───────────────────────── labels ─────────────────────────

def build_labels():
    L = {}
    pl = jload(VAL / "person_labels.json", {})
    for sid in ("6", "10"):
        if sid in pl:
            L[sid] = dict(pos=pl[sid]["pos"], neg=pl[sid]["neg"], note="GMDCSA24 staged falls + ADL (person_labels.json)")
    man = jload(ROOT / "demo_dataset" / "manifest.json", {"clips": []})["clips"]
    demo = {c["file"]: set(c["scenario_numbers"]) for c in man if (ROOT / "demo_dataset" / c["file"]).exists()}
    rel = lambda f: f"demo_dataset/{f}"
    generic_neg = [rel(f) for f, s in demo.items() if not s & {3, 4, 5, 6, 10, 19, 26, 28, 37, 38, 40, 42, 43}]
    cat = jload(ROOT / "test_dataset" / "dataset_catalog.json", [])
    fire = [c["path"] for c in cat if c["ground_truth"].get("label") == "fire" and (ROOT / c["path"]).exists()]
    nonfire = [c["path"] for c in cat if c["ground_truth"].get("label") == "non_fire" and (ROOT / c["path"]).exists()]
    expl = [c["path"] for c in cat if c["ground_truth"].get("label") in ("Explosion", "Eplosion") and (ROOT / c["path"]).exists()]
    street = [c["path"] for c in cat if c["category"] in ("09_street_pedestrians", "08_traffic_mobility") and (ROOT / c["path"]).exists()][:8]
    hq_fire = [f"demo_videos_hq/{n}.mp4" for n in ("chemical-fire-smoke", "fire-and-smoke-forest", "sudden-flame-ignition") if (ROOT / f"demo_videos_hq/{n}.mp4").exists()]
    hq_neg = [f"demo_videos_hq/{n}.mp4" for n in ("street_pedestrians_1080p", "supermarket_checkout_retail_1080p", "classroom", "highway_traffic_monitoring_1080p") if (ROOT / f"demo_videos_hq/{n}.mp4").exists()]
    neg_pool = generic_neg + nonfire + street + hq_neg
    L["11"] = dict(pos=fire + hq_fire, neg=neg_pool, note="generic fire clips (stock + hq demo); kitchen/construction context is NOT matched")
    L["45"] = dict(L["11"], note="same detector and clips as 11 (construction context not matched)")
    L["38"] = dict(pos=expl, neg=neg_pool + fire + hq_fire, note="UCF-Crime Explosion clips; fire clips are hard negatives")
    L["27"] = dict(pos=[p for p in ("test_dataset/10_weapons_shooting/Shooting002_x264.mp4",) if (ROOT / p).exists()],
                   neg=neg_pool, note="only ONE weapon clip (UCF Shooting002, low-res) exists on disk")
    L["28"] = dict(pos=[rel(f) for f, s in demo.items() if 28 in s], neg=neg_pool + [rel(f) for f, s in demo.items() if 19 in s and 28 not in s],
                   note="3 demo_dataset clips are labelled 28 (people lingering, IR night / ring camera)")
    L["19"] = dict(pos=[rel(f) for f, s in demo.items() if 19 in s], neg=neg_pool + fire + hq_fire, note="demo_dataset night-intrusion clips")
    jsave(LABELS, L)
    return L


# ───────────────────────── observations ─────────────────────────

def get_obs(sid, path):
    from vitasense import scenarios as S
    from vitasense.scenarios import observations as O
    sid = SAME_RULE.get(sid, sid)
    if sid in PERSON_IDS:
        import eval_person_scenarios as EP
        return EP.build_obs(Path(path), EP.PASSES[sid])
    passes = S.passes_for([sid])
    obs = S.prepare_observations(str(path), {}, cache_dir=str(OBS), passes=passes)
    return obs


def top_candidates(sid, path, obs, k=4):
    from vitasense import scenarios as S
    rs = SAME_RULE.get(sid, sid)
    cfg = {"obs": obs, "max_candidates": k}
    if rs == 27:
        cfg["weapon_mode"] = "strict"
    cs = S.detect(rs, str(path), None, cfg, include_candidates=True)
    for c in cs:
        c.scenario_id = sid
    return cs


# ───────────────────────── stage: scores ─────────────────────────

def stage_scores(ids):
    from vitasense.scenarios import observations as O, verifier as VF
    L = jload(LABELS, None) or build_labels()
    scores = jload(SCORES, {})
    cache = VF.EmbCache(str(CACHE))
    for sid in ids:
        lab = L.get(str(sid))
        if not lab:
            log(f"no labels for {sid}")
            continue
        res = scores.setdefault(str(sid), {})
        for role in ("pos", "neg"):
            for clip in lab[role]:
                if clip in res:
                    continue
                p = ROOT / clip
                if not p.exists():
                    continue
                t0 = time.time()
                row = dict(role=role, cands=[], error=None)
                try:
                    obs = get_obs(sid, p)
                    cs = top_candidates(sid, p, obs)
                    obs = None
                    for c in cs:
                        v = VF.verify_candidate(c, str(EVID / str(sid)), cache)
                        row["cands"].append(dict(start=c.start_ts, end=c.end_ts, rule_score=c.score, hits=c.meta.get("hits"), reason=c.reason[:140],
                                                 score=v.confidence, verdict=v.verdict, method=v.method, vreason=v.reason,
                                                 clip_scores=v.scores, evidence=v.evidence_paths, box=c.box, ev_ts=c.evidence_ts))
                except Exception as e:
                    traceback.print_exc()
                    row["error"] = str(e)
                res[clip] = row
                O.free_models()
                gc.collect()
                log(f"[{sid}] {role} {Path(clip).name[:44]:44} cands={len(row['cands'])} "
                    f"max={max([c['score'] for c in row['cands']] or [0]):.2f} {time.time()-t0:.0f}s {row['error'] or ''}")
                jsave(SCORES, scores)
                cache.flush()
    VF.unload()


# ───────────────────────── stage: calibrate ─────────────────────────

def clip_score(row):
    """A clip alerts when ANY candidate passes: its score is the max candidate verifier score (0 = no candidate)."""
    return max([c["score"] for c in row["cands"] if c["verdict"] in ("yes", "no")] or [0.0]) if row["cands"] else 0.0


def evaluate(sid, rows, thr):
    pos = [r for r in rows.values() if r["role"] == "pos" and not r["error"]]
    neg = [r for r in rows.values() if r["role"] == "neg" and not r["error"]]
    tp = sum(clip_score(r) >= thr and bool(r["cands"]) for r in pos)
    fp = sum(clip_score(r) >= thr and bool(r["cands"]) for r in neg)
    rule_tp = sum(bool(r["cands"]) for r in pos)
    rule_fp = sum(bool(r["cands"]) for r in neg)
    return dict(n_pos=len(pos), n_neg=len(neg), tp=tp, fp=fp, rule_tp=rule_tp, rule_fp=rule_fp,
                precision=round(tp / (tp + fp), 3) if tp + fp else None, recall=round(tp / len(pos), 3) if pos else None,
                rule_precision=round(rule_tp / (rule_tp + rule_fp), 3) if rule_tp + rule_fp else None)


def pick_threshold(rows):
    neg_max = max([clip_score(r) for r in rows.values() if r["role"] == "neg" and not r["error"] and r["cands"]] or [0.0])
    thr = 0.5 if neg_max == 0 else min(0.995, round(neg_max + 0.01, 3))
    return max(0.5, thr) if neg_max < 0.5 else thr, neg_max


def stage_calibrate(ids, promote):
    from vitasense.scenarios import verifier as VF
    L = jload(LABELS, {})
    scores = jload(SCORES, {})
    cal = {"version": 1, "model": "%s/%s" % VF.model_name(), "scenarios": {str(k): v for k, v in VF.load_cal(True).items()}}
    enabled_p = ROOT / "src" / "vitasense" / "scenarios" / "enabled.json"
    en = jload(enabled_p, {"version": 1, "scenarios": {}})
    summary = {}
    for sid in ids:
        rows = scores.get(str(sid))
        if not rows:
            continue
        thr, neg_max = pick_threshold(rows)
        ev = evaluate(sid, rows, thr)
        e = {k: v for k, v in cal["scenarios"].get(str(sid), {}).items() if k in ("min_duration", "min_hits", "specialist_min", "mode", "top_k")}
        if sid == 27:
            e.update(min_hits=3, min_duration=1.0, specialist_min=0.5)
        e.update(threshold=thr, mode=e.get("mode", "zeroshot"), n_pos=ev["n_pos"], n_neg=ev["n_neg"], max_neg_score=round(neg_max, 3),
                 recall_at_threshold=ev["recall"], calibrated=time.strftime("%Y-%m-%d"))
        cal["scenarios"][str(sid)] = e
        ok = ev["n_pos"] >= MIN_POS and ev["n_neg"] >= MIN_NEG and ev["fp"] == 0 and (ev["recall"] or 0) >= MIN_RECALL and neg_max < 0.995
        summary[sid] = dict(ev, threshold=thr, status="validated" if ok else "needs_revalidation")
        write_record(sid, rows, L.get(str(sid), {}), thr, ev, ok)
        if promote:
            cur = en["scenarios"].setdefault(str(sid), {})
            if ok:
                cur.update(status="validated", reason=f"validated without VLM: CLIP verifier + rule, {ev['n_pos']} pos / {ev['n_neg']} neg clips, "
                           f"0 false alarms, recall {ev['recall']:.0%} (calibrated on the same clips, optimistic); see evals/validation/{sid}.md",
                           validation_evidence=f"evals/validation/{sid}.md")
            else:
                why = (f"{ev['n_pos']} pos/{ev['n_neg']} neg clips, {ev['fp']} false alarm(s), recall {ev['recall']}" if ev["n_pos"] else "no labelled footage")
                cur.update(status="needs_revalidation" if cur.get("status") in ("validated", "needs_revalidation") else cur.get("status", "candidate"),
                           reason=f"VLM removed; re-gated with the CLIP verifier: bar not met ({why}); see evals/validation/{sid}.md",
                           validation_evidence=f"evals/validation/{sid}.md")
    VF.save_json_atomic(VF.CAL_PATH, cal)
    if promote:
        jsave(enabled_p, en)
    print(json.dumps(summary, indent=1))
    return summary


def write_record(sid, rows, lab, thr, ev, ok):
    L = [f"# Validation record: scenario {sid} (no VLM: rule + CLIP verifier)", "",
         f"Verifier: {'/'.join(__import__('vitasense.scenarios.verifier', fromlist=['x']).model_name())}, zero-shot positive-vs-hard-negative prompt margin, threshold **{thr}** "
         f"(lowest value giving 0 false-alarm clips; calibrated and evaluated on the SAME clips, so the numbers below are optimistic).", "",
         f"Labels: {lab.get('note', '')}", "",
         f"Result: positives alerted {ev['tp']}/{ev['n_pos']} (rule alone {ev['rule_tp']}/{ev['n_pos']}); negatives with alert {ev['fp']}/{ev['n_neg']} "
         f"(rule alone {ev['rule_fp']}/{ev['n_neg']}). Clip-level precision {ev['precision']}, recall {ev['recall']}.",
         f"Promotion bar (>= {MIN_POS} pos, >= {MIN_NEG} neg, 0 false alarms, recall >= {MIN_RECALL:.0%}): **{'MET' if ok else 'NOT met'}**.", "",
         "| clip | role | rule cands | best verifier score | alert | note |", "|---|---|---|---|---|---|"]
    for clip, r in sorted(rows.items(), key=lambda kv: (kv[1]["role"], kv[0])):
        s = clip_score(r)
        top = max(r["cands"], key=lambda c: c["score"]) if r["cands"] else None
        L.append(f"| {clip} | {r['role']} | {len(r['cands'])} | {s:.2f} | {'yes' if r['cands'] and s >= thr else 'no'} | "
                 f"{(r['error'] or '')[:40] if r['error'] else (top['vreason'][:70] if top else 'no candidate')} |")
    (VAL / f"{sid}.md").write_text("\n".join(L) + "\n")


# ───────────────────────── stage: probe ─────────────────────────

def stage_probe(ids):
    """Fit a logistic-regression probe on candidate-crop embeddings (clip role = label) and report grouped-CV AUC vs zero-shot."""
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from vitasense.scenarios import verifier as VF
    scores = jload(SCORES, {})
    cache = VF.EmbCache(str(CACHE))
    for sid in ids:
        X, y, g, zs = [], [], [], []
        for clip, r in scores.get(str(sid), {}).items():
            for c in r["cands"]:
                for pth in c["evidence"]:
                    if Path(pth).exists():
                        X.append(cache.get([pth])[0]); y.append(1 if r["role"] == "pos" else 0); g.append(clip); zs.append(c["score"])
        if len(set(y)) < 2 or sum(y) < 5:
            log(f"[{sid}] probe skipped: {len(y)} crops, {sum(y)} positive")
            continue
        X, y, g = np.stack(X), np.array(y), np.array(g)
        pred = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=min(5, len(set(g)))).split(X, y, g):
            if len(set(y[tr])) < 2:
                continue
            p = VF.fit_probe(sid, X[tr], y[tr], save=False)
            w, b = np.array(p["w"]), p["b"]
            pred[te] = 1 / (1 + np.exp(-(X[te] @ w + b)))
        auc_p, auc_z = roc_auc_score(y, pred), roc_auc_score(y, zs)
        log(f"[{sid}] crops={len(y)} grouped-CV AUC probe={auc_p:.3f} zero-shot={auc_z:.3f}")
        if auc_p > auc_z + 0.03:
            VF.fit_probe(sid, X, y, save=True)
            log(f"[{sid}] probe saved (set mode='probe' in verifier_cal.json to use it)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["labels", "scores", "calibrate", "probe"])
    ap.add_argument("--ids", default="6,10,11,45,38,27,28,19")
    ap.add_argument("--promote", action="store_true")
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",")]
    if a.stage == "labels":
        print({k: (len(v["pos"]), len(v["neg"])) for k, v in build_labels().items()})
    elif a.stage == "scores":
        stage_scores(ids)
    elif a.stage == "calibrate":
        stage_calibrate(ids, a.promote)
    else:
        stage_probe(ids)


if __name__ == "__main__":
    main()
