"""Training / evaluation helpers for scripts/eval_fall_ml.py (kept out of src: needs sklearn + the dataset harness)."""
from __future__ import annotations

import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import eval_pipeline as E
import eval_rules as R
from eval_fall_ml import records
from vitasense.evals import metrics as M
from vitasense.scenarios import rules_fall_ml as FM

CACHE = E.CACHE / "fall_ml"
LABEL_PAD = 0.25
POSE_FEATS = {"ang_pre", "ang_end", "d_ang", "ang_max", "hh_pre", "hh_end", "d_hh", "kp_conf", "pose_frac",
              "hip_rel_end", "hip_drop", "sh_hip_dy_end", "ang_rate", "nose_drop", "hip_rel_pre", "ankle_conf"}
BEND_GATE = {"hip_rel_end": 0.3, "hn_end": 0.62}   # physical prior (see TreeModel._bend_gate); dev OOF / test effect in docs/EVALS.md 3.12


def src_of(r):
    return r["source"].split(" (")[0]


def build(split_recs, tag):
    """Per-video window matrices from cached observations -> dict video -> (rec, tids, ts, X, y). Cached on disk."""
    cp = CACHE / f"windows_{tag}.pkl"
    out = {}
    if cp.exists():
        out = pickle.loads(cp.read_bytes())
    new = False
    for r in split_recs:
        key = r["video"]
        if key in out:
            continue
        obs = R.get_obs(r, ("coco", "pose"), 6.0, False)
        if obs is None:
            continue
        ivs = [] if r.get("negative") else [(i["start"], i["end"]) for i in r["intervals"]]
        tids, ts, X, y = [], [], [], []
        for tid, t, v, _tr in FM.track_windows(obs):
            tids.append(tid); ts.append(t); X.append(v)
            y.append(int(any(a - LABEL_PAD <= t <= b + LABEL_PAD for a, b in ivs)))
        out[key] = (r, np.array(tids), np.array(ts), np.array(X, float).reshape(-1, len(FM.FEATURES)), np.array(y), obs.duration)
        new = True
    if new:
        cp.write_bytes(pickle.dumps(out))
    keep = {r["video"] for r in split_recs}   # the cache may hold videos the caller filtered out (e.g. low resolution)
    return {k: v for k, v in out.items() if k in keep}


def stack(wins, cols=None):
    X = np.vstack([w[3] for w in wins.values() if len(w[3])])
    y = np.concatenate([w[4] for w in wins.values() if len(w[3])])
    g = np.concatenate([[k] * len(w[3]) for k, w in wins.items() if len(w[3])])
    if cols is not None:
        X = X[:, cols]
    return X, y, g


def fit_gb(X, y, seed=0, n=120):
    from sklearn.ensemble import GradientBoostingClassifier
    w = np.where(y == 1, 3.0, 1.0)
    gb = GradientBoostingClassifier(n_estimators=n, max_depth=3, learning_rate=0.08, subsample=0.8, min_samples_leaf=20, random_state=seed)
    gb.fit(X, y, sample_weight=w)
    return gb


def video_events(win, predict, dec):
    """Events of one video from per-window probabilities (decoded per track)."""
    rec, tids, ts, X, y, dur = win
    if not len(ts):
        return []
    p = predict(X)
    out = []
    for tid in np.unique(tids):
        m = tids == tid
        for s, e, pk in FM.decode_events(ts[m].tolist(), p[m].tolist(), dec):
            out.append(dict(start=s, end=e, score=pk, method="rule_only", published=True))
    return out


def score_items(wins, predict, dec):
    items = [(w[0], video_events(w, predict, dec)) for w in wins.values()]
    return items


def per_video_counts(items):
    out = []
    for r, cs in items:
        mm = M.match_events([(c["start"], c["end"]) for c in cs], [(i["start"], i["end"]) for i in r.get("intervals", [])] if not r.get("negative") else [])
        out.append((len(mm["pairs"]), len(mm["fp"]), len(mm["fn"])))
    return out


def summarise(items):
    m = E.evaluate_split(items, None)
    m["ci95"] = {k: [round(x, 3) for x in v] for k, v in M.bootstrap_ci(per_video_counts(items)).items()}
    by = defaultdict(lambda: [0, 0, 0, 0])
    for r, cs in items:
        s = src_of(r)[:12]
        if r.get("negative"):
            by[s][2] += 1; by[s][3] += bool(cs)
        else:
            by[s][0] += 1
            by[s][1] += bool(M.match_events([(c["start"], c["end"]) for c in cs], [(i["start"], i["end"]) for i in r["intervals"]])["pairs"])
    m["by_source"] = {k: dict(pos=v[0], pos_hit=v[1], neg=v[2], neg_fa=v[3]) for k, v in by.items()}
    return m


def fbeta(m, beta=0.5):
    p, r = m.get("precision") or 0.0, m.get("recall") or 0.0
    return 0.0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def oof_predictions(wins, cols, folds=5, seed=0):
    """Grouped (by video) out-of-fold window probabilities on DEV -> {video: p}."""
    from sklearn.model_selection import GroupKFold
    X, y, g = stack(wins, cols)
    keys = list(wins)
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(folds).split(X, y, g):
        gb = fit_gb(X[tr], y[tr], seed)
        oof[te] = gb.predict_proba(X[te])[:, 1]
    res, i = {}, 0
    for k in keys:
        n = len(wins[k][3])
        res[k] = oof[i:i + n]
        i += n
    return res


def pick_threshold(wins, oof, grid=None):
    """(hi, pad, dev metrics) maximising F0.5 (precision-weighted, with a small penalty per false-alarm video) on the DEV out-of-fold scores."""
    grid = grid or [round(x, 2) for x in np.arange(0.25, 0.96, 0.05)]
    best = None
    for hi in grid:
        for pad in (0.5, 0.75, 1.0):
            dec = dict(hi=hi, lo=0.7 * hi, pad=pad)
            items = [(w[0], video_events(w, lambda X, k=k: oof[k], dec)) for k, w in wins.items()]
            m = E.evaluate_split(items, None)
            sc = fbeta(m) - 0.002 * m["fa_videos"]
            if best is None or sc > best[0]:
                best = (sc, hi, pad, m)
    return best[1], best[2], best[3]


def cmd_train(a):
    CACHE.mkdir(parents=True, exist_ok=True)
    recs = [r for r in records() if r.get("split") == "dev"]
    wins = build(recs, "dev")
    print(f"dev videos with windows: {len(wins)}; windows {sum(len(w[3]) for w in wins.values())}, positive windows {sum(int(w[4].sum()) for w in wins.values())}")
    exclude = set() if a.keep_position else FM.CLIP_POSITION_FEATURES
    cols = [i for i, f in enumerate(FM.FEATURES) if f not in exclude]
    feats = [FM.FEATURES[i] for i in cols]
    print(f"features: {len(feats)} (excluded {sorted(exclude)})")
    oof = oof_predictions(wins, cols)
    hi, pad, mdev = pick_threshold(wins, oof)
    print(f"dev OOF threshold hi={hi} lo={0.7 * hi:.2f} pad={pad}: P={mdev['precision']:.3f} R={mdev['recall']:.3f} FA videos {mdev['fa_videos']}/{mdev['n_neg']}")
    X, y, _ = stack(wins, cols)
    gb = fit_gb(X, y)
    model = FM.TreeModel.export(gb, feats, dict(threshold=hi, lo=round(0.7 * hi, 3), pad=pad, trained_on="dev split of evals/datasets/fall.jsonl",
                                                          n_windows=int(len(y)), n_pos_windows=int(y.sum()), label_pad=LABEL_PAD, gate=BEND_GATE,
                                                          dev_oof=dict(precision=mdev["precision"], recall=mdev["recall"], fa_videos=mdev["fa_videos"], n_neg=mdev["n_neg"])))
    FM.MODEL_PATH.write_text(json.dumps(model, separators=(",", ":")))
    print(f"wrote {FM.MODEL_PATH} ({FM.MODEL_PATH.stat().st_size / 1024:.0f} KB)")
    imp = sorted(zip(feats, gb.feature_importances_), key=lambda x: -x[1])[:12]
    print("top features:", ", ".join(f"{k} {v:.3f}" for k, v in imp))


def cmd_eval(a):
    recs = records()
    dev = build([r for r in recs if r.get("split") == "dev"], "dev")
    test = build([r for r in recs if r.get("split") == "test"], "test")
    FM.load_model.cache_clear()
    model = FM.load_model()
    hi = model.d["threshold"]
    dec = dict(hi=hi, lo=model.d["lo"], pad=model.d.get("pad", FM.DECODE["pad"]))
    res = {"threshold": hi}
    rows = []
    for sp, wins in (("dev(in-sample)", dev), ("test", test)):
        items = score_items(wins, model.predict, dec)
        m = summarise(items)
        res[f"ml_{sp}"] = m
        rows.append(dict(split=sp, impl="ML pose-sequence", **{k: m[k] for k in ("n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour", "video_recall")}))
        # rule_fall_v2 on the SAME videos
        v2 = []
        for w in wins.values():
            obs = R.get_obs(w[0], ("coco", "pose"), 6.0, False)
            cs = R.run_rule("fall", obs, {"impl": "v2"}) if obs is not None else []
            v2.append((w[0], [dict(start=c.start_ts, end=c.end_ts, score=c.score, method="rule_only", published=True) for c in cs]))
        m2 = summarise(v2)
        res[f"v2_{sp}"] = m2
        rows.append(dict(split=sp, impl="rule_fall_v2", **{k: m2[k] for k in ("n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour", "video_recall")}))
    # operating points on the held-out test split (informational: the shipped threshold was fit on dev only)
    for name, hi_ in (("sensitive (hi 0.5)", 0.5), ("precise (hi 0.8, shipped)", hi)):
        it = score_items(test, model.predict, dict(hi=hi_, lo=0.7 * hi_, pad=dec["pad"]))
        mm = summarise(it)
        res[f"ml_test_{name}"] = mm
        rows.append(dict(split="test", impl=f"ML {name}", **{k: mm[k] for k in ("n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour", "video_recall")}))
    # ablation: box-only features (no keypoints) trained on dev, scored on test
    cols = [i for i, f in enumerate(FM.FEATURES) if f not in POSE_FEATS and f not in FM.CLIP_POSITION_FEATURES]
    X, y, _ = stack(dev, cols)
    gb = fit_gb(X, y)
    box_only = lambda Xw: gb.predict_proba(Xw[:, cols])[:, 1]
    mb = summarise(score_items(test, box_only, dec))
    res["ml_box_only_test"] = mb
    rows.append(dict(split="test", impl="ML box-only (no keypoints)", **{k: mb[k] for k in ("n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour", "video_recall")}))
    E.jdump(E.RESULTS / f"fall_ml{('_' + a.tag) if a.tag else ''}.json", res)
    cols_md = ["split", "impl", "n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour", "video_recall"]
    md = ["# Fall: learned pose-sequence model vs rule_fall_v2 (same videos)", "",
          f"Model trained on DEV only (grouped 5-fold OOF picks the threshold hi={hi}, lo={model.d['lo']}); event IoU >= 0.3; "
          "dev rows are in-sample for ML (training data), test is held out. Observations: coco+pose 6 fps.", "", E.md_table(rows, cols_md), ""]
    for key in ("ml_test", "v2_test", "ml_box_only_test"):
        md.append(f"{key} 95% bootstrap CI over videos: " + json.dumps(res[key]["ci95"]))
        md.append(f"{key} by source: " + "; ".join(f"{k}: pos {v['pos_hit']}/{v['pos']}, neg FA {v['neg_fa']}/{v['neg']}" for k, v in res[key]["by_source"].items()))
    (E.RESULTS / f"fall_ml{('_' + a.tag) if a.tag else ''}.md").write_text("\n".join(md))
    print("\n".join(md))


def cmd_verify(a):
    """Stage 2: CLIP verifier (scenario 6 prompts) on the ML candidates of dev+test; the verifier threshold is fit on DEV candidates only."""
    import tempfile
    from vitasense.scenarios import verifier as V
    recs = records()
    FM.load_model.cache_clear()
    out = {}
    cache = V.EmbCache(str(CACHE / "verifier_cache"))
    t0 = time.time()
    for sp in ("dev", "test"):
        rows = []
        for r in [x for x in recs if x.get("split") == sp]:
            obs = R.get_obs(r, ("coco", "pose"), 6.0, False)
            if obs is None:
                continue
            cs = FM.rule_fall_ml(obs, {}, 6)
            for c in cs:
                with tempfile.TemporaryDirectory() as ev:
                    v = V.verify_candidate(c, ev, cache)
                rows.append(dict(video=r["video"], start=c.start_ts, end=c.end_ts, p=c.score, clip=float(v.confidence), verdict=v.verdict, method=v.method))
        out[sp] = rows
        print(f"{sp}: {len(rows)} candidates verified [{time.time() - t0:.0f}s]", flush=True)
        cache.flush()
    V.unload()
    E.jdump(CACHE / "verified.json", out)


def cmd_verify_report(a):
    """Compare ML-alone with ML + verifier (threshold fit on dev candidates, applied to test)."""
    ver = json.loads((CACHE / "verified.json").read_text())
    recs = {r["video"]: r for r in records()}
    split_recs = {sp: [r for r in recs.values() if r.get("split") == sp and E.vid_path(r).exists()] for sp in ("dev", "test")}

    def items(sp, thr):
        by = defaultdict(list)
        for c in ver[sp]:
            if c["clip"] >= thr:
                by[c["video"]].append(dict(start=c["start"], end=c["end"], score=c["p"], method="rule_only", published=True))
        got = {r["video"] for r in split_recs[sp] if R.get_obs(r, ("coco", "pose"), 6.0, False) is not None}
        return [(recs[v], by.get(v, [])) for v in got]

    best = None
    for thr in [0.0] + [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]:
        m = E.evaluate_split(items("dev", thr), None)
        sc = fbeta(m) - 0.002 * m["fa_videos"]
        if best is None or sc > best[0]:
            best = (sc, thr, m)
    thr = best[1]
    rows = []
    res = {"verifier_threshold": thr}
    for label, t in (("ML alone", 0.0), (f"ML + CLIP verifier (thr {thr}, fit on dev)", thr)):
        for sp in ("dev", "test"):
            it = items(sp, t)
            m = summarise(it)
            res[f"{label}|{sp}"] = m
            rows.append(dict(split=sp + ("(in-sample)" if sp == "dev" else ""), impl=label, **{k: m[k] for k in ("n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour")}))
    E.jdump(E.RESULTS / "fall_ml_verifier.json", res)
    md = ["# Fall ML candidates + CLIP verifier (stage 2)", "", E.md_table(rows, ["split", "impl", "n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour"]), ""]
    for k, v in res.items():
        if k.endswith("|test"):
            md.append(f"{k} 95% CI: " + json.dumps(v["ci95"]))
    (E.RESULTS / "fall_ml_verifier.md").write_text("\n".join(md))
    print("\n".join(md))
