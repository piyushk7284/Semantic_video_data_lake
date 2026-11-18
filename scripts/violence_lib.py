"""Training / evaluation helpers for scripts/eval_violence.py (fight 30 + aggression 53 learned pose-interaction model; vandalism 54)."""
from __future__ import annotations

import json
import pickle
from collections import defaultdict

import numpy as np

import eval_pipeline as E
import eval_rules as R
from eval_violence import fight_records, vandal_records
from vitasense.evals import metrics as M
from vitasense.scenarios import rules_violence as V

CACHE = E.CACHE / "violence"
LABEL_PAD = 0.5          # windows within 0.5 s of an annotated interval count as positive
IGNORE_PAD = 2.0         # ... and windows 0.5-2 s outside it are ambiguous (coarse labels) and dropped from training


def src_of(r):
    return r["source"].split(" (")[0]


def build(recs, tag, fn=V.window_matrix):
    """video -> (rec, window starts, X, y, ignore-mask, duration) from cached observations. Cached on disk."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cp = CACHE / f"windows_{tag}.pkl"
    out = pickle.loads(cp.read_bytes()) if cp.exists() else {}
    new = False
    want = {r["video"] for r in recs}
    for r in recs:
        if r["video"] in out:
            continue
        obs = R.get_obs(r, ("coco", "pose"), 6.0, False)
        if obs is None:
            continue
        ts, X = fn(obs)
        ivs = [] if r.get("negative") else [(i["start"], i["end"]) for i in r["intervals"]]
        c = ts + 0.5 * V.WIN
        y = np.array([int(any(a - LABEL_PAD <= t <= b + LABEL_PAD for a, b in ivs)) for t in c])
        ign = np.array([int(not yy and any(a - IGNORE_PAD <= t <= b + IGNORE_PAD for a, b in ivs)) for t, yy in zip(c, y)])
        out[r["video"]] = (r, ts, X, y, ign, obs.duration)
        new = True
    if new:
        cp.write_bytes(pickle.dumps(out))
    return {k: v for k, v in out.items() if k in want}     # the cache may hold videos that load_dataset() now filters out (low resolution)


def stack(wins, drop_ignored=True):
    Xs, ys, gs = [], [], []
    for k, w in wins.items():
        if not len(w[1]):
            continue
        keep = (w[4] == 0) if drop_ignored else np.ones(len(w[1]), bool)
        Xs.append(w[2][keep]); ys.append(w[3][keep]); gs += [k] * int(keep.sum())
    return np.vstack(Xs), np.concatenate(ys), np.array(gs)


def fit_gb(X, y, seed=0, n=150):
    from sklearn.ensemble import GradientBoostingClassifier
    # class-balanced sample weights: positive windows are rarer, and labels inside XD-Violence intervals are coarse
    w = np.where(y == 1, max(1.0, (y == 0).sum() / max((y == 1).sum(), 1)) ** 0.5, 1.0)
    gb = GradientBoostingClassifier(n_estimators=n, max_depth=3, learning_rate=0.06, subsample=0.8, min_samples_leaf=15, random_state=seed)
    gb.fit(X, y, sample_weight=w)
    return gb


def events(w, p, dec):
    return [dict(start=s, end=e, score=pk, method="rule_only", published=True) for s, e, pk in V.decode(w[1], p, dec, w[5])]


def per_video_counts(items):
    out = []
    for r, cs in items:
        mm = M.match_events([(c["start"], c["end"]) for c in cs], [] if r.get("negative") else [(i["start"], i["end"]) for i in r["intervals"]])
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


def oof(wins, folds=5, seed=0):
    from sklearn.model_selection import GroupKFold
    keys = [k for k in wins if len(wins[k][1])]
    X, y, g = stack({k: wins[k] for k in keys}, drop_ignored=False)
    ign = np.concatenate([wins[k][4] for k in keys])
    res = np.zeros(len(y))
    for tr, te in GroupKFold(folds).split(X, y, g):
        tr = tr[ign[tr] == 0]
        gb = fit_gb(X[tr], y[tr], seed)
        res[te] = gb.predict_proba(X[te])[:, 1]
    out, i = {}, 0
    for k in keys:
        n = len(wins[k][1]); out[k] = res[i:i + n]; i += n
    return out


def f_beta(m, beta):
    p, r = m.get("precision") or 0.0, m.get("recall") or 0.0
    return 0.0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def pick(wins, oofp, tier):
    """Operating point on DEV out-of-fold scores: fight = precision-weighted (F0.5 minus a per-false-alarm-video penalty), aggression = F1."""
    base = V.DEFAULTS[tier]
    best = None
    for hi in [round(x, 2) for x in np.arange(0.2, 0.96, 0.05)]:
        for min_len in ((2.0, 3.0) if tier == "fight" else (1.0, 2.0)):
            dec = {**base, "hi": hi, "lo": round(0.7 * hi, 3), "min_len": min_len}
            items = [(w[0], events(w, oofp[k], dec)) for k, w in wins.items() if k in oofp]
            m = E.evaluate_split(items, None)
            sc = f_beta(m, 0.5 if tier == "fight" else 1.0) - (0.004 if tier == "fight" else 0.001) * m["fa_videos"]
            if best is None or sc > best[0]:
                best = (sc, dec, m)
    return best[1], best[2]


def cmd_train(a):
    recs = [r for r in fight_records() if r.get("split") == "dev"]
    wins = build(recs, "fight_dev")
    npos = sum(int(w[3].sum()) for w in wins.values())
    print(f"dev videos {len(wins)} (pos {sum(1 for w in wins.values() if not w[0].get('negative'))}); windows {sum(len(w[1]) for w in wins.values())}, positive windows {npos}")
    op = oof(wins)
    dec, md = {}, {}
    for tier in ("fight", "aggression"):
        dec[tier], md[tier] = pick(wins, op, tier)
        m = md[tier]
        print(f"{tier}: dev OOF {dec[tier]}  P={m['precision']:.3f} R={m['recall']:.3f} FA videos {m['fa_videos']}/{m['n_neg']}")
    X, y, _ = stack(wins)
    gb = fit_gb(X, y)
    model = V.TreeModel.export(gb, V.FEATURES, dict(decode={k: {kk: vv for kk, vv in d.items()} for k, d in dec.items()},
                                                    trained_on="dev split of evals/datasets/fight.jsonl (XD-Violence + UCF-Crime fighting/assault/abuse) + normal.jsonl negatives",
                                                    n_windows=int(len(y)), n_pos_windows=int(y.sum()),
                                                    dev_oof={t: dict(precision=md[t]["precision"], recall=md[t]["recall"], fa_videos=md[t]["fa_videos"], n_neg=md[t]["n_neg"]) for t in md}))
    V.MODEL_PATH.write_text(json.dumps(model, separators=(",", ":")))
    print(f"wrote {V.MODEL_PATH} ({V.MODEL_PATH.stat().st_size / 1024:.0f} KB)")
    imp = sorted(zip(V.FEATURES, gb.feature_importances_), key=lambda x: -x[1])[:12]
    print("top features:", ", ".join(f"{k} {v:.3f}" for k, v in imp))


def cmd_eval(a):
    recs = fight_records()
    dev = build([r for r in recs if r.get("split") == "dev"], "fight_dev")
    test = build([r for r in recs if r.get("split") == "test"], "fight_test")
    V.load_model.cache_clear()
    model = V.load_model()
    res, rows = {}, []
    cols = ["n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour", "video_recall"]
    for sp, wins in (("dev(in-sample)", dev), ("test", test)):
        for tier in ("fight", "aggression"):
            dec = {**V.DEFAULTS[tier], **model.d.get("decode", {}).get(tier, {})}
            items = [(w[0], events(w, model.predict(w[2]) if len(w[1]) else np.zeros(0), dec)) for w in wins.values()]
            m = summarise(items)
            res[f"{tier}_{sp}"] = m
            rows.append(dict(split=sp, impl=f"learned model, {tier} op.pt", **{k: m[k] for k in cols}))
        old = []
        for w in wins.values():
            obs = R.get_obs(w[0], ("coco", "pose"), 6.0, False)
            cs = R.run_rule("fight", obs, {}) if obs is not None else []
            old.append((w[0], [dict(start=c.start_ts, end=c.end_ts, score=c.score, method="rule_only", published=True) for c in cs]))
        mo = summarise(old)
        res[f"old_rule_{sp}"] = mo
        rows.append(dict(split=sp, impl="old rule (rules_fight.py: motion burst + pose)", **{k: mo[k] for k in cols}))
    E.jdump(E.RESULTS / f"violence_fight{('_' + a.tag) if a.tag else ''}.json", res)
    md = ["# Fight / aggression: learned pose-interaction model vs the old rule (same videos)", "",
          "Model fit on DEV only (grouped 5-fold OOF picks the operating points); event IoU >= 0.3; dev rows are in-sample, test is held out. "
          "Observations: coco+pose at 6 fps (`obs_shared`). Rule/model only, no CLIP verifier.", "", E.md_table(rows, ["split", "impl"] + cols), ""]
    for key in ("fight_test", "aggression_test", "old_rule_test"):
        md.append(f"{key} 95% bootstrap CI over videos: " + json.dumps(res[key]["ci95"]))
        md.append(f"{key} by source: " + "; ".join(f"{k}: pos {v['pos_hit']}/{v['pos']}, neg FA {v['neg_fa']}/{v['neg']}" for k, v in res[key]["by_source"].items()))
    (E.RESULTS / f"violence_fight{('_' + a.tag) if a.tag else ''}.md").write_text("\n".join(md))
    print("\n".join(md))


def cmd_vandal(a):
    """Vandalism (54): person-at-parked-object rule on cached observations; dev for sanity, test held out (rule is hand-set)."""
    from vitasense.scenarios import rules_vandal as VD
    cfg = {}
    for kv in a.set:
        k, v = kv.split("=")
        cfg[k] = float(v)
    recs = vandal_records()
    items = {"dev": [], "test": []}
    miss = 0
    for r in recs:
        obs = R.get_obs(r, ("coco", "pose"), 6.0, False)
        if obs is None:
            miss += 1
            continue
        cs = VD.rule_vandal(obs, cfg, 54)
        items[r.get("split", "test")].append((r, [dict(start=c.start_ts, end=c.end_ts, score=c.score, method="rule_only", published=True) for c in cs]))
    cols = ["n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour", "video_recall"]
    rows, res = [], {}
    for sp, its in items.items():
        m = summarise(its)
        res[sp] = m
        rows.append(dict(split=sp, **{k: m[k] for k in cols}))
    md = [f"# Vandalism (54) rule-only eval {a.tag}", "", f"cfg={cfg}; missing obs: {miss}; coarse video-level positives (UCF train) use the whole clip as the interval.", "",
          E.md_table(rows, ["split"] + cols), ""]
    for sp in res:
        md.append(f"{sp} by source: " + "; ".join(f"{k}: pos {v['pos_hit']}/{v['pos']}, neg FA {v['neg_fa']}/{v['neg']}" for k, v in res[sp]["by_source"].items()))
    E.jdump(E.RESULTS / f"violence_vandal{('_' + a.tag) if a.tag else ''}.json", res)
    (E.RESULTS / f"violence_vandal{('_' + a.tag) if a.tag else ''}.md").write_text("\n".join(md))
    print("\n".join(md))


def cmd_verify(a):
    """Stage 2: CLIP verifier on the candidates of the learned model (fight -> scenario 30 prompts, aggression -> 53), dev + test."""
    import tempfile
    import time
    from vitasense.scenarios import verifier as VR
    V.load_model.cache_clear()
    cache = VR.EmbCache(str(CACHE / "verifier_cache"))
    out, t0 = {}, time.time()
    for tier, sid, rule in (("fight", 30, V.rule_fight), ("aggression", 53, V.rule_aggression)):
        for sp in ("dev", "test"):
            rows = []
            for r in [x for x in fight_records() if x.get("split") == sp]:
                obs = R.get_obs(r, ("coco", "pose"), 6.0, False)
                if obs is None:
                    continue
                for c in rule(obs, {}, sid):
                    with tempfile.TemporaryDirectory() as ev:
                        v = VR.verify_candidate(c, ev, cache)
                    rows.append(dict(video=r["video"], start=c.start_ts, end=c.end_ts, p=c.score, clip=float(v.confidence), verdict=v.verdict, method=v.method))
            out[f"{tier}|{sp}"] = rows
            print(f"{tier} {sp}: {len(rows)} candidates verified [{time.time() - t0:.0f}s]", flush=True)
            cache.flush()
    VR.unload()
    E.jdump(CACHE / "verified.json", out)


def cmd_verify_report(a):
    ver = json.loads((CACHE / "verified.json").read_text())
    recs = {r["video"]: r for r in fight_records()}
    have = {sp: [r for r in recs.values() if r.get("split") == sp and R.get_obs(r, ("coco", "pose"), 6.0, False) is not None] for sp in ("dev", "test")}

    def items(tier, sp, thr):
        by = defaultdict(list)
        for c in ver[f"{tier}|{sp}"]:
            if c["clip"] >= thr:
                by[c["video"]].append(dict(start=c["start"], end=c["end"], score=c["p"], method="rule_only", published=True))
        return [(r, by.get(r["video"], [])) for r in have[sp]]

    cols = ["n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour"]
    rows, res = [], {}
    for tier in ("fight", "aggression"):
        best = None
        for thr in [0.0] + [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]:
            m = E.evaluate_split(items(tier, "dev", thr), None)
            # fight: first thr with 0 dev false-alarm videos keeping most recall; aggression: F1
            sc = (f_beta(m, 0.5) - 0.02 * m["fa_videos"]) if tier == "fight" else f_beta(m, 1.0) - 0.002 * m["fa_videos"]
            if best is None or sc > best[0]:
                best = (sc, thr)
        thr = best[1]
        res[tier] = {"verifier_threshold": thr}
        for label, t in ((f"{tier}: model alone", 0.0), (f"{tier}: model + CLIP verifier (thr {thr}, fit on dev)", thr)):
            for sp in ("dev", "test"):
                m = summarise(items(tier, sp, t))
                res[tier][f"{label}|{sp}"] = m
                rows.append(dict(split=sp + ("(in-sample)" if sp == "dev" else ""), impl=label, **{k: m[k] for k in cols}))
    E.jdump(E.RESULTS / "violence_verifier.json", res)
    md = ["# Fight / aggression candidates + CLIP verifier (stage 2)", "", E.md_table(rows, ["split", "impl"] + cols), ""]
    for tier in res:
        for k, v in res[tier].items():
            if k.endswith("|test"):
                md.append(f"{k} 95% CI: " + json.dumps(v["ci95"]))
                md.append(f"{k} by source: " + "; ".join(f"{s}: pos {x['pos_hit']}/{x['pos']}, neg FA {x['neg_fa']}/{x['neg']}" for s, x in v["by_source"].items()))
    (E.RESULTS / "violence_verifier.md").write_text("\n".join(md))
    print("\n".join(md))
