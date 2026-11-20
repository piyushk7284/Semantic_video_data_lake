"""Report half of scripts/eval_flags.py (offline on the cached observations; the optional verifier stage embeds a few evidence
crops with the lake's CLIP model). Event-level temporal IoU >= 0.3; params fitted on DEV only, reported on TEST.
Every table separates exact/real-footage sets from coarse/derived-label sets."""
from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eval_flags as E  # noqa: E402
from vitasense.evals import metrics as M  # noqa: E402
from vitasense.scenarios import candidates as C, flags as F, observations as O, rules_site as RS  # noqa: E402

MIN_POS, MIN_NEG, MIN_RECALL = 5, 8, 0.5


def pos_set(sc, r):
    v = r["video"]
    if sc == "weapon":
        return "real_cctv_demo" if v.startswith("demo_sources") else "derived_shooting"
    if sc == "burglary_intrusion":
        return "night_demo" if ("night_intrusion" in v or v.startswith("demo_")) else "derived_ucf"
    return sc


def neg_set(r):
    return "demo_nonweapon" if "nonweapon_" in r["video"] else ("normal_sample" if r["video"].startswith(("eval_data", "demo_dataset")) or True else "")


def gather(sc):
    """-> list of dict(rec, obs, win, pset) for positives of `sc` + all negatives (scenario negs + normal sample) with cached obs."""
    recs = [r for r in E.load(sc) if r["negative"] or sc == "weapon" and (r["video"].startswith("demo_") or E.key(r) in E.capped("weapon"))
            or sc != "weapon" and (r["video"].startswith("demo_") or sc in ("loitering_dwell", "abandoned_object") or E.key(r) in E.capped(sc))]
    recs += E.normal_sample()
    seen, out = set(), []
    for r in recs:
        k = E.key(r)
        if k in seen:
            continue
        seen.add(k)
        f = E.CACHE / f"{k}.pkl.gz"
        if not f.exists():
            continue
        obs = O.load_obs(f, str(E.vpath(r)))
        if obs is None:
            continue
        win = obs.extras.get("window") or (0, r.get("duration") or 0)
        gts = [] if r["negative"] else [(max(i["start"], win[0]), min(i["end"], win[1])) for i in r["intervals"] if min(i["end"], win[1]) > max(i["start"], win[0])]
        out.append(dict(rec=r, obs=obs, win=win, gts=gts, neg=r["negative"] or not gts, split=r["split"], k=k,
                        pset=pos_set(sc, r) if not (r["negative"] or not gts) else neg_set(r)))
    return out


def run_variant(items, fn):
    """fn(obs) -> [Candidate]; cached per item key. Returns {k: [cand]}."""
    out = {}
    for it in items:
        try:
            out[it["k"]] = fn(it["obs"])
        except Exception as e:     # one odd video must not kill the report
            print("rule error", it["rec"]["video"], e, file=sys.stderr)
            out[it["k"]] = []
    return out


def score_of(c, vscores):
    return vscores.get(id(c), c.score) if vscores is not None else c.score


def metrics(items, cands, split, pset=None, thr=None, vscores=None, tiers=None):
    """Event-level P/R/F1 (IoU>=0.3) + video-level hit (any overlap) + FA videos + FA/h on negatives of `split`."""
    its = [it for it in items if it["split"] == split]
    pos = [it for it in its if not it["neg"] and (pset in (None, "all") or it["pset"] == pset)]
    neg = [it for it in its if it["neg"]]

    def preds(it):
        cs = cands[it["k"]]
        if tiers:
            cs = [c for c in cs if c.meta.get("tier") in tiers]
        if thr is not None:
            cs = [c for c in cs if score_of(c, vscores) >= thr]
        return [(c.start_ts, c.end_ts) for c in cs]

    pairs = [(preds(it), it["gts"]) for it in pos] + [(preds(it), []) for it in neg]
    prf = M.event_prf(pairs)
    vid_hit = sum(1 for it in pos if any(M.overlap_frac(p, g) > 0 or M.overlap_frac(g, p) > 0 for p in preds(it) for g in it["gts"]))
    fa_vids = sum(1 for it in neg if preds(it))
    neg_h = sum((it["win"][1] - it["win"][0]) for it in neg) / 3600.0
    return dict(n_pos=len(pos), n_neg=len(neg), **prf, video_hit_recall=(vid_hit / len(pos)) if pos else None, fa_videos=fa_vids,
                fa_per_hour=(sum(len(preds(it)) for it in neg) / neg_h) if neg_h else None)


def verifier_scores(items, cands, sid, tag):
    """CLIP verifier score per candidate (mandatory light verifier). Cached embeddings; flag candidates use the flag path."""
    from vitasense.scenarios import verifier as V
    cache = V.EmbCache(str(E.CACHE.parent / f"flags_emb_{tag}"))
    ev = str(E.CACHE.parent / f"flags_evidence_{tag}")
    sc = {}
    for it in items:
        for c in cands[it["k"]]:
            try:
                v = V.verify_candidate(c, ev, cache)
                sc[id(c)] = v.confidence if v.method not in ("persistence", "specialist", "gate") else 0.0
            except Exception as e:
                print("verify error", e, file=sys.stderr)
                sc[id(c)] = 0.0
    cache.flush()
    V.unload()
    return sc


def fit_thr(items, cands, vscores, tiers=None):
    """Lowest score threshold with 0 false-alarm negative videos on DEV (None if there is nothing to threshold)."""
    dev_neg = [it for it in items if it["split"] == "dev" and it["neg"]]
    mx = max((score_of(c, vscores) for it in dev_neg for c in cands[it["k"]] if not tiers or c.meta.get("tier") in tiers), default=None)
    return None if mx is None else round(mx + 1e-3, 4)


def top4(cands):
    """Pipeline parity: run_for_video verifies at most TOP_K_CANDIDATES (4) per scenario per video, best rule score first."""
    return {k: sorted(v, key=lambda c: -c.score)[:4] for k, v in cands.items()}


def verifier_rows(name, items, cands, sid, tag, psets):
    """Rows for the mandatory CLIP verifier: (a) the pipeline's CURRENT calibrated threshold, (b) threshold fit on DEV (0 FA videos)."""
    from vitasense.scenarios import verifier as V
    cands = top4(cands)
    vs = verifier_scores(items, cands, sid, tag)
    cur = float(V.load_cal().get(sid, {}).get("threshold", V.DEFAULT_THRESHOLD))
    fit = fit_thr(items, cands, vs)
    rows = []
    for sp in ("dev", "test"):
        for ps in psets:
            rows.append(dict(variant=f"{name} + CLIP verifier @cal thr {cur:.2f}", split=sp, pos_set=ps, **metrics(items, cands, sp, ps, thr=cur, vscores=vs)))
            if fit is not None:
                rows.append(dict(variant=f"{name} + CLIP verifier @dev-fit thr {fit:.3f}", split=sp, pos_set=ps, **metrics(items, cands, sp, ps, thr=fit, vscores=vs)))
    return rows


def table(rows, cols):
    f = lambda x: "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(f(r.get(c)) for c in cols) + " |" for r in rows])


COLS = ["variant", "split", "pos_set", "n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "video_hit_recall", "fa_videos", "fa_per_hour"]


def verdict(m):
    why = []
    if m["n_pos"] < MIN_POS: why.append(f"n_pos {m['n_pos']} < {MIN_POS}")
    if m["n_neg"] < MIN_NEG: why.append(f"n_neg {m['n_neg']} < {MIN_NEG}")
    if m["fa_videos"] > 0: why.append(f"{m['fa_videos']} false-alarm video(s)")
    if (m["recall"] or 0) < MIN_RECALL: why.append(f"recall {m['recall']:.2f} < {MIN_RECALL}")
    return why or ["bar met"]


def sweep_rows(name, items, cands, psets, **kw):
    rows = []
    for sp in ("dev", "test"):
        for ps in psets:
            m = metrics(items, cands, sp, ps, **kw)
            rows.append(dict(variant=name, split=sp, pos_set=ps, **m))
    return rows


# ------------------------------------------------------------------ scenarios
def weapon(a):
    items = gather("weapon")
    P = ["all", "real_cctv_demo", "derived_shooting"]
    base = lambda o, cfg: C.rule_weapon(o, cfg, 27)
    vars_ = {
        "BEFORE strict (>=3 hits conf>=.5 >=1s)": lambda o: base(o, {"weapon_mode": "strict"}),
        "BEFORE flag_any (single hit conf>=.6)": lambda o: base(o, {"weapon_mode": "flag_any"}),
        "AFTER tiered default (possible+probable)": lambda o: base(o, {}),
    }
    rows, cands_by = [], {}
    for n, fn in vars_.items():
        cands_by[n] = run_variant(items, fn)
        rows += sweep_rows(n, items, cands_by[n], P)
    n = "AFTER tiered default"
    cd = cands_by["AFTER tiered default (possible+probable)"]
    rows += sweep_rows("AFTER probable tier only", items, cd, P, tiers={"probable"})
    # dev-fit grid over (vote_conf, single_conf, min_possible_votes): fewest dev FA videos, then most dev video hits, then simplest
    grid = []
    for vc, sc_, mv in itertools.product((0.35, 0.40, 0.50), (0.65, 0.75, 0.85, 1.01), (2, 3)):
        cfg = dict(vote_conf=vc, single_conf=sc_, min_possible_votes=mv)
        cd_ = run_variant(items, lambda o, cfg=cfg: base(o, cfg))
        d = metrics(items, cd_, "dev", "all")
        grid.append((d["fa_videos"], -(d["video_hit_recall"] or 0), -vc, cfg, cd_, d))
    grid.sort(key=lambda g: g[:3])
    best = grid[0]
    rows += sweep_rows(f"AFTER dev-fit {best[3]}", items, best[4], P)
    grid_tab = [dict(cfg=json.dumps(g[3]), dev_fa_videos=g[5]["fa_videos"], dev_video_hit=g[5]["video_hit_recall"], dev_recall=g[5]["recall"], dev_precision=g[5]["precision"]) for g in grid]
    out = dict(scenario="weapon", note="flag tier; positives: real_cctv_demo (3 clips, coarse windows) vs derived_shooting (UCF/XD event labels, movies, weapon not always visible)", rows=rows, grid=grid_tab, dev_fit_cfg=best[3])
    if not a.no_verifier:
        # the CLIP verifier is the mandatory discriminator: score every candidate of the LOOSE tier config, threshold fit on dev
        loose = dict(vote_conf=0.35, single_conf=0.65, min_possible_votes=2)
        cl = run_variant(items, lambda o: base(o, loose))
        vs = verifier_scores(items, cl, 27, "weapon")
        thr = fit_thr(items, cl, vs)
        out["verifier_loose_cfg"] = loose
        out["verifier_flag_thr_fit_on_dev"] = thr
        for sp in ("dev", "test"):
            for ps in P:
                rows.append(dict(variant="loose tiers, no verifier", split=sp, pos_set=ps, **metrics(items, cl, sp, ps)))
                rows.append(dict(variant="loose tiers + CLIP verifier (thr fit on dev, 0 FA videos)", split=sp, pos_set=ps, **metrics(items, cl, sp, ps, thr=thr, vscores=vs)))
        def best_per_video(split, neg):
            return sorted(round(max([vs[id(c)] for c in cl[it["k"]]] or [0.0]), 3) for it in items if it["split"] == split and it["neg"] == neg)
        out["clip_best_score_per_video"] = {f"{sp}_{'neg' if ng else 'pos'}": best_per_video(sp, ng) for sp in ("dev", "test") for ng in (True, False)}
        out["clip_demo_clips"] = {it["rec"]["video"]: [dict(t=[c.start_ts, c.end_ts], tier=c.meta.get("tier"), clip=round(vs[id(c)], 3)) for c in cl[it["k"]]] for it in items if it["rec"]["video"].startswith("demo_sources")}
        # demo clips (the live demo): what is flagged per clip
    out["demo_clips"] = {it["rec"]["video"]: [dict(t=[c.start_ts, c.end_ts], tier=c.meta.get("tier")) for c in cd[it["k"]]] for it in items if it["rec"]["video"].startswith("demo_sources")}
    out["verdict_test_all_default"] = verdict(metrics(items, cd, "test", "all"))
    return out


def loiter(a):
    items = gather("loitering_dwell")
    P = ["all"]
    rows, out = [], dict(scenario="loitering_dwell", note="positives are MOT15/17 dwell intervals DERIVED by heuristic from gt (pedestrian within one body height >=10 s); negatives are the normal sample (not people-free: many contain people who pass)")
    V = {
        "BEFORE rule_loiter (30 s, extent .25 frame)": lambda o: RS.rule_loiter(o, {}, 28),
        "AFTER rule_dwell (30 s, 2.5 body heights)": lambda o: F.rule_dwell(o, {}, 28),
        "BEFORE rule_loiter label-matched (10 s)": lambda o: RS.rule_loiter(o, {"loiter_sec": 10.0}, 28),
        "AFTER rule_dwell label-matched (10 s)": lambda o: F.rule_dwell(o, {"dwell_sec": 10.0}, 28),
    }
    V_BEFORE30, V_AFTER30 = V["BEFORE rule_loiter (30 s, extent .25 frame)"], V["AFTER rule_dwell (30 s, 2.5 body heights)"]
    for n, fn in V.items():
        c = run_variant(items, fn)
        rows += sweep_rows(n, items, c, P)
    grid = []
    for ext, sec in itertools.product((0.75, 1.0, 1.5, 2.5), (10.0, 20.0, 30.0)):
        c = run_variant(items, lambda o, ext=ext, sec=sec: F.rule_dwell(o, {"max_extent_bh": ext, "dwell_sec": sec}, 28))
        d = metrics(items, c, "dev", "all")
        grid.append((d["fa_videos"], -(d["video_hit_recall"] or 0), sec, dict(max_extent_bh=ext, dwell_sec=sec), c, d))
    grid.sort(key=lambda g: g[:3])
    for g in grid[:3]:
        rows += sweep_rows(f"AFTER dev-fit grid {g[3]}", items, g[4], P)
    out["grid"] = [dict(cfg=json.dumps(g[3]), dev_fa_videos=g[5]["fa_videos"], dev_video_hit=g[5]["video_hit_recall"], dev_recall=g[5]["recall"], dev_precision=g[5]["precision"]) for g in grid]
    out["dev_fit_cfg"] = grid[0][3]
    if not a.no_verifier:
        rows += verifier_rows("AFTER rule_dwell 30 s", items, run_variant(items, V_AFTER30), 28, "dwell", P)
        rows += verifier_rows("BEFORE rule_loiter 30 s", items, run_variant(items, V_BEFORE30), 28, "loiter", P)
    out["rows"] = rows
    return out


def abandoned(a):
    items = gather("abandoned_object")
    P = ["all"]
    rows, out = [], dict(scenario="abandoned_object", note="positives: UniDataPro (CC BY-NC-ND, eval only) + one MEVA clip; labels are whole-clip (drop time not labelled): coarse")
    V = {
        "BEFORE rule_abandoned (20 s, any person within .12-.3 frame)": lambda o: RS.rule_abandoned(o, {}, 29),
        "AFTER rule_abandoned_owner (30 s, owner >3 body heights)": lambda o: F.rule_abandoned_owner(o, {}, 29),
        "AFTER rule_abandoned_owner (20 s)": lambda o: F.rule_abandoned_owner(o, {"abandon_sec": 20.0}, 29),
        "AFTER rule_abandoned_static (class-agnostic, 30 s)": lambda o: F.rule_abandoned_static(o, {}, 29),
        "AFTER rule_abandoned_static (class-agnostic, 20 s)": lambda o: F.rule_abandoned_static(o, {"abandon_sec": 20.0}, 29),
        "AFTER rule_abandoned_static (class-agnostic, 15 s)": lambda o: F.rule_abandoned_static(o, {"abandon_sec": 15.0}, 29),
    }
    cs = {}
    for n, fn in V.items():
        cs[n] = run_variant(items, fn)
        rows += sweep_rows(n, items, cs[n], P)
    grid = []
    for sec, far in itertools.product((6.0, 8.0, 10.0, 15.0, 20.0), (3.0, 5.0)):
        cfg = dict(abandon_sec=sec, owner_far=far)
        c = run_variant(items, lambda o, cfg=cfg: F.rule_abandoned_static(o, cfg, 29))
        d = metrics(items, c, "dev", "all")
        grid.append((d["fa_videos"], -(d["video_hit_recall"] or 0), -sec, cfg, c, d))
    grid.sort(key=lambda g: g[:3])
    for g in grid[:2]:
        rows += sweep_rows(f"AFTER static dev-fit grid {g[3]}", items, g[4], P)
    out["grid"] = [dict(cfg=json.dumps(g[3]), dev_fa_videos=g[5]["fa_videos"], dev_video_hit=g[5]["video_hit_recall"], dev_recall=g[5]["recall"], dev_precision=g[5]["precision"]) for g in grid]
    out["dev_fit_cfg"] = grid[0][3]
    if not a.no_verifier:
        rows += verifier_rows(f"AFTER static dev-fit {grid[0][3]}", items, grid[0][4], 29, "abandoned_fit", P)
    out["rows"] = rows
    return out


def intrusion(a):
    items = gather("burglary_intrusion")
    P = ["all", "night_demo", "derived_ucf"]
    rows, out = [], dict(scenario="burglary_intrusion", note="no zone annotations exist: 26 needs a configured zone so cannot be evaluated here (rule returns nothing without one); 19 evaluated zone-free. Labels coarse (whole-clip night clips; UCF burglary windows are derived).")
    V = {
        "BEFORE 19 rule_perimeter (any low-light person)": lambda o: C.rule_perimeter(o, {}, 19),
        "AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night)": lambda o: F.rule_intrusion(o, {}, 19),
        "BEFORE 26 rule_perimeter (no zone: any person)": lambda o: C.rule_perimeter(o, {}, 26),
        "AFTER 26 rule_intrusion (no zone: nothing)": lambda o: F.rule_intrusion(o, {}, 26),
    }
    cs = {}
    for n, fn in V.items():
        cs[n] = run_variant(items, fn)
        rows += sweep_rows(n, items, cs[n], P)
    if not a.no_verifier:
        for n in list(V)[:2]:
            rows += verifier_rows(n, items, cs[n], 19, "intr19", P)
    out["rows"] = rows
    return out


def report(a):
    only = set(a.only.split(",")) if a.only else {"weapon", "loiter", "abandoned", "intrusion"}
    for n, fn in (("weapon", weapon), ("loiter", loiter), ("abandoned", abandoned), ("intrusion", intrusion)):
        if n not in only:
            continue
        res = fn(a)
        name = {"weapon": "weapon", "loiter": "loitering_dwell", "abandoned": "abandoned_object", "intrusion": "burglary_intrusion"}[n]
        (E.RESULTS / f"flags_{name}.json").write_text(json.dumps(res, indent=1, default=float))
        md = [f"# Flags eval: {name}", "", res["note"], "", "Event-level temporal IoU >= 0.3 on windowed observations (see scripts/eval_flags.py); dev-fit / test-report.", "",
              table(res["rows"], COLS), ""]
        if res.get("grid"):
            md += ["## Dev-fit grid (weapon tier parameters)", "", table(res["grid"], ["cfg", "dev_fa_videos", "dev_video_hit", "dev_recall", "dev_precision"]), ""]
        for k in ("dev_fit_cfg", "verifier_loose_cfg", "verifier_flag_thr_fit_on_dev", "verdict_test_all_default", "demo_clips", "clip_demo_clips", "clip_best_score_per_video"):
            if k in res:
                md += [f"**{k}**: `{json.dumps(res[k], default=float)}`", ""]
        (E.RESULTS / f"flags_{name}.md").write_text("\n".join(md))
        print("wrote", name)
    return 0
