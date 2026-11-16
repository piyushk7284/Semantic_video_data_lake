#!/usr/bin/env python
"""Evaluate the known-person / stranger resolver on our own footage (local only; biometric clips never leave the machine).

Protocol (labels: evals/stranger_labels.json, identities assigned manually):
  1. Per labelled person track segment: gather per-frame face evidence (largest-box frames, full-res head crops,
     YuNet + SFace) WITHOUT a gallery; keep embeddings, quality values, person crops, body descriptors.
  2. FACE-LEVEL ROC over quality-gated faces: genuine = same person, frames >=1 s apart; impostor = different persons
     (incl. across clips). Reports AUC, EER and TAR at FAR 1% / 0.1%.
  3. TRACK-LEVEL decisions with the real `decide()` and an enrolment built from DIFFERENT frames than the tested ones:
       known test      enrol person p from frames NOT in the tested segment (cross-segment) or from the first half of the
                       segment, test on the >=1 s separated second half (temporal split)  -> expected `known`
       stranger test   gallery = one other person; test any segment of a different person -> expected `stranger`
     Outcome tables per threshold set, incl. the unresolved rate. Also a threshold sweep to pick (t_match, t_reject).
Usage: python scripts/eval_stranger.py [--labels evals/stranger_labels.json] [--out evals/stranger_eval.json]
Memory: one video at a time, ~600 MB peak (YuNet+SFace ~40 MB + full-res frame chunks).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blue_lakehouse.detectors import faces as F          # noqa: E402
from blue_lakehouse.scenarios import observations as O   # noqa: E402
from blue_lakehouse.scenarios import rules_stranger as R  # noqa: E402


def load_obs(video: Path, cache_dir: Path):
    cp = O.obs_cache_path(cache_dir, str(video), 2.0)
    obs = O.load_obs(cp, str(video)) if cp.exists() else None
    if obs is None:                                      # cheap path: COCO tracker pass only
        from blue_lakehouse.scenarios import get_observations
        obs = get_observations(str(video), ["coco"], {"sample_fps": 2.0})
    return obs


def collect(labels: dict, src: Path, cache_dir: Path, P: dict):
    """-> units: list of dict(video, track, person, recs)."""
    units = []
    for vid, spec in labels["videos"].items():
        obs = load_obs(src / vid, cache_dir)
        PP = {**P, "max_frames": 20, "spacing": 0.5}
        want = {s["track"] for s in spec["segments"]}
        tracks = {t: v for t, v in obs.tracks("coco", {"person"}).items() if t in want}

        class _Obs:                                       # restrict gather() to labelled tracks
            video_path = obs.video_path
            def tracks(self, *a, **k): return tracks
        res = R.gather(_Obs(), None, PP)
        for s in spec["segments"]:
            recs = [r for r in res.get(s["track"], []) if s["t0"] <= r.t < s["t1"]]
            for r in recs:
                r.bd = F.body_descriptor(r.person_crop) if r.person_crop is not None else None
            units.append(dict(video=vid, track=s["track"], person=s["person"], t0=s["t0"], recs=recs))
        F.free()
    return units


def roc(units, P):
    good = [(u["person"], u["video"], u["track"], r) for u in units for r in u["recs"] if r.good and r.emb is not None]
    gen, imp = [], []
    for (p1, v1, t1, a), (p2, v2, t2, b) in itertools.combinations(good, 2):
        s = float(a.emb @ b.emb)
        if p1 == p2:
            if abs(a.t - b.t) >= 1.0 or t1 != t2:
                gen.append(s)
        else:
            imp.append(s)
    gen, imp = np.array(gen), np.array(imp)
    out = {"n_good_faces": len(good), "n_genuine_pairs": len(gen), "n_impostor_pairs": len(imp)}
    if len(gen) and len(imp):
        th = np.linspace(-0.2, 0.9, 221)
        tar = np.array([(gen >= t).mean() for t in th])
        far = np.array([(imp >= t).mean() for t in th])
        out["auc"] = float((gen[:, None] > imp[None, :]).mean() + 0.5 * (gen[:, None] == imp[None, :]).mean())
        i = int(np.argmin(np.abs((1 - tar) - far)))
        out["eer"], out["eer_threshold"] = float((far[i] + 1 - tar[i]) / 2), float(th[i])
        for f in (0.01, 0.001):
            j = np.where(far <= f)[0]
            k = int(j[0]) if len(j) else len(th) - 1
            out[f"threshold_at_far_{f}"], out[f"tar_at_far_{f}"] = float(th[k]), float(tar[k])
        out["genuine_percentiles"] = {q: float(np.percentile(gen, q)) for q in (5, 25, 50, 75)}
        out["impostor_percentiles"] = {q: float(np.percentile(imp, q)) for q in (50, 95, 99, 99.9)}
    return out


def enrol(recs, k=3):
    """Offline mirror of Gallery: top-k face-quality frames -> embeddings; person crops -> body descriptors."""
    good = sorted([r for r in recs if r.good and r.emb is not None], key=lambda r: -r.face_px)[:k]
    embs = [r.emb for r in good]
    body = [r.bd for r in sorted(recs, key=lambda r: -(r.box[2] - r.box[0]) * (r.box[3] - r.box[1]))[:k] if getattr(r, "bd", None) is not None]
    return embs, body


def score_unit(recs, gal: dict, P):
    """Fill r.sims/r.body_sims against `gal` = {person: (embs, bodies)} and decide."""
    import copy
    rs = []
    for r in recs:
        r = copy.copy(r)
        r.good = R.is_good(r, {**R.DEFAULTS, **P})
        r.sims = {p: max(float(e @ r.emb) for e in v[0]) for p, v in gal.items() if v[0]} if r.emb is not None else {}
        bd = getattr(r, "bd", None)
        r.body_sims = {p: max(float(b @ bd) for b in v[1]) for p, v in gal.items() if v[1]} if bd is not None else {}
        rs.append(r)
    has_body = any(v[1] for v in gal.values())
    return R.decide(rs, P, has_body, n_obs=len(rs))


def build_tests(units):
    """-> list of (kind, expected, test_recs, gallery{person:(embs,bodies)}, meta)."""
    tests = []
    persons = sorted({u["person"] for u in units})
    by_p = defaultdict(list)
    for u in units:
        by_p[u["person"]].append(u)
    for u in units:
        recs = u["recs"]
        if not recs:
            continue
        # strangers: any other single enrolled person
        for p in persons:
            if p == u["person"]:
                continue
            allrecs = [r for x in by_p[p] for r in x["recs"]]
            g = enrol(allrecs)
            if g[0] or g[1]:
                tests.append(("stranger", "stranger", recs, {p: g}, f"{u['video'][:12]}#{u['track']} {u['person']} vs gal[{p}]"))
        # known, cross-segment
        # enrolment frames must be >=2 s away from every tested frame of the same clip (the same person can be tracked twice
        # at the same instant: such frames are near-duplicates and would leak)
        others = [r for x in by_p[u["person"]] if x is not u for r in x["recs"]
                  if x["video"] != u["video"] or all(abs(r.t - q.t) >= 2.0 for q in recs)]
        g = enrol(others)
        if g[0] or g[1]:
            tests.append(("known", "known", recs, {u["person"]: g}, f"{u['video'][:12]}#{u['track']} {u['person']} cross-segment"))
        # known, temporal split inside the segment
        rs = sorted(recs, key=lambda r: r.t)
        mid = len(rs) // 2
        a = rs[:mid]
        b = [r for r in rs[mid:] if not a or r.t - a[-1].t >= 1.0]
        ga = enrol(a)
        if ga[0] and b:
            tests.append(("known", "known", b, {u["person"]: ga}, f"{u['video'][:12]}#{u['track']} {u['person']} temporal-split"))
    return tests


def run_tests(tests, P):
    c = {"known": Counter(), "stranger": Counter()}
    rows = []
    for kind, exp, recs, gal, meta in tests:
        d = score_unit(recs, gal, P)
        c[kind][d.label] += 1
        rows.append(dict(test=meta, kind=kind, label=d.label, best_face=d.best_face, n_good=d.n_good, why=d.why))
    return c, rows


def table(c):
    k, s = c["known"], c["stranger"]
    nk, ns = sum(k.values()), sum(s.values())
    return {
        "known_tests": nk, "known_ok(known/known_body)": k["known"] + k["known_body"],
        "false_stranger": k["stranger"], "false_stranger_unverified": k["stranger_unverified"], "known_unresolved": k["unresolved"],
        "stranger_tests": ns, "stranger_ok(face)": s["stranger"], "stranger_ok(unverified)": s["stranger_unverified"],
        "missed_as_known(false match)": s["known"] + s["known_body"], "stranger_unresolved": s["unresolved"],
        "false_stranger_rate": round(k["stranger"] / nk, 3) if nk else None,
        "stranger_recall_face": round(s["stranger"] / ns, 3) if ns else None,
        "false_match_rate": round((s["known"] + s["known_body"]) / ns, 3) if ns else None,
        "unresolved_rate": round((k["unresolved"] + s["unresolved"]) / max(1, nk + ns), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(ROOT / "evals/stranger_labels.json"))
    ap.add_argument("--src", default=str(ROOT / "demo_sources"))
    ap.add_argument("--cache", default=str(ROOT / "demo_lancedb/obs_cache"))
    ap.add_argument("--out", default=str(ROOT / "evals/stranger_eval.json"))
    ap.add_argument("--t-match", type=float, default=None)
    ap.add_argument("--t-reject", type=float, default=None)
    a = ap.parse_args()
    labels = json.loads(Path(a.labels).read_text())
    P = dict(R.DEFAULTS)
    units = collect(labels, Path(a.src), Path(a.cache), P)
    out = {"units": [{"video": u["video"], "track": u["track"], "person": u["person"], "n_frames": len(u["recs"]),
                      "n_faces": sum(r.face for r in u["recs"]), "n_good": sum(r.good for r in u["recs"]),
                      "max_face_px": max([r.face_px for r in u["recs"]], default=0)} for u in units]}
    out["face_roc"] = roc(units, P)
    tests = build_tests(units)
    out["n_tests"] = Counter(t[0] for t in tests)
    sweep = []
    for tm, tr in itertools.product([0.2, 0.25, 0.3, 0.363, 0.4, 0.45, 0.5], [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]):
        if tr > tm:
            continue
        c, _ = run_tests(tests, {**P, "t_match": tm, "t_reject": tr})
        out_t = table(c)
        sweep.append({"t_match": tm, "t_reject": tr, **out_t})
    out["sweep"] = sweep
    P2 = {**P, **{k: v for k, v in (("t_match", a.t_match), ("t_reject", a.t_reject)) if v is not None}}
    c, rows = run_tests(tests, P2)
    out["chosen"] = {"t_match": P2["t_match"], "t_reject": P2["t_reject"], **table(c)}
    out["per_test"] = rows
    # body-only view (faces ignored): shows how weak the appearance tier is
    Pb = {**P2, "min_face_px": 10 ** 6}
    cb, rb = run_tests(tests, Pb)
    out["body_only"] = table(cb)
    out["body_only_unverified_alert"] = Counter(r["label"] for r in rb if r["kind"] == "stranger")
    Path(a.out).write_text(json.dumps(out, indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else str(o)))
    print(json.dumps({k: out[k] for k in ("face_roc", "n_tests", "chosen", "body_only")}, indent=1, default=str))
    print("units:", len(units))


if __name__ == "__main__":
    main()
