"""Face-identity validation on LFW (identity-labelled, public) under CCTV-like degradation.

  python scripts/eval_face_identity.py pairs   [--n 1500]   # verification: standard LFW pairs, clean + degraded (face px 64/40/28)
  python scripts/eval_face_identity.py tracks               # 1:N identification: enrol 1 photo, 5-frame "tracks" of known/stranger identities
  python scripts/eval_face_identity.py report               # ROC/EER/TAR@FAR, aggregator comparison, calibration -> evals/results/face_identity.*
                                                            # and src/vitasense/detectors/face_calib.json
Raw features are cached in eval_data/lfw/cache/*.npz. Dev/test split is by identity (pairs: standard folds 0-4 dev / 5-9 test)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import face_eval_lib as L  # noqa: E402

CONDS = [0, 64, 40, 28]


def eng():
    from vitasense.detectors import faces as F
    return F.get_engine(None)


def run_pairs(n_degraded: int, n_total: int):
    e = eng()
    P = L.lfw_pairs()
    rng = np.random.default_rng(0)
    if n_total < len(P):                                                    # stratified over folds and same/different
        keep = []
        for f in range(10):
            for same in (1, 0):
                idx = [i for i, p in enumerate(P) if p[3] == f and p[2] == same]
                keep += rng.choice(idx, n_total // 20, replace=False).tolist()
        keep = sorted(keep)
    else:
        keep = list(range(len(P)))
    sub = set(rng.choice(keep, min(n_degraded, len(keep)), replace=False).tolist())   # degraded conditions on a random subset
    emb = {}                                                                # (path, cond) -> (emb, px) | None
    fw = {}

    def get(path, cond):
        k = (path, cond)
        if k in emb:
            return emb[k]
        img = cv2.imread(path)
        if cond == 0:
            r = L.embed_image(e, img)
            fw[path] = r[1] if r else 0
        else:
            if path not in fw:
                get(path, 0)
            im = L.degrade(img, fw[path], cond, seed=int(hashlib.md5(path.encode()).hexdigest()[:6], 16))
            r = L.embed_image(e, im)
            if r:
                r = (r[0], float(cond), r[2])
        emb[k] = r
        return r

    rows = []
    t0 = time.time()
    for n_done, i in enumerate(keep):
        a, b, same, fold = P[i]
        for c in CONDS:
            if c and i not in sub:
                continue
            ra, rb = get(a, c), get(b, c)
            cos = float(ra[0] @ rb[0]) if ra and rb else float("nan")
            px = min(ra[1], rb[1]) if ra and rb else 0.0
            rows.append((i, fold, same, c, cos, px))
        if n_done % 100 == 0:
            print(n_done, f"{time.time() - t0:.0f}s", flush=True)
    L.CACHE.mkdir(parents=True, exist_ok=True)
    np.save(L.CACHE / "pairs.npy", np.array(rows, float))


def run_tracks(n_probe: int = 5, max_ids: int = 360):
    e = eng()
    ids = L.lfw_identities(min_imgs=n_probe + 1)
    names = sorted(ids)
    rng = np.random.default_rng(1)
    names = [names[i] for i in rng.permutation(len(names))][:max_ids]
    fw = {}
    rows = []                 # (name, role, cond, frame_idx, emb..., px)
    out = {}
    t0 = time.time()
    for k, nm in enumerate(names):
        fs = ids[nm][:n_probe + 1]
        ent = {"gallery": None, "frames": {c: [] for c in CONDS[1:]}}
        # gallery photo: first image, clean
        r = L.embed_image(e, cv2.imread(fs[0]))
        ent["gallery"] = (r[0], r[1]) if r else None
        for p in fs[1:]:
            img = cv2.imread(p)
            r0 = L.embed_image(e, img)
            w = r0[1] if r0 else 0
            for c in CONDS[1:]:
                im = L.degrade(img, w, c, seed=int(hashlib.md5(p.encode()).hexdigest()[:6], 16))
                r = L.embed_image(e, im)
                ent["frames"][c].append((r[0], float(c)) if r else None)
        out[nm] = ent
        if k % 20 == 0:
            print(k, len(names), f"{time.time() - t0:.0f}s", flush=True)
    L.CACHE.mkdir(parents=True, exist_ok=True)
    import pickle
    pickle.dump(out, open(L.CACHE / "tracks.pkl", "wb"))


def agg(sims, how):
    s = np.sort(np.asarray(sims))[::-1]
    if how == "max":
        return float(s[0])
    if how == "top3":
        return float(s[:3].mean())
    if how == "median":
        return float(np.median(s))
    if how == "mean":
        return float(s.mean())
    raise KeyError(how)


def fit_logistic(X, y, iters=300):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=100.0, max_iter=iters).fit(X, y)
    return m.coef_[0].tolist(), float(m.intercept_[0])


def report():
    import pickle
    from sklearn.metrics import brier_score_loss
    res = {"engine": eng().name}
    # ---------- pairs ----------
    A = np.load(L.CACHE / "pairs.npy")
    pr = {}
    for c in CONDS:
        m = A[A[:, 3] == c]
        det = float(np.mean(~np.isnan(m[:, 4])))
        cos = np.nan_to_num(m[:, 4], nan=-1.0)            # undetected face = no match
        for part, sel in (("dev", m[:, 1] < 5), ("test", m[:, 1] >= 5), ("all", m[:, 1] >= 0)):
            if sel.sum() < 40:
                continue
            mm = L.metrics(cos[sel], m[sel, 2])
            mm["det_rate"] = float(np.mean(~np.isnan(m[sel, 4])))
            pr[f"c{c}_{part}"] = mm
    res["pairs"] = pr
    # operating threshold from DEV at FAR 1e-3 (clean), reported on TEST
    thr_by_cond = {}
    for c in CONDS:
        m = A[(A[:, 3] == c) & (A[:, 1] < 5)]
        cos = np.nan_to_num(m[:, 4], nan=-1.0)
        thr_by_cond[c] = L.metrics(cos, m[:, 2])
    # ---------- tracks ----------
    T = pickle.load(open(L.CACHE / "tracks.pkl", "rb"))
    names = sorted(T)
    half = len(names) // 2
    dev_n, test_n = names[:half], names[half:]
    tr = {}
    feats = {"dev": [], "test": []}          # (cond, how->score, is_known, px)
    for part, grp in (("dev", dev_n), ("test", test_n)):
        gal_names = [n for n in grp if T[n]["gallery"] is not None]
        G = np.stack([T[n]["gallery"][0] for n in gal_names])
        enrolled = set(gal_names[:len(gal_names) // 2])          # half the identities are enrolled, the other half strangers
        gi = [i for i, n in enumerate(gal_names) if n in enrolled]
        Gm = G[gi]
        for c in CONDS[1:]:
            for n in gal_names:
                fr = [f for f in T[n]["frames"][c] if f is not None]
                if len(fr) < 2:
                    continue
                sims = [float((Gm @ f[0]).max()) for f in fr]        # best cosine to ANY enrolled person per frame
                feats[part].append(dict(cond=c, known=int(n in enrolled), n=len(fr),
                                        **{h: agg(sims, h) for h in ("max", "top3", "median", "mean")}))
    res["tracks_n"] = {p: len(v) for p, v in feats.items()}
    for h in ("max", "top3", "median", "mean"):
        for c in CONDS[1:] + ["all"]:
            sel = [f for f in feats["test"] if c == "all" or f["cond"] == c]
            if len(sel) < 40:
                continue
            tr[f"{h}_c{c}"] = L.metrics([f[h] for f in sel], [f["known"] for f in sel])
    res["tracks"] = tr
    # ---------- calibration: P(known | track score, face px), fit on dev, scored on test ----------
    for h in ("top3",):
        # cosine only: a face-size term fitted on SIMULATED degradation came out with the wrong sign (blur narrows both
        # distributions), so face size is handled by the quality gate (min_face_px), not by the probability
        Xd = np.array([[f[h]] for f in feats["dev"]]); yd = np.array([f["known"] for f in feats["dev"]])
        Xt = np.array([[f[h]] for f in feats["test"]]); yt = np.array([f["known"] for f in feats["test"]])
        w, b = fit_logistic(Xd, yd)
        p = 1 / (1 + np.exp(-(Xt @ np.array(w) + b)))
        res["calibration"] = dict(agg=h, w_cos=w[0], w_logpx=0.0, b=b, test_brier=float(brier_score_loss(yt, p)),
                                  test_brier_raw_cos=float(brier_score_loss(yt, np.clip(Xt[:, 0], 0, 1))))
        # reliability of the calibrated probability on TEST
        bins = np.linspace(0, 1, 6)
        rel = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = (p >= lo) & (p < hi + (1e-9 if hi == 1 else 0))
            if s.sum():
                rel.append(dict(bin=[round(lo, 1), round(hi, 1)], n=int(s.sum()), mean_p=float(p[s].mean()), frac_known=float(yt[s].mean())))
        res["calibration"]["reliability_test"] = rel
        # operating points on DEV for the track statistic (per face px), reported on TEST
        ops = {}
        for c in CONDS[1:]:
            d = [f for f in feats["dev"] if f["cond"] == c]
            s = np.array([f[h] for f in d]); y = np.array([f["known"] for f in d])
            neg = np.sort(s[y == 0])
            thr = float(neg[int(0.99 * len(neg))]) if len(neg) else 0.35          # 1 % of strangers flagged known on dev
            te = [f for f in feats["test"] if f["cond"] == c]
            tk = np.array([f[h] >= thr for f in te]); ty = np.array([f["known"] for f in te])
            ops[str(c)] = dict(thr_dev_far1pct=thr, test_tar=float(tk[ty == 1].mean()), test_far=float(tk[ty == 0].mean()))
        res["operating_points"] = ops
    # ---------- realistic gallery sizes: threshold sweep on TEST identities, Monte-Carlo over which people are enrolled ----------
    rng = np.random.default_rng(3)
    sweep = {}
    gal_names = [n for n in test_n if T[n]["gallery"] is not None]
    for m in (3, 10, 40):
        for c in CONDS[1:]:
            acc = {}
            for _ in range(30):
                en = list(rng.choice(len(gal_names), m, replace=False))
                Gm = np.stack([T[gal_names[i]]["gallery"][0] for i in en])
                for i, n in enumerate(gal_names):
                    fr = [f for f in T[n]["frames"][c] if f is not None]
                    if len(fr) < 2:
                        continue
                    sims = [float((Gm @ f[0]).max()) for f in fr]
                    a3, mx = agg(sims, "top3"), max(sims)
                    for tm in (0.25, 0.30, 0.35, 0.40):
                        k = acc.setdefault(("known" if i in en else "str", "t_match", tm), []); k.append(a3 >= tm)
                    for tr_ in (0.10, 0.15, 0.20):
                        k = acc.setdefault(("known" if i in en else "str", "t_reject", tr_), []); k.append(mx < tr_)
            sweep[f"gallery{m}_px{c}"] = {f"{r}@{kind}{v}": round(float(np.mean(x)), 4) for (r, kind, v), x in acc.items()}
    res["sweep"] = sweep
    out = Path("evals/results"); out.mkdir(parents=True, exist_ok=True)
    (out / "face_identity.json").write_text(json.dumps(res, indent=1))
    c = res["calibration"]
    calib = {res["engine"]: dict(agg="top3", w_cos=c["w_cos"], w_logpx=0.0, b=c["b"], px_ref=64.0)}
    Path("src/vitasense/detectors/face_calib.json").write_text(json.dumps(calib, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["pairs", "tracks", "report"])
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--total", type=int, default=1200)
    a = ap.parse_args()
    {"pairs": lambda: run_pairs(a.n, a.total), "tracks": run_tracks, "report": report}[a.part]()
