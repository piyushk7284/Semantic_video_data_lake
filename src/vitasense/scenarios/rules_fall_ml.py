"""Fall (6) v3: learned pose-sequence fall classifier (windowed skeleton/box features -> small gradient-boosted trees).

State of the art for lightweight fall detection is pose-based sequence classification (keypoint sequences into a temporal model:
ST-GCN / LSTM / 1D-CNN / boosted trees on engineered skeleton dynamics; e.g. Yhdego et al. 2019, Chen et al. 2020, Noor et al.
2022, YOLO-pose + temporal classifiers; the OmniFall / UR Fall / CAUCAFall benchmarks). The hand-set thresholds of `rules_fall.py`
(v2) are replaced by a model that is FIT on the dev split of our own held-out benchmark and decoded into events with hysteresis.
Everything runs on the cached yolov8n-pose + COCO person tracks at 6 fps (no extra model, no GPU, ~ms per video); the model is a
~60 KB JSON of boosted trees (`fall_model.json`, numpy inference, no sklearn at runtime).

Per person track (pose persons + COCO persons the pose model missed, re-linked across detection gaps), every 0.5 s a window
[t-1.0 s, t+2.0 s] is summarised by 48 scale-free features (43 after dropping the clip-position ones; 8 are keypoint geometry, see FEATURES): body-height-normalised box height / aspect / head-to-hip height /
torso angle at the start vs end of the window, downward speed and acceleration of the box top and centre, post-impact stillness,
lying-posture fraction, bed/sofa overlap, scene-cut flag, clipped-box fraction, upright history. `fit_model` (scripts/eval_fall_ml.py)
trains on dev windows only; `decode_events` turns the per-window probabilities into events (open at `hi`, extend while >= `lo`).
The CLIP verifier stays the second stage (verifier_cal.json), exactly as for every other scenario.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import candidates as C
from .observations import Det
from .rules_person import _fused_persons, _stamp, _step, posture

MODEL_PATH = Path(__file__).with_name("fall_model.json")
FURNITURE = {"bed", "couch", "sofa"}
WIN_PRE, WIN_POST, STRIDE = 1.0, 2.0, 0.5
# features that describe WHERE the window sits in the clip/track (not the motion): they let a model memorise dataset cutting
# conventions (clips trimmed right around a fall), so the shipped model is trained without them (see docs/EVALS.md)
CLIP_POSITION_FEATURES = {"pre_len", "post_len", "trunc", "end_gap", "n_win"}
NAN_FILL = -9.0

FEATURES = [
    "hn_pre", "hn_end", "d_hn", "hn_min", "r_pre", "r_end", "d_r", "ang_pre", "ang_end", "d_ang", "ang_max",
    "hh_pre", "hh_end", "d_hh", "v_top", "v_cy", "v_top_1s", "acc", "still_travel", "still_hn_std", "lie_frac_end",
    "up_frac_pre", "furn", "cut", "clip_frac", "pose_frac", "n_win", "up_hist", "h_ref", "cy_end", "bot_end", "top_drop",
    "w_end", "trunc", "kp_conf", "end_gap", "pre_len", "post_len", "stay_lie", "stay_hn",
    # keypoint geometry (2026-11-18): hips vs ankles tell "on the floor" (hips at ankle level) from "bent over" (hips well above)
    "hip_rel_end", "hip_drop", "sh_hip_dy_end", "ang_rate", "desc_time", "nose_drop", "hip_rel_pre", "ankle_conf",
]


def _pix_aspect(obs) -> float:
    W, H = obs.size if obs.size and obs.size[0] and obs.size[1] else (16, 9)
    return W / H


def _torso(d: Det, asp: float):
    """(torso angle from vertical in degrees [0 vertical .. 90 horizontal], head-above-hip height in box-height units) or NaNs."""
    k = d.kpts
    if not k or len(k) < 13:
        return math.nan, math.nan, 0.0
    ok = lambda i: k[i][2] >= 0.3
    conf = float(np.mean([k[i][2] for i in (0, 5, 6, 11, 12)]))
    ang = hh = math.nan
    if all(ok(i) for i in (5, 6, 11, 12)):
        sx, sy = (k[5][0] + k[6][0]) / 2, (k[5][1] + k[6][1]) / 2
        hx, hy = (k[11][0] + k[12][0]) / 2, (k[11][1] + k[12][1]) / 2
        ang = math.degrees(math.atan2(abs(hx - sx) * asp, abs(hy - sy) + 1e-6))
        head = [k[i][1] for i in (0, 1, 2, 3, 4) if ok(i)]
        if head:
            hh = (hy - float(np.mean(head))) / max(d.h, 1e-3)
    return ang, hh, conf


def _clipped(d: Det) -> bool:
    return d.box[0] <= 0.01 or d.box[2] >= 0.99 or d.box[1] <= 0.01


def _ref_heights(tr: list[Det]) -> np.ndarray:
    """Per-sample upright reference height: max box height over the previous 6 s among non-clipped, non-horizontal samples
    (fallback: the track's 80th percentile height)."""
    hs = np.array([d.h for d in tr])
    fb = float(np.percentile(hs, 80))
    out = np.empty(len(tr))
    for i, d in enumerate(tr):
        c = [x.h for x in tr[: i + 1] if d.t - x.t <= 6.0 and not _clipped(x) and x.w / max(x.h, 1e-6) < 0.8]
        out[i] = max(c) if c else fb
    return np.maximum(out, 0.05)


def _furniture_overlap(obs, d: Det) -> float:
    best = 0.0
    for f in obs.dets.get("coco", []):
        if f.cls not in FURNITURE or abs(f.t - d.t) > 2.0:
            continue
        ix = max(0.0, min(d.box[2], f.box[2]) - max(d.box[0], f.box[0]))
        iy = max(0.0, min(d.box[3], f.box[3]) - max(d.box[1], f.box[1]))
        best = max(best, ix * iy / max(d.w * d.h, 1e-9))
    return best


def _cut_in(obs, t0: float, t1: float) -> float:
    if not obs.times or not obs.motion:
        return 0.0
    m = np.asarray(obs.motion, float)
    thr = max(40.0, 8.0 * max(float(np.median(m)), 1.0))
    return float(any(t0 <= t <= t1 and v >= thr for t, v in zip(obs.times, m)))


def _series(tr: list[Det], asp: float, ref: np.ndarray) -> dict:
    n = len(tr)
    S = {k: np.full(n, math.nan) for k in ("hn", "r", "ang", "hh", "cy", "top", "bot", "cx", "kp")}
    S["t"] = np.array([d.t for d in tr])
    S["lying"] = np.zeros(n)
    S["upright"] = np.zeros(n)
    S["clip"] = np.zeros(n)
    for i, d in enumerate(tr):
        S["hn"][i] = d.h / ref[i]
        S["r"][i] = (d.w * asp) / max(d.h, 1e-6)
        ang, hh, kc = _torso(d, asp)
        S["ang"][i], S["hh"][i], S["kp"][i] = ang, hh, kc
        S["cy"][i], S["cx"][i], S["top"][i], S["bot"][i] = d.cy, d.cx, d.box[1], d.box[3]
        S["lying"][i] = posture(d) == "lying"
        S["upright"][i] = posture(d) == "upright"
        S["clip"][i] = _clipped(d)
    return S


def _kp_y(d: Det, ids) -> float:
    k = d.kpts
    if not k or len(k) < 17:
        return math.nan
    ys = [k[i][1] for i in ids if k[i][2] >= 0.3]
    return float(np.mean(ys)) if ys else math.nan


def _geom_features(tr, S, idx, pre, end, h: float) -> list[float]:
    """8 keypoint-geometry features of one window (NaN where keypoints are missing)."""
    def mean_over(f, sel):
        v = np.array([f(tr[int(i)]) for i in sel], float)
        v = v[~np.isnan(v)]
        return float(v.mean()) if len(v) else math.nan

    hip, ank, sho, nose = (lambda d: _kp_y(d, (11, 12))), (lambda d: _kp_y(d, (15, 16))), (lambda d: _kp_y(d, (5, 6))), (lambda d: _kp_y(d, (0,)))
    rel = lambda d: ank(d) - hip(d)
    ts = S["t"][idx]
    ang = S["ang"][idx]
    ang_rate = math.nan
    if len(ang) > 1:
        ar = np.abs(np.diff(ang)) / np.maximum(np.diff(ts), 1.0 / 6.0)
        ar = ar[~np.isnan(ar)]
        ang_rate = float(ar.max()) if len(ar) else math.nan
    hn = S["hn"][idx]
    desc = math.nan                                   # seconds from "standing height" (>= 0.85) to "collapsed" (<= 0.6): short = fall
    up, down = np.where(hn >= 0.85)[0], np.where(hn <= 0.6)[0]
    if len(up) and len(down):
        later = [x for x in down if x > up[0]]
        if later:
            desc = float(ts[later[0]] - ts[up[0]])
    ank_conf = mean_over(lambda d: (d.kpts[15][2] + d.kpts[16][2]) / 2 if d.kpts and len(d.kpts) > 16 else math.nan, idx)
    return [mean_over(rel, end) / h, (mean_over(hip, end) - mean_over(hip, pre)) / h, mean_over(lambda d: hip(d) - sho(d), end) / h,
            ang_rate, desc, (mean_over(nose, end) - mean_over(nose, pre)) / h, mean_over(rel, pre) / h, ank_conf]


def _m(a):
    a = a[~np.isnan(a)]
    return float(a.mean()) if len(a) else math.nan


def window_vector(obs, tr, S, ref, t: float) -> list[float] | None:
    """window features (FEATURES) for the window around time t of one track (None when the window has < 3 samples)."""
    t = float(t)
    idx = np.where((S["t"] >= t - WIN_PRE) & (S["t"] <= t + WIN_POST))[0]
    if len(idx) < 3:
        return None
    ts = S["t"][idx]
    pre = idx[S["t"][idx] <= t + 0.25]
    end = idx[S["t"][idx] >= t + WIN_POST - 0.9]
    if len(pre) == 0 or len(end) == 0:
        return None
    h = float(np.nanmedian(ref[idx]))
    g = lambda k, sel: _m(S[k][sel])
    hn_pre, hn_end = g("hn", pre), g("hn", end)
    r_pre, r_end = g("r", pre), g("r", end)
    ang_pre, ang_end = g("ang", pre), g("ang", end)
    hh_pre, hh_end = g("hh", pre), g("hh", end)
    dts = np.maximum(np.diff(ts), 1.0 / 6.0)
    dtop = np.diff(S["top"][idx]) / h / dts
    dcy = np.diff(S["cy"][idx]) / h / dts
    v_top = float(np.nanmax(dtop)) if len(dtop) else 0.0
    v_cy = float(np.nanmax(dcy)) if len(dcy) else 0.0
    # 1 s displacement of the top edge (robust to single-frame jitter)
    v1 = 0.0
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            if 0.5 <= ts[b] - ts[a] <= 1.2:
                v1 = max(v1, (S["top"][idx][b] - S["top"][idx][a]) / h / (ts[b] - ts[a]))
    sp = np.diff(S["top"][idx]) / h / dts
    acc = float(np.nanmax(np.diff(sp))) if len(sp) > 1 else 0.0
    ce = S["cx"][end], S["cy"][end]
    travel = float(np.hypot(np.nanmax(ce[0]) - np.nanmin(ce[0]), np.nanmax(ce[1]) - np.nanmin(ce[1])) / h)
    hn_std = float(np.nanstd(S["hn"][end])) if len(end) > 1 else 0.0
    hist = np.where((S["t"] >= t - 6.0) & (S["t"] <= t - 1.0))[0]
    up_hist = float(S["upright"][hist].mean()) if len(hist) else 0.0
    after = np.where((S["t"] >= t + 1.5) & (S["t"] <= t + 4.0))[0]
    stay_lie = float(S["lying"][after].mean()) if len(after) else math.nan      # still down 1.5-4 s later (fall) vs back up (sit/kneel/bend)
    stay_hn = _m(S["hn"][after]) if len(after) else math.nan
    last_d = tr[int(end[-1])]
    furn = max(_furniture_overlap(obs, tr[int(i)]) for i in end[:: max(1, len(end) // 3)])
    row = [
        hn_pre, hn_end, hn_end - hn_pre, float(np.nanmin(S["hn"][idx])), r_pre, r_end, r_end - r_pre,
        ang_pre, ang_end, ang_end - ang_pre, float(np.nanmax(S["ang"][idx])) if not np.all(np.isnan(S["ang"][idx])) else math.nan,
        hh_pre, hh_end, hh_end - hh_pre, v_top, v_cy, v1, acc, travel, hn_std, float(S["lying"][end].mean()),
        float(S["upright"][pre].mean()), furn, _cut_in(obs, t - WIN_PRE, t + WIN_POST), float(S["clip"][idx].mean()),
        float(np.mean([tr[int(i)].kpts is not None for i in idx])), float(len(idx)), up_hist, h, float(S["cy"][end].mean()),
        float(S["bot"][end].mean()), float(S["top"][end].mean() - S["top"][pre].mean()) / h, last_d.w,
        float(obs.duration - t - WIN_POST <= 0.5), float(np.nanmean(S["kp"][idx])), float(t + WIN_POST - ts[-1]),
        float(min(t - S["t"][0], 6.0)), float(min(S["t"][-1] - t, 4.0)), stay_lie, stay_hn,
        *_geom_features(tr, S, idx, pre, end, h),
    ]
    return [NAN_FILL if (isinstance(v, float) and math.isnan(v)) else float(v) for v in row]


def track_windows(obs, cfg: dict | None = None):
    """Yield (tid, t, vector, track) for every 0.5 s window of every person track (>= 1.5 s long)."""
    cfg = cfg or {}
    asp = _pix_aspect(obs)
    for tid, tr in C.relink(_fused_persons(obs, cfg.get("min_h", 0.08)), 0.2, cfg.get("relink_gap", 6.0)).items():
        if len(tr) < 3 or tr[-1].t - tr[0].t < 1.0:
            continue
        ref = _ref_heights(tr)
        S = _series(tr, asp, ref)
        t = tr[0].t + 0.25          # clips cut right around a fall (UR Fall) start mid-action: truncated pre-window, `pre_len` says so
        end = tr[-1].t + 0.5
        while t <= end:
            v = window_vector(obs, tr, S, ref, t)
            if v is not None:
                yield tid, t, v, tr
            t += STRIDE


# ───────────────────────────── model (boosted trees as JSON) ─────────────────────────────

class TreeModel:
    """Gradient-boosted regression trees (sklearn GradientBoostingClassifier export). Predict = sigmoid(init + lr * sum(tree))."""

    def __init__(self, d: dict):
        self.d = d
        self.init, self.lr = float(d["init"]), float(d["lr"])
        self.trees = [{k: np.asarray(v) for k, v in t.items()} for t in d["trees"]]
        self.features = d["features"]
        self.cols = [FEATURES.index(f) for f in self.features] if all(f in FEATURES for f in self.features) else None

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        gated = self._bend_gate(X)
        if self.cols is not None and X.shape[1] == len(FEATURES) and len(self.cols) != len(FEATURES):
            X = X[:, self.cols]             # the model was trained on a subset of the window features (by name)
        raw = np.full(len(X), self.init)
        for t in self.trees:
            node = np.zeros(len(X), int)
            for _ in range(int(t["depth"]) + 1):
                f, th = t["feature"][node], t["threshold"][node]
                leaf = f < 0
                go_left = X[np.arange(len(X)), np.where(leaf, 0, f)] <= th
                node = np.where(leaf, node, np.where(go_left, t["left"][node], t["right"][node]))
            raw += self.lr * t["value"][node]
        p = 1.0 / (1.0 + np.exp(-raw))
        return np.where(gated, 0.0, p) if gated is not None else p

    def _bend_gate(self, X: np.ndarray):
        """Physical prior (model json `gate`): a window whose hips are still well above the ankles (> gate.hip_rel_end, in body
        heights) while the body is still tall (hn_end > gate.hn_end) is somebody bending/crouching/doing push-ups, not lying on the
        floor after a fall."""
        g = self.d.get("gate")
        if not g or X.shape[1] != len(FEATURES):
            return None
        hip, hn = X[:, FEATURES.index("hip_rel_end")], X[:, FEATURES.index("hn_end")]
        return (hip > float(g["hip_rel_end"])) & (hip > -5.0) & (hn > float(g["hn_end"]))

    @staticmethod
    def export(gb, features: list[str], extra: dict | None = None) -> dict:
        trees = []
        for est in gb.estimators_[:, 0]:
            t = est.tree_
            trees.append(dict(feature=[int(x) for x in t.feature], threshold=[round(float(x), 5) for x in t.threshold],
                              left=[int(x) for x in t.children_left], right=[int(x) for x in t.children_right],
                              value=[round(float(x[0][0]), 6) for x in t.value], depth=int(t.max_depth)))
        prior = float(gb.init_.class_prior_[1]) if hasattr(gb.init_, "class_prior_") else 0.5
        return dict(features=features, init=math.log(prior / (1 - prior)), lr=float(gb.learning_rate), trees=trees, **(extra or {}))


@lru_cache(maxsize=1)
def load_model() -> TreeModel | None:
    try:
        return TreeModel(json.loads(MODEL_PATH.read_text()))
    except (OSError, ValueError, KeyError):
        return None


# ───────────────────────────── decoding ─────────────────────────────

DECODE = dict(hi=0.5, lo=0.35, gap=1.0, smooth=3, min_len=0.0, max_len=8.0, pad=0.25)


def decode_events(ts: list[float], p: list[float], cfg: dict | None = None) -> list[tuple[float, float, float]]:
    """(start, end, peak) events from per-window probabilities of ONE track: moving-median smoothing, open at p >= hi, stay open
    while p >= lo (hysteresis), merge runs <= gap apart, cap length at max_len around the peak."""
    c = {**DECODE, **(cfg or {})}
    if not ts:
        return []
    p = np.asarray(p, float)
    k = int(c["smooth"])
    if k > 1 and len(p) >= k:
        pad = k // 2
        q = np.pad(p, pad, mode="edge")
        p = np.array([np.median(q[i:i + k]) for i in range(len(p))])
    runs, i = [], 0
    while i < len(p):
        if p[i] >= c["hi"]:
            a = i
            while a > 0 and p[a - 1] >= c["lo"]:
                a -= 1
            b = i
            while b + 1 < len(p) and p[b + 1] >= c["lo"]:
                b += 1
            runs.append([ts[a], ts[b], float(p[a:b + 1].max()), a, b])
            i = b + 1
        else:
            i += 1
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= c["gap"]:
            merged[-1][1], merged[-1][2], merged[-1][4] = r[1], max(merged[-1][2], r[2]), r[4]
        else:
            merged.append(r)
    out = []
    for a, b, pk, ia, ib in merged:
        s, e = a - c["pad"], b + c["pad"]
        if e - s > c["max_len"]:
            tp = ts[ia + int(np.argmax(p[ia:ib + 1]))]
            s, e = tp - c["max_len"] / 2, tp + c["max_len"] / 2
        if e - s >= c["min_len"]:
            out.append((max(0.0, s), e, pk))
    return out


# ───────────────────────────── temporal state machine (post-filter) ─────────────────────────────

SM_DEFAULT = dict(enabled=True, up_back=5.0, drop_max=2.0, still_s=2.0, still_q=0.6, still_min_s=1.0, travel_max=1.5)


def event_state(tr: list[Det], S: dict, s: float, e: float, cfg: dict | None = None) -> dict:
    """Standard fall state machine on one decoded event of one track: UPRIGHT -> rapid DROP -> LYING-STILL.

    Returns features and the verdict `ok`: the person must be observed upright in the `up_back` s before the event end, reach a
    lying posture within `drop_max` s of the last upright sample (a fall; lying down on purpose takes longer), and then stay down
    (lying fraction >= `still_q` and little travel) for `still_s` s (or until the track ends, if at least `still_min_s` was seen).
    A person who is already on the floor when the event opens (no upright sample before it) is never a fall."""
    c = {**SM_DEFAULT, **(cfg or {})}
    t = S["t"]
    up = (S["upright"] > 0) | ((S["hn"] >= 0.85) & (S["r"] < 0.8))
    lie = (S["lying"] > 0) | (S["r"] >= 1.0)
    win = np.where((t >= s - c["up_back"]) & (t <= e))[0]
    ups = [i for i in win if up[i]]
    out = dict(has_up=bool(ups), drop_dt=math.nan, still_frac=math.nan, still_len=0.0, travel=math.nan, at_end=False, ok=False)
    if not ups:
        return out
    best = None
    for iu in reversed(ups):                        # the transition that matters: the LAST upright sample followed by a lying one
        later = [j for j in range(iu + 1, len(t)) if lie[j] and t[j] <= e + 2.0]
        if later:
            best = (iu, later[0])
            break
    if best is None:
        return out
    iu, il = best
    out["drop_dt"] = float(t[il] - t[iu])
    after = np.where((t >= t[il]) & (t <= t[il] + c["still_s"]))[0]
    out["still_len"] = float(t[after[-1]] - t[il]) if len(after) else 0.0
    if len(after):
        out["still_frac"] = float(lie[after].mean())
        h = max(float(np.nanmedian(S["bot"][after] - S["top"][after])), 1e-3)
        out["travel"] = float(np.hypot(np.nanmax(S["cx"][after]) - np.nanmin(S["cx"][after]),
                                       np.nanmax(S["cy"][after]) - np.nanmin(S["cy"][after])) / h)
    out["at_end"] = bool(len(after)) and bool(t[after[-1]] >= t[-1] - 0.3)
    out["ok"] = event_state_ok(out, c)
    return out


def event_state_ok(st: dict, c: dict) -> bool:
    """Verdict of the state machine from `event_state` features and parameters (also used offline by scripts/fall_sm.py)."""
    if not st["has_up"] or st["drop_dt"] != st["drop_dt"]:
        return False
    enough = st["still_len"] >= c["still_s"] - 0.25 or (st["still_len"] >= c.get("still_min_s", 1.0) and st["at_end"])
    return bool(st["drop_dt"] <= c["drop_max"] and enough and st["still_frac"] >= c["still_q"] and st["travel"] <= c["travel_max"])


def score_windows(obs, cfg: dict | None = None, model: TreeModel | None = None):
    """{tid: (times, probs, track)} for every person track."""
    model = model or load_model()
    if model is None:
        return {}
    per: dict = {}
    for tid, t, v, tr in track_windows(obs, cfg):
        per.setdefault(tid, ([], [], [], tr))
        per[tid][0].append(t)
        per[tid][2].append(v)
    out = {}
    for tid, (ts, _, vs, tr) in per.items():
        out[tid] = (ts, model.predict(np.asarray(vs)).tolist(), tr)
    return out


def rule_fall_ml(obs, cfg, sid):
    """Candidates for scenario 6: one per decoded fall event (score = peak probability), with the faller's box timeline."""
    model = load_model()
    if model is None:
        return []
    dec = {**DECODE, **{k: cfg[k] for k in DECODE if k in cfg}}
    if "threshold" in cfg:
        dec["hi"] = float(cfg["threshold"])
        dec["lo"] = float(cfg.get("lo", 0.7 * dec["hi"]))
    elif "threshold" in model.d:
        dec["hi"] = float(model.d["threshold"])
        dec["lo"] = float(model.d.get("lo", 0.7 * dec["hi"]))
        dec["pad"] = float(model.d.get("pad", dec["pad"]))
    dt = _step(obs)
    sm = cfg.get("sm", model.d.get("sm"))                      # temporal state machine (post-filter); off unless asked for
    sm = {**SM_DEFAULT, **sm} if isinstance(sm, dict) else (dict(SM_DEFAULT) if sm else None)
    out = []
    for tid, (ts, p, tr) in score_windows(obs, cfg, model).items():
        S = _series(tr, _pix_aspect(obs), _ref_heights(tr)) if sm else None
        for s, e, pk in decode_events(ts, p, dec):
            if sm and not event_state(tr, S, s, e, sm)["ok"]:
                continue
            seg = [x for x in tr if s - 0.5 <= x.t <= e + 2.0] or tr[:1]
            c = C._mk(sid, obs, s, max(e, s + 0.5), pk, f"fall (learned pose-sequence model): peak p={pk:.2f}",
                      ev=sorted({round(max(0.0, s + 0.3), 2), round((s + e) / 2 + 0.5, 2), round(min(e + 1.0, obs.duration), 2)}),
                      box=C._union_box(seg, 0.03), tids=[tid], posture_source="pose", model_p=round(pk, 3),
                      event_group=f"person_down@{round(s)}")
            out.append(_stamp(c, [(x.t, x, "person") for x in seg], dt))
    return C._dedupe(out)
