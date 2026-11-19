"""Fight (30) and aggression (53): learned pose-interaction window classifier over cached yolo-pose + COCO observations.

Literature basis (skeleton-interaction violence detection; pure keypoint + motion features, no RGB network, so it fits an NVR):
DIFEM (key-point interaction features + Random Forest, 96.5% on RWF-2000), "Human skeletons and change detection for efficient
violence detection in surveillance videos" (pose + frame-change gating, RWF-2000 90.3%), YOLO11-pose + relative-angle Random Forest for
moderate violence (pushing), and kinematic/interaction features (hand speed, arm extension, proximity) for robbery on edge devices.
RGB video networks (I3D / MoViNet / VideoMAE) are more accurate on RWF-2000 but cost 10-100x the compute and decode every frame; the
pose tracks are already produced at ingest for falls, so this adds ~ms per video.

Per 2.0 s window (stride 0.5 s, scene level because ByteTrack IDs break in a brawl) 28 scale-free features are built from the cached
persons: global frame-difference energy (absolute, vs the clip baseline, spikes = cuts), people count, close-contact pairs (box gap in
body heights), articulated limb speed (hip-relative, `lake.fight.limb_speed`: wrists/ankles separately for punches and kicks), arm
extension, raised-arm fraction, limbs entering another person's box (strike/grab), approach speed of the closest pair, overlap and
one-sided vs mutual activity (attack vs scuffle). Gradient-boosted trees (`violence_model.json`, numpy inference, trained on DEV only,
`scripts/eval_violence.py`) give a window probability; `decode_events` turns it into events with hysteresis. Fight (30) and aggression
(53) are two OPERATING POINTS of the same model: aggression keeps the permissive point (a single strike / one-sided attack /
threatening burst, >= 1 s, flag tier) and fight the strict one (sustained mutual altercation, >= 2 s). The CLIP verifier stays the
second stage (verifier_cal.json); it cannot see motion, it only rejects non-fight scenes.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from vitasense import tuning as _tuning
from ..lake import fight as F
from . import candidates as C
from . import fight_clip as FC
from .rules_fall_ml import TreeModel, decode_events
from .rules_person import _stamp, _step

MODEL_PATH = Path(__file__).with_name("violence_model.json")
WIN, STRIDE = 2.0, 0.5
NAN_FILL = -9.0

FEATURES = [
    "m_mean", "m_max", "m_rel", "m_std", "m_cut",
    "n_p", "n_pose", "n_close", "close_frac", "min_gap", "approach",
    "limb_max", "limb_mean", "limb_p90", "act_frac", "act_frac2", "wrist_max", "ankle_max", "ext_max", "raised_frac",
    "reach_frac", "reach_max", "iou_max", "asym", "kp_conf", "dur_frac", "fast_pairs", "two_active",
]
# Window features that describe WHERE the window sits (not the motion) are deliberately absent so the model cannot memorise clip
# trimming conventions (same lesson as the fall model).


def _aspect(obs) -> float:
    W, H = obs.size if obs.size and obs.size[0] and obs.size[1] else (16, 9)
    return W / H


def _ext(k, h, asp, conf=0.3):
    """Max wrist-to-shoulder distance in body heights (arm extension: punch / push / grab / throw)."""
    best = 0.0
    for sh, wr in ((5, 9), (6, 10)):
        if k[sh][2] >= conf and k[wr][2] >= conf:
            best = max(best, math.hypot((k[wr][0] - k[sh][0]) * asp, k[wr][1] - k[sh][1]) / max(h, 1e-6))
    return best


def _raised(k, conf=0.3) -> bool:
    return any(k[wr][2] >= conf and k[sh][2] >= conf and k[wr][1] < k[sh][1] for sh, wr in ((5, 9), (6, 10)))


def sample_table(obs, cfg: dict | None = None):
    """Per-sample (obs.times order) scene summary: dict of arrays. One pass over the pose tracks, reused by every window."""
    cfg = cfg or {}
    asp = _aspect(obs)
    dt = _step(obs)
    min_h = cfg.get("min_h", 0.10)
    times = [round(float(t), 3) for t in obs.times]
    idx = {t: i for i, t in enumerate(times)}
    n = len(times)
    T = {k: np.zeros(n) for k in ("n_p", "n_pose", "n_close", "min_gap", "limb", "limb2", "wrist", "ankle", "ext", "raised", "reach",
                                 "iou", "kp", "two_active")}
    T["min_gap"][:] = 9.0
    boxes = defaultdict(list)
    for model in ("coco", "pose"):
        for d in obs.dets.get(model, []):
            if d.cls == "person" and d.h >= min_h and round(d.t, 3) in idx:
                boxes[idx[round(d.t, 3)]].append(d.box)
    for i, bs in boxes.items():
        # coco + pose see the same person twice: de-duplicate (IoU >= 0.6) before counting people / pairs
        keep = []
        for b in bs:
            if all(_iou(b, q) < 0.6 for q in keep):
                keep.append(b)
        T["n_p"][i] = len(keep)
        for a in range(len(keep)):
            for c in range(a + 1, len(keep)):
                g = F.box_gap(keep[a], keep[c], asp)
                T["min_gap"][i] = min(T["min_gap"][i], g)
                T["n_close"][i] += g <= 0.35
                T["iou"][i] = max(T["iou"][i], _iou(keep[a], keep[c]))
    pose = [d for d in obs.dets.get("pose", []) if d.cls == "person" and d.kpts and d.h >= min_h and round(d.t, 3) in idx]
    per_t = defaultdict(list)
    tracks = defaultdict(list)
    for d in pose:
        per_t[idx[round(d.t, 3)]].append(d)
        tracks[d.tid].append(d)
    prev = {}
    for tr in tracks.values():
        tr.sort(key=lambda d: d.t)
        for a, b in zip(tr, tr[1:]):
            if b.t - a.t <= 2.5 * dt:
                prev[id(b)] = a
    for i, ds in per_t.items():
        T["n_pose"][i] = len(ds)
        speeds, spw, spa = [], [], []
        for d in ds:
            T["kp"][i] += np.mean([d.kpts[j][2] for j in (5, 6, 11, 12)]) / len(ds)
            T["ext"][i] = max(T["ext"][i], _ext(d.kpts, d.h, asp))
            T["raised"][i] += _raised(d.kpts) / len(ds)
            p = prev.get(id(d))
            sp = F.limb_speed(p.kpts, d.kpts, d.t - p.t, d.h, asp) if p is not None else 0.0
            speeds.append(sp)
            if p is not None:
                spw.append(_sub_speed(p, d, F.WRISTS, asp))
                spa.append(_sub_speed(p, d, F.ANKLES, asp))
            for o in ds:
                if o is not d and F.reach_contact(d.kpts, o.box, asp):
                    T["reach"][i] = 1.0
        speeds.sort(reverse=True)
        T["limb"][i] = speeds[0] if speeds else 0.0
        T["limb2"][i] = speeds[1] if len(speeds) > 1 else 0.0
        T["wrist"][i] = max(spw, default=0.0)
        T["ankle"][i] = max(spa, default=0.0)
        T["two_active"][i] = float(len(speeds) > 1 and speeds[1] >= 1.0)
    return times, T


def _sub_speed(a, b, joints, asp, conf=0.3):
    ha, hb = F.hip_center(a.kpts, conf), F.hip_center(b.kpts, conf)
    dt = b.t - a.t
    if ha is None or hb is None or dt <= 0:
        return 0.0
    sp = []
    for j in joints:
        p, q = F._kp(a.kpts, j, conf), F._kp(b.kpts, j, conf)
        if p is not None and q is not None:
            sp.append(math.hypot(((q[0] - hb[0]) - (p[0] - ha[0])) * asp, (q[1] - hb[1]) - (p[1] - ha[1])) / max(b.h, 1e-6) / dt)
    return max(sp, default=0.0)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def window_matrix(obs, cfg: dict | None = None):
    """(window start times, X [n_windows x len(FEATURES)]) for the whole video."""
    times, T = sample_table(obs, cfg)
    if len(times) < 3:
        return np.zeros(0), np.zeros((0, len(FEATURES)))
    ts = np.asarray(times)
    mo = np.asarray(obs.motion if len(obs.motion) == len(ts) else np.zeros(len(ts)), float)
    base = max(float(np.median(mo)), 1.0)
    cut_thr = max(40.0, 8.0 * base)
    dt = _step(obs)
    starts, rows = [], []
    t0 = ts[0]
    while t0 + 0.5 * WIN <= ts[-1] + 1e-6:
        sel = (ts >= t0) & (ts < t0 + WIN)
        k = int(sel.sum())
        if k >= max(3, int(0.5 * WIN / dt)):
            m = mo[sel]
            n_close = T["n_close"][sel]
            lim = T["limb"][sel]
            lim2 = T["limb2"][sel]
            gap = T["min_gap"][sel]
            half = max(1, k // 2)
            approach = float(np.mean(gap[:half]) - np.mean(gap[-half:])) if k >= 4 else 0.0
            cb = T["n_p"][sel] >= 2
            rows.append([
                float(m.mean()), float(m.max()), float(m.mean() / base), float(m.std()), float((m >= cut_thr).any()),
                float(T["n_p"][sel].mean()), float(T["n_pose"][sel].mean()), float(n_close.max()), float((n_close > 0).mean()),
                float(gap.min()), approach,
                float(lim.max()), float(lim.mean()), float(np.percentile(lim, 90)), float((lim >= 1.3).mean()), float((lim >= 2.5).mean()),
                float(T["wrist"][sel].max()), float(T["ankle"][sel].max()), float(T["ext"][sel].max()), float(T["raised"][sel].mean()),
                float(T["reach"][sel].mean()), float(T["reach"][sel].max()), float(T["iou"][sel].max()),
                float((lim - lim2).mean() / max(float(lim.mean()), 0.3)),
                float(T["kp"][sel].mean()), float(cb.mean()),
                float(((n_close > 0) & (lim >= 1.3)).mean()), float(T["two_active"][sel].mean()),
            ])
            starts.append(float(t0))
        t0 += STRIDE
    return np.asarray(starts), np.asarray(rows, float).reshape(-1, len(FEATURES))


# ───────────────────────────── model + decoding ─────────────────────────────

@lru_cache(maxsize=1)
def load_model() -> TreeModel | None:
    try:
        d = json.loads(MODEL_PATH.read_text())
        m = TreeModel(d)
        m.cols = None
        return m
    except (OSError, ValueError, KeyError):
        return None


DEFAULTS = {
    "fight": dict(hi=0.5, lo=0.35, gap=2.0, smooth=3, min_len=2.0, max_len=20.0, pad=0.5),
    "aggression": dict(hi=0.35, lo=0.25, gap=2.0, smooth=3, min_len=1.0, max_len=12.0, pad=0.5),
}


# Fused fight point (cfg fuse_clip): window score = W_POSE * pose-model probability + (1 - W_POSE) * CLIP zero-shot fight probability (fight_clip.py).
# Fixed 50/50 weights, no fitting. Values and provenance live in vitasense/tuning.json ("fight_fused"); see evals/validation/30.md.
def fused_decode() -> dict:
    """Decoder settings of the fused fight point (vitasense/tuning.json "fight_fused"; provenance there)."""
    d = _tuning.section("fight_fused")
    d.pop("w_pose")
    return d


def w_pose() -> float:
    return float(_tuning.get("fight_fused", "w_pose"))


def fused_probs(obs, cfg: dict | None = None, model: TreeModel | None = None):
    """(times, fused score per window): pose-interaction probability averaged with the CLIP zero-shot fight score around the window."""
    ts, p = window_probs(obs, cfg, model)
    if not len(ts):
        return ts, p
    ct, cs = FC.series(obs.video_path, cache_dir=(cfg or {}).get("clip_cache"))
    c = FC.at(np.asarray(ts) + WIN / 2.0, ct, cs, half=WIN / 2.0)
    w = w_pose()
    return ts, w * np.asarray(p) + (1.0 - w) * c


def window_probs(obs, cfg: dict | None = None, model: TreeModel | None = None):
    model = model or load_model()
    if model is None:
        return np.zeros(0), np.zeros(0)
    ts, X = window_matrix(obs, cfg)
    if not len(ts):
        return ts, np.zeros(0)
    return ts, model.predict(X)


def decode(ts, p, dec: dict, duration: float = 0.0):
    """(start, end, peak) events from window probabilities; a window labelled at t covers [t, t+WIN) so the end is extended."""
    out = []
    for s, e, pk in decode_events(list(ts), list(p), {**dec, "min_len": 0.0}):
        e = e + WIN - STRIDE
        out.append((s, min(e, duration) if duration else e, pk))
    return [x for x in out if x[1] - x[0] >= dec.get("min_len", 0.0) - 1e-6]


def _events(obs, cfg, sid, tier: str):
    model = load_model()
    if model is None:
        return []
    fuse = tier == "fight" and bool(cfg.get("fuse_clip"))
    dec = {**DEFAULTS[tier], **model.d.get("decode", {}).get(tier, {}), **{k: cfg[k] for k in DEFAULTS[tier] if k in cfg}}
    if fuse:
        base = fused_decode()
        dec = {**base, **{k: cfg[k] for k in base if k in cfg}}
    ts, p = (fused_probs if fuse else window_probs)(obs, cfg, model)
    if not len(ts):
        return []
    dt = _step(obs)
    out = []
    for s, e, pk in decode(ts, p, dec, obs.duration):
        persons = [d for model_ in ("pose", "coco") for d in obs.dets.get(model_, []) if d.cls == "person" and s <= d.t <= e and d.h >= 0.10]
        reason = (f"{tier}: pose-interaction model + CLIP zero-shot (fused) peak {pk:.2f} for {e - s:.1f}s" if fuse
                  else f"{tier}: learned pose-interaction model peak p={pk:.2f} for {e - s:.1f}s")
        c = C._mk(sid, obs, s, max(e, s + 0.5), pk, reason, ev=[s, (s + e) / 2, e], box=C._union_box(persons, 0.03) if persons else None,
                  model_p=round(pk, 3), event_group=f"violence@{round(s)}")
        out.append(_stamp(c, [(d.t, d, f"person ({tier})") for d in persons[:400] if d.tid >= 0], dt) if persons else c)
    return C._dedupe(out)


def rule_fight(obs, cfg, sid):
    return _events(obs, cfg, sid, "fight")


def rule_aggression(obs, cfg, sid):
    return _events(obs, cfg, sid, "aggression")
