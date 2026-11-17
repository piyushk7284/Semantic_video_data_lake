"""Fight / physical altercation (scenario 30): pose-interaction + limb-motion-energy rule over cached yolov8n-pose tracks.

Stage-1 only (cached observations, no video decode). Per pair of person tracks that co-occur: close contact (box gap), fast
ARTICULATED limb motion (hip-relative wrist/elbow/ankle/knee speed, lake.fight.limb_speed), and limbs entering the other person's
box (lake.fight.reach_contact), over sliding windows of `win_s`; qualifying windows are merged into events. The CLIP verifier is the
mandatory second stage and is NOT the detector: CLIP on a pair crop cannot see motion.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from ..lake import fight as F
from . import candidates as C
from .rules_person import _stamp, _step


def _by_time(tr):
    return {round(d.t, 3): d for d in tr}


def pair_series(a, b, aspect, dt, cfg):
    """Per co-occurring sample t: (t, close, active, contact, act). Limb speed needs the PREVIOUS sample of the same track
    within 2.5 sampling steps (a detection gap would otherwise fake a fast limb)."""
    ta, tb = _by_time(a), _by_time(b)
    prev_a, prev_b = {}, {}
    for tr, pv in ((a, prev_a), (b, prev_b)):
        for x, y in zip(tr, tr[1:]):
            if y.t - x.t <= 2.5 * dt:
                pv[round(y.t, 3)] = x
    rows = []
    for t in sorted(set(ta) & set(tb)):
        da, db = ta[t], tb[t]
        close = F.box_gap(da.box, db.box, aspect) <= cfg.get("max_gap", 0.35)
        sa = F.limb_speed(prev_a[t].kpts, da.kpts, da.t - prev_a[t].t, da.h, aspect) if t in prev_a else 0.0
        sb = F.limb_speed(prev_b[t].kpts, db.kpts, db.t - prev_b[t].t, db.h, aspect) if t in prev_b else 0.0
        act = max(sa, sb)
        contact = F.reach_contact(da.kpts, db.box, aspect) or F.reach_contact(db.kpts, da.box, aspect)
        rows.append((da.t, close, close and act >= cfg.get("act_thr", 1.3), close and contact and act >= 0.6 * cfg.get("act_thr", 1.3), act, da, db))
    return rows


def _close_series(obs, aspect, max_gap, min_h):
    """Per sample time: True when >= 1 pair of COCO/pose persons is in close contact (union of both detectors, so a person only
    one of them found still counts)."""
    per = defaultdict(list)
    for model in ("coco", "pose"):
        for d in obs.dets.get(model, []):
            if d.cls == "person" and d.h >= min_h:
                per[round(d.t, 2)].append(d.box)
    return [F.count_close_pairs(per.get(round(t, 2), []), aspect, max_gap) > 0 for t in obs.times]


def rule_fight(obs, cfg, sid):
    """Motion burst (global frame-difference energy, lake.fight.motion_burst_score) WHILE people are in close contact, boosted by the
    pose-interaction window score (limb speed + limbs entering the other's box). Motion is mandatory (pose alone had video-level AUC
    0.6 on XD/UCF fights; frame-difference energy 0.8-0.95), the pose cue raises the score and the verifier is the second stage.
    Sliding windows of `win_s`, merged into events."""
    import numpy as np
    win = cfg.get("win_s", 2.0)
    dt = _step(obs)
    aspect = obs.size[0] / max(obs.size[1], 1) if obs.size[1] else 1.0
    if not obs.times or not obs.motion:
        return []
    ts = np.asarray(obs.times, float)
    mo = np.asarray(obs.motion, float)
    base = float(np.median(mo))
    close = np.asarray(_close_series(obs, aspect, cfg.get("max_gap", 0.35), cfg.get("min_h", 0.10)))
    pose = [d for d in obs.dets.get("pose", []) if d.cls == "person" and d.kpts and d.h >= cfg.get("min_h", 0.10)]
    tracks = defaultdict(list)
    for d in pose:
        tracks[d.tid].append(d)
    for v in tracks.values():
        v.sort(key=lambda d: d.t)
    pair_rows = [r for (_, a), (_, b) in combinations(tracks.items(), 2) for r in [pair_series(a, b, aspect, dt, cfg)] if len(r) >= 3]
    wins = []
    for t0 in ts:
        sel = (ts >= t0) & (ts < t0 + win)
        if sel.sum() < max(3, int(0.5 * win / dt)) or close[sel].mean() < cfg.get("close_frac", 0.3):
            continue
        burst = F.motion_burst_score(mo[sel], base, cfg.get("abs_thr", 30.0), cfg.get("rel_thr", 1.5))
        if burst <= 0:
            continue
        pose_s = 0.0
        for rows in pair_rows:
            w = [r for r in rows if t0 <= r[0] < t0 + win]
            if len(w) >= 3:
                pose_s = max(pose_s, F.window_score(sum(r[2] for r in w) / len(w), sum(r[3] for r in w) / len(w),
                                                    sum(r[4] for r in w) / len(w), cfg.get("act_thr", 1.3)))
        s = round(0.7 * burst + 0.3 * pose_s, 3)
        if s >= cfg.get("min_score", 0.45):
            wins.append((float(t0), float(min(t0 + win, ts[-1])), s, pose_s))
    out = []
    for t0, t1, s in F.merge_windows([w[:3] for w in wins]):
        hot = [t for t, m in zip(ts, mo) if t0 <= t <= t1 and m >= 0.5 * cfg.get("abs_thr", 30.0)]     # trim the sliding-window smear
        if hot:
            t0, t1 = max(t0, hot[0] - 0.5 / max(obs.sample_fps, 1.0)), min(t1, hot[-1] + 0.5 / max(obs.sample_fps, 1.0))
        ps = max((w[3] for w in wins if w[0] >= t0 and w[1] <= t1), default=0.0)
        persons = [d for model in ("pose", "coco") for d in obs.dets.get(model, []) if d.cls == "person" and t0 <= d.t <= t1 and d.h >= 0.10]
        c = C._mk(sid, obs, t0, max(t1, t0 + 0.5), s,
                  f"fight: close-contact people with a motion burst ({s:.2f}; pose interaction {ps:.2f}) for {t1 - t0:.1f}s",
                  ev=[t0, (t0 + t1) / 2, t1], box=C._union_box(persons, 0.03) if persons else None, pose_interaction=ps,
                  event_group=f"fight@{round(t0)}")
        out.append(_stamp(c, [(d.t, d, "person (fight)") for d in persons[:400] if d.tid >= 0], dt) if persons else c)
    return C._dedupe(out)
