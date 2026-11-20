"""Vandalism / property tampering (54): person-object contact rule over cached COCO + pose observations.

There is no mature lightweight model for vandalism: the literature treats it as one class of weakly-supervised video anomaly detection
(UCF-Crime: MIL on I3D/C3D features, then CLIP/VLM-based VAD such as VadCLIP), all of which need RGB video networks. For an NVR we use
the observable physical signature instead: a person stays at (touches / reaches into / strikes) a PARKED object -- a vehicle, a
bench, a window or door -- with sustained limb activity, alone or in a small group, for several seconds. That is exactly the cue that
separates it from people walking past a car (no dwell), people getting in/out of their own car (short, one visit) and
loitering (no limb activity near an object). Per 2 s window (stride 1 s):

  dwell      person centre travel < `max_travel` body heights (stays put)
  contact    a person box within `max_gap` body heights of a parked vehicle/object box (parked = displacement < `park_disp`)
  reach      a wrist/ankle keypoint inside that object's box (touching it, kicking it, scratching it)
  activity   articulated limb speed (hip-relative, lake.fight.limb_speed) or arm extension

Windows with dwell + contact and (reach or activity) score 0.3 contact + 0.35 reach + 0.35 activity; events are merged windows >= `min_s`
(6 s) with score >= 0.9, i.e. BOTH a limb inside the object's box and strong limb activity: the thresholds were set to keep hi-res normal
footage quiet (dev 2/48, test 1/62 false-alarm videos); there is no hi-res vandalism footage to measure recall.
The CLIP verifier (prompts of scenario 54: smashing a window, kicking / keying a car, spray-painting a wall vs people walking
past, getting into their own car, washing a car) is the mandatory second stage.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from ..lake import fight as F
from . import candidates as C
from .observations import VEHICLES
from .rules_person import _fused_persons, _stamp, _step
from .rules_violence import _aspect, _ext

OBJECTS = VEHICLES | {"bench", "chair", "potted plant", "parking meter", "fire hydrant", "stop sign", "tv", "laptop", "suitcase"}
WIN, STRIDE = 2.0, 1.0


def _box_gap(a, b, asp):
    return F.box_gap(a, b, asp)


def _parked(obs):
    """{(cls, tid)} of vehicles/objects whose centre barely moves over the whole video (a parked car, bench, hydrant)."""
    out = {}
    for tid, tr in obs.tracks("coco", OBJECTS).items():
        if len(tr) >= 3 and tr[-1].t - tr[0].t >= 2.0:
            disp = max(math.hypot(d.cx - tr[0].cx, d.cy - tr[0].cy) for d in tr)
            out[tid] = (tr, disp)
    return out


def window_scores(obs, cfg):
    asp = _aspect(obs)
    max_gap, max_travel, park_disp = cfg.get("max_gap", 0.15), cfg.get("max_travel", 0.8), cfg.get("park_disp", 0.06)
    parked = {tid: tr for tid, (tr, disp) in _parked(obs).items() if disp <= park_disp}
    if not parked:
        return []
    pose = [d for d in obs.dets.get("pose", []) if d.cls == "person" and d.kpts and d.h >= 0.10]
    persons = [d for d in _fused_persons(obs, 0.10)]
    by_t = defaultdict(list)
    for d in persons:
        by_t[round(d.t, 2)].append(d)
    veh_t = defaultdict(list)
    for tid, tr in parked.items():
        for d in tr:
            veh_t[round(d.t, 2)].append(d)
    dt = _step(obs)
    pose_tr = defaultdict(list)
    for d in pose:
        pose_tr[d.tid].append(d)
    prev = {}
    for tr in pose_tr.values():
        tr.sort(key=lambda d: d.t)
        for a, b in zip(tr, tr[1:]):
            if b.t - a.t <= 2.5 * dt:
                prev[id(b)] = a
    ts = sorted(set(round(t, 2) for t in obs.times))
    if len(ts) < 3:
        return []
    ids = {t: i for i, t in enumerate(ts)}
    contact, reach, act = np.zeros(len(ts)), np.zeros(len(ts)), np.zeros(len(ts))
    cx, cy = np.full(len(ts), np.nan), np.full(len(ts), np.nan)
    for t in ts:
        i = ids[t]
        ps = by_t.get(t, [])
        vs = veh_t.get(t, [])
        best = None
        for p in ps:
            for v in vs:
                g = _box_gap(p.box, v.box, asp)
                if g <= max_gap:
                    contact[i] = 1.0
                    best = best or p
                    if p.kpts and F.reach_contact(p.kpts, v.box, asp, pad=0.02):
                        reach[i] = 1.0
        if best is not None:
            cx[i], cy[i] = best.cx * asp, best.cy
            pr = prev.get(id(best))
            if best.kpts is not None:
                sp = F.limb_speed(pr.kpts, best.kpts, best.t - pr.t, best.h, asp) if pr is not None else 0.0
                act[i] = min(1.0, max(sp / 2.0, _ext(best.kpts, best.h, asp) / 1.2))
    rows = []
    t0 = ts[0]
    while t0 + 0.5 * WIN <= ts[-1]:
        sel = [ids[t] for t in ts if t0 <= t < t0 + WIN]
        if len(sel) >= 3 and contact[sel].mean() >= 0.5:
            xs = cx[sel][~np.isnan(cx[sel])]
            ys = cy[sel][~np.isnan(cy[sel])]
            travel = float(math.hypot(xs.max() - xs.min(), ys.max() - ys.min())) if len(xs) else 9.0
            h = max((d.h for t in ts if t0 <= t < t0 + WIN for d in by_t.get(t, [])), default=0.2)
            if travel / max(h, 1e-6) <= max_travel and (reach[sel].mean() >= 0.2 or act[sel].mean() >= cfg.get("min_act", 0.25)):
                s = 0.3 * float(contact[sel].mean()) + 0.35 * min(1.0, float(reach[sel].mean()) / 0.3) + 0.35 * min(1.0, float(act[sel].mean()) / 0.4)
                rows.append((t0, t0 + WIN, s))
        t0 += STRIDE
    return rows


def rule_vandal(obs, cfg, sid):
    thr, min_s = cfg.get("min_score", 0.9), cfg.get("min_s", 6.0)
    rows = [r for r in window_scores(obs, cfg) if r[2] >= thr]
    out = []
    for a, b, s in F.merge_windows(rows, gap=cfg.get("gap_s", 2.0)):
        if b - a < min_s:
            continue
        persons = [d for d in _fused_persons(obs, 0.10) if a <= d.t <= b]
        c = C._mk(sid, obs, a, b, s, f"vandalism cue: person dwelling at a parked object with limb activity/touch for {b - a:.1f}s ({s:.2f})",
                  ev=[a, (a + b) / 2, b], box=C._union_box(persons, 0.03) if persons else None, event_group=f"vandal@{round(a)}")
        out.append(_stamp(c, [(d.t, d, "person (vandalism)") for d in persons[:300] if d.tid >= 0], _step(obs)) if persons else c)
    return C._dedupe(out)
