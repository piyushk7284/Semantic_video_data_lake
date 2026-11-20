"""Vehicle collision / road-accident flagging from per-track box timelines (pure functions, no models).

Follows the detector+tracker literature recipe that fits an 8 GB laptop:
  * Ijjina et al. 1911.10037: overlap of two tracked vehicles TRIGGERS a candidate; it is CONFIRMED only by an
    anomaly in speed / heading of a vehicle after the overlap (a bare overlap is mostly perspective or parking).
  * Trajectory conflict analysis (TTC / PET, Ghahremannezhad et al.): the pair must have been APPROACHING before
    contact (closing speed > 0), not overlapping since the first frame.
  * AI City Challenge track 4 (stalled vehicle): a vehicle that was moving and is stationary for seconds afterwards
    is supporting evidence ("post-crash stall").
  * Noise guards: tiny boxes and image-edge-clipped boxes (entering/leaving the frame) are ignored; a coherent
    scene-wide motion (camera pan / dashcam / ego-motion) is subtracted so that background drift is not "speed".
An optional light CLIP check (callable) on the overlap crop can veto candidates (hard negatives: parked cars,
person beside a car). All units: boxes normalised x1,y1,x2,y2; speeds in box-widths per second.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np

VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}
Box = tuple[float, float, float, float]
Timeline = list[tuple[float, Box, str]]          # (t, box, cls), time-sorted


@dataclass
class CollisionParams:
    min_area: float = 0.0015        # ignore boxes smaller than this fraction of the frame
    edge_margin: float = 0.01       # box touching the border within this margin is "clipped"
    ov_thr_vv: float = 0.08         # inter/min(area) for vehicle-vehicle contact
    ov_thr_vp: float = 0.10         # vehicle-person contact
    min_contact_frames: int = 2     # sampled frames of contact (also >= min_contact_sec)
    min_contact_sec: float = 0.25
    gap_sec: float = 1.0            # a contact run ends after this gap
    pre_sec: float = 1.2            # speed window before contact
    post_sec: float = 1.5           # speed window after contact
    v_move: float = 0.5             # widths/s: "moving"
    v_still: float = 0.12           # widths/s: "stationary"
    decel_ratio: float = 0.6        # post/pre speed ratio counted as abrupt deceleration
    heading_deg: float = 45.0       # heading change counted as deflection
    approach_min: float = 0.3       # min decrease of centre distance (in widths) in the pre window
    thr: float = 0.65               # final score threshold (dev-fitted, see evals/results/collision_eval.md)
    strong_decel: float = 0.6       # a lone deceleration cue must remove this fraction of speed (queueing at lights is ~0.5)
    vanish_sec: float = 0.8         # track ends within this long after contact => 'vanish' evidence
    camera_guard: float = 0.8       # fraction of tracks moving coherently => ego-motion
    w: dict = field(default_factory=lambda: dict(decel=0.35, heading=0.25, stall=0.2, approach=0.2, closing=0.15, vanish=0.2))

    def as_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- geometry helpers
def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter_over_min(a: Box, b: Box) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / max(1e-9, min(area(a), area(b)))


def is_edge_clipped(b: Box, m: float) -> bool:
    return b[0] <= m or b[1] <= m or b[2] >= 1 - m or b[3] >= 1 - m


def usable(b: Box, p: CollisionParams) -> bool:
    return area(b) >= p.min_area and not is_edge_clipped(b, p.edge_margin)


def _centre(b: Box, aspect: float):
    return ((b[0] + b[2]) / 2 * aspect, (b[1] + b[3]) / 2)


def _width(b: Box, aspect: float) -> float:
    return max(1e-6, (b[2] - b[0]) * aspect)


# --------------------------------------------------------------------------- kinematics
def velocities(tl: Timeline, aspect: float = 1.0, scene: dict | None = None) -> list[tuple[float, float, float, float]]:
    """Per-step (t_mid, vx, vy, speed) in widths/s from consecutive usable-or-not boxes.
    `scene` = {t: (vx_med, vy_med)} ego-motion to subtract (in image units/s, same as returned vx,vy*width)."""
    out = []
    for (t0, b0, _), (t1, b1, _) in zip(tl, tl[1:]):
        dt = t1 - t0
        if dt <= 0 or dt > 1.0:
            continue
        c0, c1 = _centre(b0, aspect), _centre(b1, aspect)
        vx, vy = (c1[0] - c0[0]) / dt, (c1[1] - c0[1]) / dt
        tm = (t0 + t1) / 2
        if scene:
            sx, sy = scene.get(round(t1, 3), (0.0, 0.0))
            vx, vy = vx - sx, vy - sy
        w = (_width(b0, aspect) + _width(b1, aspect)) / 2
        out.append((tm, vx / w, vy / w, math.hypot(vx, vy) / w))
    return out


def _win(vel, t0, t1):
    return [v for v in vel if t0 <= v[0] <= t1]


def _mean_vec(vs):
    if not vs:
        return None
    return float(np.mean([v[1] for v in vs])), float(np.mean([v[2] for v in vs])), float(np.mean([v[3] for v in vs]))


def scene_motion(tracks: dict[int, Timeline], aspect: float, p: CollisionParams) -> tuple[dict, set]:
    """Median velocity of all tracked objects per timestamp; timestamps where >=4 tracks move coherently are
    returned as ego-motion windows (their median is subtracted from pair kinematics)."""
    by_t: dict[float, list[tuple[float, float]]] = {}
    for tl in tracks.values():
        for (t0, b0, _), (t1, b1, _) in zip(tl, tl[1:]):
            dt = t1 - t0
            if dt <= 0 or dt > 1.0:
                continue
            c0, c1 = _centre(b0, aspect), _centre(b1, aspect)
            by_t.setdefault(round(t1, 3), []).append(((c1[0] - c0[0]) / dt, (c1[1] - c0[1]) / dt))
    scene, ego = {}, set()
    for t, vs in by_t.items():
        if len(vs) < 4:
            continue
        a = np.array(vs)
        med = np.median(a, axis=0)
        mn = float(np.hypot(*med))
        if mn < 0.05:       # image-units/s; ~5% of frame height per second
            continue
        cos = (a @ med) / (np.hypot(a[:, 0], a[:, 1]) * mn + 1e-9)
        if float(np.mean(cos > 0.7)) >= p.camera_guard:
            scene[t] = (float(med[0]), float(med[1]))
            ego.add(t)
    return scene, ego


def stalled_vehicle(tl: Timeline, after_t: float, aspect: float, p: CollisionParams, min_still_sec: float = 2.0) -> bool:
    """Moved earlier (>= v_move) and then stays stationary for >= min_still_sec after `after_t` (AIC track 4 signal)."""
    vel = velocities(tl, aspect)
    pre = _mean_vec(_win(vel, after_t - p.pre_sec, after_t))
    post = _win(vel, after_t, after_t + min_still_sec)
    if pre is None or not post or post[-1][0] - after_t < min_still_sec * 0.6:
        return False
    return pre[2] >= p.v_move and max(v[3] for v in post) <= p.v_still * 2


# --------------------------------------------------------------------------- contact + scoring
def _contact_runs(a: Timeline, b: Timeline, aspect: float, p: CollisionParams, ov_thr: float):
    """Runs of sampled frames where both boxes exist, are usable, and overlap >= ov_thr."""
    ib = {round(t, 3): (bx, c) for t, bx, c in b}
    runs, cur = [], []
    for t, ba, _ in a:
        e = ib.get(round(t, 3))
        if e is None:
            continue
        bb = e[0]
        if usable(ba, p) and usable(bb, p) and inter_over_min(ba, bb) >= ov_thr:
            if cur and t - cur[-1] > p.gap_sec:
                runs.append(cur)
                cur = []
            cur.append(t)
    if cur:
        runs.append(cur)
    return [r for r in runs if len(r) >= p.min_contact_frames and r[-1] - r[0] >= p.min_contact_sec * (len(r) > 1)]


def _dist_widths(a: Timeline, b: Timeline, t: float, aspect: float):
    ba = min(a, key=lambda x: abs(x[0] - t))
    bb = min(b, key=lambda x: abs(x[0] - t))
    if abs(ba[0] - t) > 0.6 or abs(bb[0] - t) > 0.6:
        return None
    ca, cb = _centre(ba[1], aspect), _centre(bb[1], aspect)
    w = (_width(ba[1], aspect) + _width(bb[1], aspect)) / 2
    return math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / w


def _heading_change(vel, t0, t1, t2, p):
    pre = _mean_vec(_win(vel, t0, t1))
    post = _mean_vec(_win(vel, t1, t2))
    if pre is None or post is None or pre[2] < p.v_move or post[2] < p.v_still:
        return 0.0
    n = math.hypot(pre[0], pre[1]) * math.hypot(post[0], post[1])
    if n < 1e-9:
        return 0.0
    cos = max(-1.0, min(1.0, (pre[0] * post[0] + pre[1] * post[1]) / n))
    return math.degrees(math.acos(cos))


def score_pair(ta: Timeline, tb: Timeline, run: list[float], aspect: float, p: CollisionParams, scene=None) -> dict | None:
    """Evidence for one contact run. Returns dict(score, t, reasons...) or None when it is only a perspective overlap."""
    t_c = run[0]
    first = min(ta[0][0], tb[0][0])
    reasons = {}
    # pre-contact approach (TTC proxy): both tracks must exist before contact and the centres must close in
    d_pre = _dist_widths(ta, tb, t_c - p.pre_sec, aspect)
    d_c = _dist_widths(ta, tb, t_c, aspect)
    approach = 0.0
    if d_pre is not None and d_c is not None:
        approach = d_pre - d_c
    seen_before = ta[0][0] <= t_c - 0.4 and tb[0][0] <= t_c - 0.4
    va, vb = velocities(ta, aspect, scene), velocities(tb, aspect, scene)
    pre = [_mean_vec(_win(v, t_c - p.pre_sec, t_c)) for v in (va, vb)]
    # tracks born at contact (tracker only locks on once boxes overlap): fall back to motion inside the contact run
    pre = [x if x is not None else _mean_vec(_win(v, t_c, run[-1])) for x, v in zip(pre, (va, vb))]
    post = [_mean_vec(_win(v, run[-1], run[-1] + p.post_sec)) for v in (va, vb)]
    moving_pre = [x is not None and x[2] >= p.v_move for x in pre]
    if not any(moving_pre):
        return None                                  # nothing was moving before contact: parked / perspective overlap
    sc = 0.0
    if approach >= p.approach_min and seen_before:
        sc += p.w["approach"]
        reasons["approach_w"] = round(approach, 2)
    # relative closing speed (TTC proxy)
    if pre[0] and pre[1]:
        rel = math.hypot(pre[0][0] - pre[1][0], pre[0][1] - pre[1][1])
        if rel >= p.v_move and approach > 0:
            sc += p.w["closing"]
            reasons["closing_w_s"] = round(rel, 2)
    best_decel, best_head, stall, vanish = 0.0, 0.0, False, False
    for i, tl in enumerate((ta, tb)):
        if not moving_pre[i]:
            continue
        if post[i] is None:
            # moving vehicle whose track ends right after contact (deformation / occlusion -> ID loss): weak evidence
            if tl[-1][0] <= run[-1] + p.vanish_sec and not is_edge_clipped(tl[-1][1], 0.04):
                vanish = True
            continue
        ratio = post[i][2] / max(1e-6, pre[i][2])
        if ratio <= p.decel_ratio:
            best_decel = max(best_decel, 1 - ratio)
        h = _heading_change(va if i == 0 else vb, t_c - p.pre_sec, run[-1], run[-1] + p.post_sec, p)
        best_head = max(best_head, h)
        if stalled_vehicle(tl, run[-1], aspect, p):
            stall = True
    if best_decel > 0 and (best_decel >= p.strong_decel or best_head >= p.heading_deg or stall or vanish):
        sc += p.w["decel"] * min(1.0, best_decel / 0.8 + 0.4)
        reasons["decel"] = round(best_decel, 2)
    if best_head >= p.heading_deg:
        sc += p.w["heading"] * min(1.0, best_head / 90.0)
        reasons["heading_deg"] = round(best_head, 0)
    if stall:
        sc += p.w["stall"]
        reasons["stall"] = True
    if vanish:
        sc += p.w["vanish"]
        reasons["vanish"] = True
    if "decel" not in reasons and "heading_deg" not in reasons and "stall" not in reasons and "vanish" not in reasons:
        return None                                  # no post-contact anomaly -> not an accident (Ijjina rule)
    return dict(score=round(min(1.0, sc), 3), t=t_c, t_end=run[-1], reasons=reasons)


def detect_collisions(tracks: dict[int, Timeline], aspect: float = 16 / 9, params: CollisionParams | None = None,
                      crop_check=None, return_all: bool = False) -> list[dict]:
    """tracks: tid -> time-sorted [(t, box, cls)]. crop_check(t, boxA, boxB) -> bool|None (optional CLIP veto, False = veto).
    Returns events [{t0,t1,tids,score,reasons}] with score >= params.thr (or all candidates if return_all)."""
    p = params or CollisionParams()
    ids = [i for i, tl in tracks.items() if tl]
    scene, _ego = scene_motion(tracks, aspect, p)
    # keep (t,box) sorted
    tr = {i: sorted(tracks[i], key=lambda x: x[0]) for i in ids}
    events = []
    for ai in range(len(ids)):
        for bi in range(ai + 1, len(ids)):
            ia, ib = ids[ai], ids[bi]
            ta, tb = tr[ia], tr[ib]
            ca, cb = ta[0][2], tb[0][2]
            va, vb = ca in VEHICLES, cb in VEHICLES
            if not (va or vb):
                continue
            pair_vp = not (va and vb)
            if pair_vp and not ({ca, cb} & {"person"}):
                continue
            if ta[-1][0] < tb[0][0] or tb[-1][0] < ta[0][0]:
                continue
            runs = _contact_runs(ta, tb, aspect, p, p.ov_thr_vp if pair_vp else p.ov_thr_vv)
            for run in runs:
                ev = score_pair(ta, tb, run, aspect, p, scene)
                if ev is None:
                    continue
                if crop_check is not None and ev["score"] >= p.thr:
                    ok = crop_check(ev["t"], next(x for x in ta if abs(x[0] - ev["t"]) < 1e-6)[1],
                                    min(tb, key=lambda x: abs(x[0] - ev["t"]))[1])
                    if ok is False:
                        ev["reasons"]["clip_veto"] = True
                        ev["score"] = round(ev["score"] * 0.5, 3)
                ev.update(tids=(ia, ib), pair="vp" if pair_vp else "vv", t0=run[0], t1=run[-1])
                events.append(ev)
    events.sort(key=lambda e: -e["score"])
    return events if return_all else [e for e in events if e["score"] >= p.thr]


def merge_events(events: list[dict], gap: float = 3.0, pad: float = 1.5) -> list[dict]:
    """Merge nearby pair events into incident intervals [start,end,score]."""
    out = []
    for e in sorted(events, key=lambda e: e["t0"]):
        s, en = e["t0"] - pad, e["t1"] + pad
        if out and s - out[-1]["end"] <= gap:
            out[-1]["end"] = max(out[-1]["end"], en)
            out[-1]["score"] = max(out[-1]["score"], e["score"])
        else:
            out.append(dict(start=max(0.0, s), end=en, score=e["score"], reasons=e.get("reasons", {})))
    return out


def legacy_flag(tracks: dict[int, Timeline], aspect: float = 16 / 9, min_frames: int = 4) -> list[dict]:
    """The OLD rule (data_lake before this module): overlap_ratio thresholds (vv 0.08, vp 0.06) sustained for
    >= 4 sampled frames and a vehicle whose centre moved > 0.5 widths since the run started. No kinematic
    confirmation, no edge/tiny filtering, no approach test. Kept for A/B evals."""
    ids = [i for i, tl in tracks.items() if tl]
    events = []
    for ai in range(len(ids)):
        for bi in range(ai + 1, len(ids)):
            ta, tb = sorted(tracks[ids[ai]], key=lambda x: x[0]), sorted(tracks[ids[bi]], key=lambda x: x[0])
            ib = {round(t, 3): (b, c) for t, b, c in tb}
            n, last, c1, c2, run0 = 0, None, None, None, None
            for t, ba, ca in ta:
                e = ib.get(round(t, 3))
                if e is None:
                    continue
                bb, cb = e
                va, vb = ca in VEHICLES, cb in VEHICLES
                ov = inter_over_min(ba, bb)
                if not ((va and vb and ov > 0.08) or ((va and cb == "person") or (vb and ca == "person")) and ov > 0.06):
                    continue
                cA, cB = _centre(ba, aspect), _centre(bb, aspect)
                if last is None or t - last >= 1.5:
                    n, c1, c2, run0 = 0, cA, cB, t
                n += 1
                last = t
                m1 = math.hypot(cA[0] - c1[0], cA[1] - c1[1]) / _width(ba, aspect)
                m2 = math.hypot(cB[0] - c2[0], cB[1] - c2[1]) / _width(bb, aspect)
                if n >= min_frames and ((va and m1 > 0.5) or (vb and m2 > 0.5)):
                    events.append(dict(t0=run0, t1=t, score=1.0, tids=(ids[ai], ids[bi]), reasons={"legacy": True}))
                    break
    return events


def tracks_from_tracklets(tracklets: dict) -> tuple[dict, float]:
    """Lake tracklets (pixel `timeline`, `frame_size`, `class_votes`) -> normalised timelines + aspect."""
    out, aspect = {}, 16 / 9
    for tid, t in tracklets.items():
        tlp = t.get("timeline") or []
        w, h = t.get("frame_size") or (0, 0)
        if len(tlp) < 2 or not w or not h:
            continue
        votes = t.get("class_votes") or {t.get("class_name", "")}
        cls = max(votes, key=votes.get) if isinstance(votes, dict) else t.get("class_name", "")
        out[tid] = [(float(ts), (b[0] / w, b[1] / h, b[2] / w, b[3] / h), cls) for ts, b in tlp]
        aspect = w / h
    return out, aspect


def apply_to_tracklets(tracklets: dict, params: CollisionParams | None = None, crop_check=None) -> list[dict]:
    """Tag tracklets of flagged pairs with event_tag='vehicle_collision' (+ collision_score/reasons). Returns events."""
    tracks, aspect = tracks_from_tracklets(tracklets)
    if len(tracks) < 2:
        return []
    events = detect_collisions(tracks, aspect, params, crop_check=crop_check)
    for e in events:
        for tid in e["tids"]:
            tracklets[tid]["event_tag"] = "vehicle_collision"
            tracklets[tid]["collision_score"] = max(float(e["score"]), float(tracklets[tid].get("collision_score", 0.0)))
            tracklets[tid]["collision_reasons"] = e["reasons"]
    return events
