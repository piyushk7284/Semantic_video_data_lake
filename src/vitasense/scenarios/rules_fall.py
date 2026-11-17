"""Fall (6) v2: multi-cue temporal rule over cached pose/COCO observations (no video decode).

Literature (pose-based fall detection: height ratio / torso angle / head-hip velocity / lying persistence, fused rather than
any single cue; static "person is lying" is NOT a fall, the upright->lying TRANSITION plus stillness is) is implemented as
four cues per person track, fused into one score:

  velocity   peak downward speed of the box top / centre, in body heights per second (scale free)
  posture    upright -> lying transition inside a short window (torso angle + box aspect + height collapse)
  lying      time spent down after ground contact and how still the person stays (travel in body heights)
  context    lying on a bed/sofa (COCO bed/couch box covers the lying box) with a slow descent = lying down, not a fall

Candidates are emitted for score >= `min_score` and the pure `fall_score` function is unit-tested. The event interval is the
fall itself [descent onset, ground contact + `tail_s`] (datasets label the fall, not the whole time spent lying); the person box
timeline still covers the whole stillness so the UI shows the lying person. Recording ends while down are accepted (truncated).
"""
from __future__ import annotations

import math

from . import candidates as C
from .observations import Det
from .rules_person import _fused_persons, _stamp, _step, posture

FURNITURE = {"bed", "couch", "sofa"}


def fall_score(speed: float, down_s: float, travel_bh: float, on_furniture: bool, transition_s: float,
               min_speed: float = 0.25) -> float:
    """Fuse the cues into 0..1. Hard rejects (-> 0): too slow, or slow lying down on furniture."""
    if speed < min_speed:
        return 0.0
    if on_furniture and speed < 1.0:
        return 0.0                     # bed / sofa lying down: slow descent onto furniture
    s_v = min(1.0, speed / 1.2)
    s_l = min(1.0, down_s / 3.0)
    s_s = max(0.0, 1.0 - travel_bh / 0.9)
    s_t = 1.0 if transition_s <= 1.5 else max(0.3, 1.0 - (transition_s - 1.5) / 3.0)
    sc = 0.4 * s_v + 0.25 * s_l + 0.15 * s_s + 0.2 * s_t
    return round(sc * (0.7 if on_furniture else 1.0), 3)


def _clipped(d: Det) -> bool:
    return d.box[0] <= 0.01 or d.box[2] >= 0.99 or d.box[1] <= 0.01


def person_state(d: Det, ref) -> str | None:
    """'lying' | 'upright' | None for one sample, given ref=(t, h, y2, top) of the recent upright reference (or None).
    Cues: pose torso angle / box aspect (rules_person.posture), plus BOX-HEIGHT COLLAPSE vs the person's own recent upright
    height with the feet not receding (a person falling towards/away from the camera, or onto their side facing it, keeps a
    vertical torso and a narrow box, so aspect/angle alone misses most real falls). A box clipped by the left/right/top frame
    edge is only trusted when it is clearly tall and narrow (upright)."""
    r = d.w / max(d.h, 1e-6)
    if _clipped(d):
        return "upright" if (r <= 0.5 and d.h >= 0.3) else None
    s = posture(d)
    if s == "lying":
        return s
    if ref is not None:
        hr = d.h / max(ref[1], 1e-6)
        stays = d.box[3] >= ref[2] - 0.15 * ref[1] and d.box[1] - ref[3] >= 0.25 * ref[1]   # top dropped, feet not receding
        if stays and (hr <= 0.55 or (hr <= 0.75 and r >= 0.55)):
            return "lying"
    return s


def _states(tr: list[Det], ref_max_age: float = 8.0) -> list[str | None]:
    """Per-sample states with a running upright reference ref=(t, h, y2, top). An 'upright' sample whose box height collapsed
    (< 0.75 of ref) AND whose top dropped is a transition frame (None), never upright reference material; the same shrink
    with the top NOT dropping is a person walking away (scale change): the reference is re-based."""
    out, ref = [], None
    for d in tr:
        live = ref if (ref and d.t - ref[0] <= ref_max_age) else None
        s = person_state(d, live)
        if s == "upright" and d.h >= 0.08:
            if live is not None and d.h / live[1] < 0.75:
                if (d.box[1] - live[3]) >= 0.25 * live[1]:
                    s = None
                else:
                    ref = (d.t, d.h, d.box[3], d.box[1])
            elif live is None or d.h / live[1] >= 0.9:
                ref = (d.t, d.h, d.box[3], d.box[1])
            else:
                ref = (d.t, live[1], live[2], live[3])
        out.append(s)
    return out


def _cut_between(obs, t0: float, t1: float, cfg) -> bool:
    """A hard scene cut (movie/news footage, camera switch) between two samples fakes a 'fall' (the box jumps): the mean
    absolute frame difference of that step is an outlier. Never triggers on a normal fall (<< cut level)."""
    if not obs.times or not obs.motion:
        return False
    import numpy as np
    m = np.asarray(obs.motion, float)
    base = max(float(np.median(m)), 1.0)
    thr = max(cfg.get("cut_abs", 40.0), cfg.get("cut_rel", 8.0) * base)
    return any(t0 <= t <= t1 and v >= thr for t, v in zip(obs.times, m))


def _on_furniture(obs, d, ups_t: float) -> bool:
    """Lying box mostly inside a bed/couch box seen within +-2 s (furniture boxes flicker; tallest-overlap wins)."""
    best = 0.0
    for f in obs.dets.get("coco", []):
        if f.cls not in FURNITURE or abs(f.t - d.t) > 2.0:
            continue
        ix = max(0.0, min(d.box[2], f.box[2]) - max(d.box[0], f.box[0]))
        iy = max(0.0, min(d.box[3], f.box[3]) - max(d.box[1], f.box[1]))
        best = max(best, ix * iy / max(d.w * d.h, 1e-9))
    return best >= 0.5


def rule_fall_v2(obs, cfg, sid):
    win = cfg.get("fall_window", 6.5)
    min_lying = cfg.get("min_lying", 1.5)
    still_bh = cfg.get("still_body_heights", 1.0)
    tail = cfg.get("tail_s", 1.0)
    min_score = cfg.get("min_score", 0.45)
    dt = _step(obs)
    out = []
    for tid, tr in C.relink(_fused_persons(obs, cfg.get("min_h", 0.08)), 0.2, cfg.get("relink_gap", 6.0)).items():
        st = list(zip(tr, _states(tr)))
        best = None
        for i, (d, s) in enumerate(st):
            if s != "lying" or (i > 0 and st[i - 1][1] == "lying"):
                continue
            ups = [x for x, ss in st[:i] if ss == "upright" and 0 < d.t - x.t <= win]
            if not ups:
                continue
            up = ups[-1]
            seq = [up] + [x for x, _ in st if up.t < x.t <= d.t]
            sp_steps = [(max(b.cy - a.cy, b.box[1] - a.box[1], 0.0) / max(up.h, 1e-3) / min(max(b.t - a.t, dt), 1.5), b.t)
                        for a, b in zip(seq, seq[1:])]
            speed, t_peak = max(sp_steps)
            n_up = sum(1 for x, ss in st[:i] if ss == "upright" and x.t >= d.t - win - 1.0)
            jump = max((math.hypot(b.cx - a.cx, b.cy - a.cy) / max(up.h, 1e-3) for a, b in zip(seq, seq[1:]) if b.t - a.t <= 0.5), default=0.0)
            if jump > cfg.get("step_jump_bh", 1.0):
                continue                  # centre teleports: tracker identity swap between two people, not one body moving
            if n_up < cfg.get("min_upright_samples", 3) or _cut_between(obs, up.t - 0.5, d.t, cfg):
                continue
            after = [(x, ss) for x, ss in st[i:] if x.t - d.t <= 4.0]
            while len(after) > 1 and after[-1][1] == "upright":
                after.pop()
            if sum(ss != "upright" for _, ss in after) / len(after) < 0.7:
                continue
            down_s = after[-1][0].t - d.t
            truncated = obs.duration - after[-1][0].t <= 1.0 and down_s < min_lying
            if down_s < min_lying and not truncated:
                continue
            travel = max(math.hypot(x.cx - d.cx, x.cy - d.cy) for x, _ in after) / max(up.h, 1e-3)
            if travel > still_bh:
                continue
            furn = _on_furniture(obs, d, up.t)
            sc = fall_score(speed, down_s if not truncated else max(down_s, 1.0), travel, furn, d.t - up.t, cfg.get("min_drop", 0.25))
            if sc < min_score or (best and best[0] >= sc):
                continue
            best = (sc, i, d, up, after, speed, down_s, travel, furn, truncated, t_peak)
        if not best:
            continue
        sc, i, d, up, after, speed, down_s, travel, furn, truncated, t_peak = best
        t_on = max(0.0, min(t_peak, d.t) - cfg.get("lead_s", 2.5))
        t_end = min(after[-1][0].t, max(d.t, t_peak) + tail)
        seg = [x for x, _ in st if t_on <= x.t <= after[-1][0].t]
        c = C._mk(sid, obs, t_on, max(t_end, d.t), sc,
                  f"fall: upright->lying in {d.t - up.t:.1f}s (peak {speed:.2f} body-heights/s), down and still {down_s:.1f}s"
                  + (" (clip ends while down)" if truncated else "") + (" [on furniture]" if furn else ""),
                  ev=sorted({round(min(d.t + 0.5, after[-1][0].t), 2), round((d.t + after[-1][0].t) / 2, 2), round(after[-1][0].t, 2)}),   # lying-phase frames: what the verifier prompts describe
                  
                  box=C._union_box(seg, 0.03), tids=[tid], posture_source="pose" if d.kpts else "bbox",
                  drop_bh_per_s=round(speed, 2), down_s=round(down_s, 1), travel_bh=round(travel, 2),
                  on_furniture=furn, truncated_by_clip_end=truncated, event_group=f"person_down@{round(d.t)}")
        out.append(_stamp(c, [(x.t, x, "person") for x in seg], dt))
    return C._dedupe(out)
