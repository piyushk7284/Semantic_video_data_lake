"""Person-safety rules: fall (6), collapse / person-down (10), PPE compliance (41), forklift-person risk (43).

All rules read CACHED observations only (coco tracks, yolov8n-pose tracks, ppe_yolov8n boxes, and for 43 the
optional `forklift` pass); they never decode video. Every candidate carries `box` (the person involved) and
`meta.bbox_timeline` ([{start_ts,end_ts,bbox,label,track_id}], same shape as alerts.boxes) plus a reason string.

Scenario 7 (heart attack / abnormal motion) is NOT implemented: only its observable part, a person who goes down
and stays down, is covered by 10. Rule for 42 (unsafe worker) stays in candidates.rule_proximity.
"""
from __future__ import annotations

import math
from collections import defaultdict

from . import candidates as C
from .observations import MODEL_SPECS, Det
from .schema import Candidate

# 43 needs a forklift detector; COCO has no 'forklift' class. keremberke/yolov8n-forklift-detection (classes: forklift, person).
# Registered here (not in ALL_PASSES) so the extra pass only runs when scenario 43 is evaluated, never in generic ingest.
MODEL_SPECS.setdefault("forklift", dict(weights="forklift_yolov8n.pt", track=True, conf=0.40))


# ───────────────────────── shared helpers ─────────────────────────

def _timeline(rows: list[tuple[float, Det, str]], dt: float = 0.5) -> list[dict]:
    """rows: (t, det, label) -> bbox_timeline entries; each box is held until the next sample of its own track."""
    out = []
    by = defaultdict(list)
    for t, d, lab in rows:
        by[(lab, d.tid)].append((t, d))
    for (lab, tid), lst in by.items():
        lst.sort(key=lambda x: x[0])
        for i, (t, d) in enumerate(lst):
            end = lst[i + 1][0] - dt / 2 if i + 1 < len(lst) else t + dt / 2
            out.append({"start_ts": round(max(0.0, t - dt / 2), 2), "end_ts": round(max(end, t), 2),
                        "bbox": [round(float(v), 4) for v in d.box], "label": lab, "track_id": int(tid)})
    return sorted(out, key=lambda e: (e["start_ts"], e["label"]))


def _stamp(c: Candidate, rows, dt: float = 0.5) -> Candidate:
    c.meta["bbox_timeline"] = _timeline(rows, dt)
    c.meta["bbox_source"] = "rule"
    return c


def _step(obs) -> float:
    ts = sorted(obs.times)
    if len(ts) > 2:
        d = sorted(b - a for a, b in zip(ts, ts[1:]))
        return d[len(d) // 2]
    return 1.0 / max(obs.sample_fps, 0.1)


# ───────────────────────── 6 fall / 10 collapse ─────────────────────────

def posture(d: Det) -> str | None:
    """'lying' | 'upright' | None. A clearly horizontal box (w/h >= 1.2) is lying even when the pose torso angle is
    only 45 deg (a person lying on their side/front is often keypoint-noisy); otherwise defer to candidates.posture."""
    r = d.w / max(d.h, 1e-6)
    if d.box[0] <= 0.01 or d.box[2] >= 0.99 or d.box[1] <= 0.01:
        return None   # clipped by the left/right/top frame edge (person entering/leaving): aspect/pose are meaningless.
        # The BOTTOM edge is allowed: a person lying or standing close to the camera has their feet/body cut by it and is still readable.
    if r >= 1.2:
        return "lying"
    if r >= 0.7 and d.kpts is None:
        return None
    return C.posture(d)


def _iou(a: Det, b: Det) -> float:
    ix = max(0.0, min(a.box[2], b.box[2]) - max(a.box[0], b.box[0]))
    iy = max(0.0, min(a.box[3], b.box[3]) - max(a.box[1], b.box[1]))
    i = ix * iy
    return i / max(a.w * a.h + b.w * b.h - i, 1e-9)


def _fused_persons(obs, min_h=0.08) -> list[Det]:
    """Pose persons (with keypoints) plus COCO persons the pose model missed in the same frame (IoU < 0.3):
    a person lying on the floor is often only found by one of the two models."""
    pose = [d for d in obs.dets.get("pose", []) if d.cls == "person" and d.h >= min_h]
    coco = [d for d in obs.dets.get("coco", []) if d.cls == "person" and d.h >= min_h]
    by_t = defaultdict(list)
    for d in pose:
        by_t[d.t].append(d)
    extra = [d for d in coco if all(_iou(d, q) < 0.3 for q in by_t.get(d.t, []))]
    return pose + extra


def _states(tr: list[Det], collapse_ratio: float) -> list[str | None]:
    """Per-sample state. 'lying' also when the box height collapsed to <= collapse_ratio of the recent upright height
    with the feet not receding (a person facing/away from the camera lying down keeps a vertical pose torso)."""
    out, ref = [], None   # ref: (t, h, y2) of the tallest recent upright sample
    for d in tr:
        s = posture(d)
        if s == "upright":
            if ref is None or d.t - ref[0] > 5.0 or d.h >= ref[1] * 0.9:
                ref = (d.t, d.h, d.box[3])
            else:
                ref = (d.t, ref[1], ref[2])
        elif s != "lying" and ref is not None and d.t - ref[0] <= 4.0 and d.h <= collapse_ratio * ref[1] and d.box[3] >= ref[2] - 0.04:
            s = "lying"
        out.append(s)
    return out


def rule_fall(obs, cfg, sid):
    """Fall (6): upright -> lying FAST (<= fall_window s, vertical drop >= min_drop body-heights/s), then stays down
    >= min_lying s with little movement. Collapse (10) is the strict variant: abrupt (<=2 s), faster drop, down >= 4 s
    and NO recovery (person does not get up again within 3 s after that). Slow, deliberate lying down (bed, sofa,
    floor exercise) fails the speed gate; bending/crouching fails the lying-posture / duration gates. Pose torso
    angle + box aspect + box-height collapse define 'lying'; person tracks are re-linked across detection gaps (<= 6 s)
    because YOLO often drops a person lying on the floor. A recording that ends while the person is still down is
    accepted with >= 1 s of stillness and flagged meta.truncated_by_clip_end. Candidates report the person's box and a
    bbox_timeline over [last upright .. end of stillness]; 6 and 10 share meta.event_group (show one alert per group)."""
    strict = sid in (10, 7)
    win = cfg.get("fall_window", 2.0 if strict else 4.0)
    min_lying = cfg.get("min_lying", 4.0 if strict else 2.0)
    min_drop = cfg.get("min_drop", 0.5 if strict else 0.25)        # body-heights per second (scale-free)
    still_bh = cfg.get("still_body_heights", 0.9)                  # max centre travel while down, in body heights
    dt = _step(obs)
    dets = _fused_persons(obs, cfg.get("min_h", 0.08))
    out = []
    for tid, tr in C.relink(dets, 0.2, cfg.get("relink_gap", 6.0)).items():
        st = list(zip(tr, _states(tr, cfg.get("collapse_ratio", 0.45))))
        for i, (d, s) in enumerate(st):
            if s != "lying":
                continue
            ups = [x for x, ss in st[:i] if ss == "upright" and 0 < d.t - x.t <= win]
            if not ups:
                continue
            up = ups[-1]
            if i > 0 and st[i - 1][1] == "lying":
                continue                       # only the first lying sample of a run is an onset
            # peak vertical speed (body-heights/s) between consecutive samples of the upright->lying transition; the time
            # step is capped so a detection gap (YOLO loses the falling person) does not dilute the speed
            seq = [up] + [x for x, _ in st if up.t < x.t <= d.t]
            drop = max(max(b.cy - a.cy, b.box[1] - a.box[1], 0.0) / max(up.h, 1e-3) / min(max(b.t - a.t, dt), 1.5)
                       for a, b in zip(seq, seq[1:]))
            after = [(x, ss) for x, ss in st[i:] if x.t - d.t <= min_lying + 0.5]
            nxt = st[i + len(after)] if i + len(after) < len(st) else None
            if nxt is not None and nxt[1] != "upright" and nxt[0].t - after[-1][0].t > 1.0:
                after.append(nxt)             # detection gap while down, still down when re-detected
            span = after[-1][0].t - d.t
            truncated = (span < min_lying - 0.5 and obs.duration - after[-1][0].t <= 1.0
                         and span >= cfg.get("min_lying_truncated", 3.0 if strict else 0.0))
            if (span < min_lying - 0.5 and not truncated) or drop < min_drop:
                continue
            if sum(ss != "upright" for _, ss in after) / len(after) < 0.8:
                continue
            travel = max(math.hypot(x.cx - d.cx, x.cy - d.cy) for x, _ in after) / max(up.h, 1e-3)
            if travel > still_bh:
                continue
            recovered = next((x for x, ss in st[i:] if ss == "upright" and x.t - d.t > min_lying), None)
            if strict and recovered is not None and recovered.t - d.t <= min_lying + 3.0:
                continue                       # got up again: a fall, not a collapse
            # event start = when the box top began to descend (not the last 'upright' sample, which can be late: the
            # transition passes through unreadable postures), so the candidate window covers the fall itself
            win_tr = [x for x, _ in st if d.t - win <= x.t <= d.t]
            top0 = min(x.box[1] for x in win_tr) if win_tr else up.box[1]
            t_on = next((x.t for x in reversed(win_tr) if x.box[1] <= top0 + 0.1 * max(up.h, 1e-3)), up.t)
            t_on = min(t_on, up.t)
            seg = [x for x, _ in st if t_on <= x.t <= after[-1][0].t]
            kind = "collapse" if sid == 10 else "fall"
            c = C._mk(sid, obs, t_on, after[-1][0].t, 0.55 + min(0.3, drop / 4),
                      f"{kind}: upright->lying in {d.t - up.t:.1f}s (drop {drop:.2f} body-heights/s), "
                      f"then down and still for {span:.1f}s" + (" (clip ends while down)" if truncated else ""),
                      ev=sorted({round(d.t, 2), round((d.t + after[-1][0].t) / 2, 2), round(after[-1][0].t, 2)}), box=C._union_box(seg, 0.03), tids=[tid],
                      posture_source="pose" if d.kpts else "bbox", drop_bh_per_s=round(drop, 2), down_s=round(span, 1),
                      recovered=bool(recovered), truncated_by_clip_end=truncated, event_group=f"person_down@{round(d.t)}")
            out.append(_stamp(c, [(x.t, x, "person") for x in seg], dt))
            break
    return C._dedupe(out)


# ───────────────────────── 41 PPE ─────────────────────────

def _inside(item: Det, p: Det, y0: float, y1: float, pad=0.15) -> bool:
    """item centre inside the person's x range and y band (fractions of person height from the top)."""
    px0, px1 = p.box[0] - pad * p.w, p.box[2] + pad * p.w
    return px0 <= item.cx <= px1 and p.box[1] + y0 * p.h <= item.cy <= p.box[1] + y1 * p.h


def ppe_context(obs, cfg=None) -> set[str]:
    """PPE items that are evidently MANDATORY in this scene: seen with conf >= 0.5 in >= `ctx_samples` samples on
    >= 2 distinct seconds. cfg['ppe_required']=['helmet','vest'] (camera configured as a PPE zone) overrides.
    Without context a missing item is not an offence (classrooms, shops, streets never alert)."""
    cfg = cfg or {}
    if cfg.get("ppe_required"):
        return {r.lower() for r in cfg["ppe_required"]}
    seen = defaultdict(set)
    for d in obs.dets.get("ppe", []):
        if d.conf >= cfg.get("ctx_conf", 0.5) and d.cls.lower() in ("helmet", "vest"):
            seen[d.cls.lower()].add(round(d.t))
    return {k for k, v in seen.items() if len(v) >= cfg.get("ctx_samples", 3)}


def ppe_stats(obs, cfg=None) -> dict[int, dict]:
    """Per person track: samples where the head/torso is assessable, helmet and vest presence (PPE boxes are
    accepted from +-`ppe_dilate` s around the sample so single-frame detector flicker does not count as 'missing')."""
    cfg = cfg or {}
    conf = cfg.get("ppe_conf", 0.30)
    dil = cfg.get("ppe_dilate", 0.8)
    min_px = cfg.get("min_person_px", 90)            # person height in px at the 640 detector scale: smaller = unassessable
    H640 = min(640.0, 640.0 * obs.size[1] / max(obs.size)) if obs.size[0] else 360.0
    items = sorted((d for d in obs.dets.get("ppe", []) if d.conf >= conf), key=lambda d: d.t)
    res = {}
    for tid, tr in obs.tracks("coco", {"person"}).items():
        rows = []
        for p in tr:
            if p.h * H640 < min_px or p.w / max(p.h, 1e-6) > 0.9:     # too small / lying or crouched: head not assessable
                continue
            its = [i for i in items if abs(i.t - p.t) <= dil]
            rows.append((p, any(i.cls.lower() == "helmet" and _inside(i, p, -0.08, 0.45) for i in its),
                         any(i.cls.lower() == "vest" and _inside(i, p, 0.10, 0.85) for i in its)))
        if rows:
            res[tid] = dict(rows=rows, n=len(rows), helmet=sum(r[1] for r in rows) / len(rows), vest=sum(r[2] for r in rows) / len(rows))
    return res


def rule_ppe(obs, cfg, sid):
    """41: a tracked, large-enough person seen for >= min_samples samples whose helmet and/or vest presence ratio stays
    <= miss_ratio, for an item that is mandatory in this scene (ppe_context: others visibly wear it, or the camera is
    configured with cfg['ppe_required']). Zones: cfg['ppe_roi'] polygon (person foot point inside); default whole frame.
    One candidate per person track (per-track dedupe). The detector only reports PPE it SEES, so 'missing' means
    'not detected' (small heads, occlusion, weak weights): hence the size gate, the temporal dilation and the CLIP verifier."""
    need = [r.lower() for r in cfg.get("required", ["helmet", "vest"])]
    ctx = ppe_context(obs, cfg)
    need = [n for n in need if n in ctx]
    if not need:
        return []
    min_samples = cfg.get("min_samples", 4)
    miss_ratio = cfg.get("miss_ratio", 0.15)
    poly = C._poly(cfg, "ppe_roi") if cfg.get("ppe_roi") else None
    dt = _step(obs)
    out = []
    for tid, s in ppe_stats(obs, cfg).items():
        rows = s["rows"]
        if poly:
            rows = [r for r in rows if C._in_poly(poly, r[0].cx, r[0].box[3])]
        if len(rows) < min_samples:
            continue
        ratio = {"helmet": sum(r[1] for r in rows) / len(rows), "vest": sum(r[2] for r in rows) / len(rows)}
        bad = [n for n in need if ratio[n] <= miss_ratio]
        if not bad:
            continue
        ps = [r[0] for r in rows]
        c = C._mk(sid, obs, ps[0].t, ps[-1].t, 0.5 + 0.1 * len(bad) + min(0.2, len(rows) / 100),
                  f"person {tid}: no {' / '.join(bad)} detected in {len(rows)} samples "
                  f"({', '.join(f'{n} present {ratio[n]:.0%}' for n in bad)}); mandatory here: {'/'.join(sorted(ctx))}",
                  ev=[ps[0].t, ps[len(ps) // 2].t, ps[-1].t], box=C._best_box(ps), tids=[tid], missing=bad,
                  helmet_ratio=round(ratio["helmet"], 2), vest_ratio=round(ratio["vest"], 2))
        out.append(_stamp(c, [(p.t, p, "person (no PPE: " + "/".join(bad) + ")") for p in ps], dt))
    return out


# ───────────────────────── 43 forklift / machine - person risk ─────────────────────────

def _vehicles(obs):
    """Forklift tracks from the specialist detector; falls back to COCO 'truck' (proxy, flagged in meta)."""
    fk = [d for d in obs.dets.get("forklift", []) if d.cls.lower() == "forklift"]
    if fk:
        return fk, "forklift_detector"
    return [d for d in obs.dets.get("coco", []) if d.cls == "truck"], "coco_truck_proxy"


def _speed_vec(prev: Det, cur: Det):
    dt = max(cur.t - prev.t, 1e-3)
    return (cur.cx - prev.cx) / dt, (cur.box[3] - prev.box[3]) / dt


def _gap_norm(person: Det, v: Det) -> float:
    """Distance from the person's FOOT point to the forklift footprint (bottom 40% of its box), in forklift lengths.
    Scale-aware: the forklift's own size (long side) is the unit, so the danger zone grows with image scale."""
    L = max(v.w, v.h * 0.8, 1e-3)
    fx, fy = person.cx, person.box[3]
    x0, x1, y0, y1 = v.box[0], v.box[2], v.box[1] + 0.6 * v.h, v.box[3]
    dx = max(x0 - fx, 0, fx - x1)
    dy = max(y0 - fy, 0, fy - y1)
    return math.hypot(dx, dy) / L


def rule_forklift(obs, cfg, sid):
    """43: person inside a forklift's danger zone while the forklift is moving and the gap is closing.
    danger zone = within `zone_len` forklift-lengths (default 0.8; 1.2 in the travel direction) of its footprint.
    Requires the forklift to be MOVING (>= min_speed lengths/s over the last samples, so parked forklifts do not alert)
    and either the forklift heading towards the person (cos >= 0.3) or the gap shrinking, for >= min_persist s.
    Without the `forklift` pass we fall back to COCO 'truck' (weak proxy; meta.vehicle_source says which)."""
    zone = cfg.get("zone_len", 0.8)
    zone_fwd = cfg.get("zone_len_fwd", 1.2)
    min_speed = cfg.get("min_speed", 0.12)
    persist = cfg.get("min_persist", 1.5)
    veh, src = _vehicles(obs)
    if not veh:
        return []
    vtracks = defaultdict(list)
    for d in veh:
        vtracks[d.tid].append(d)
    pf = obs.per_frame("coco", {"person"})
    dt = _step(obs)
    out = []
    for vid, vt in vtracks.items():
        vt.sort(key=lambda d: d.t)
        if len(vt) < 3:
            continue
        hits = []
        last_gap: dict = {}
        for k in range(2, len(vt)):
            v, v0 = vt[k], vt[k - 2]
            if v.t - v0.t > 3 * dt + 0.1:
                continue
            L = max(v.w, v.h * 0.8, 1e-3)
            vx, vy = _speed_vec(v0, v)
            spd = math.hypot(vx, vy) / L
            if spd < min_speed:
                continue
            for p in pf.get(v.t, []):
                if p.h < 0.04 or _iou_fk(p, v) > 0.6:      # tiny false people / the driver inside the forklift
                    continue
                g = _gap_norm(p, v)
                fwd = (vx * (p.cx - v.cx) + vy * (p.box[3] - v.cy)) / (math.hypot(vx, vy) * max(math.hypot(p.cx - v.cx, p.box[3] - v.cy), 1e-6) + 1e-9)
                lim = zone_fwd if fwd >= 0.3 else zone
                prev = last_gap.get(p.tid)
                closing = prev is not None and g < prev - 0.02
                last_gap[p.tid] = g
                if g <= lim and (fwd >= 0.3 or closing):
                    hits.append((v.t, p, v, g, spd, fwd))
        # group by person track, require persistence
        by = defaultdict(list)
        for h in hits:
            by[h[1].tid].append(h)
        for ptid, hs in by.items():
            for a, b in C.runs([h[0] for h in hs], [True] * len(hs), 2.0):
                seg = [h for h in hs if a <= h[0] <= b]
                if b - a < persist - 1e-6 and len(seg) < 3:
                    continue
                best = min(seg, key=lambda h: h[3])
                rows = [(h[0], h[1], "person at risk") for h in seg] + [(h[0], h[2], "forklift") for h in seg]
                c = C._mk(sid, obs, a, b, 0.55 + min(0.3, (zone - best[3]) / 2), 
                          f"person within {best[3]:.2f} forklift-lengths of a moving forklift "
                          f"({best[4]:.2f} L/s, heading {'towards' if best[5] >= 0.3 else 'near'} the person)",
                          ev=[a, best[0], b], box=C._union_box([best[1], best[2]], 0.04), tids=[ptid], vehicle_source=src,
                          min_gap_lengths=round(best[3], 2), forklift_track=vid)
                out.append(_stamp(c, rows, dt))
    return C._dedupe(out)


def _iou_fk(p: Det, v: Det) -> float:
    ix = max(0.0, min(p.box[2], v.box[2]) - max(p.box[0], v.box[0]))
    iy = max(0.0, min(p.box[3], v.box[3]) - max(p.box[1], v.box[1]))
    inter = ix * iy
    return inter / max(p.w * p.h, 1e-9)    # fraction of the PERSON covered by the forklift box
