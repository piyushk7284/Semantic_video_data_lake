"""Security-event FLAG logic (pure functions over cached observations; no models imported here).

Two things live here:

1. `weapon_flags` - confidence-tiered 'possible weapon' FLAG with temporal voting and hand/person context.
   It is a FLAG, never a validated alert: tier names are `possible` (low confidence) and `probable` (more votes,
   hand context). Every flag carries meta['flag_only']=True and a plain label. Rationale (see docs/SCENARIOS.md):
     * a small gun/knife is a few tens of pixels in CCTV; a single-frame detection is mostly a phone/tool/shadow, so a
       lone hit is never enough for `probable`, and a lone hit without a person holding it is dropped;
     * votes are counted per distinct sample time inside a sliding window (temporal voting) not per box;
     * context: a weapon box must sit in the hand zone of a detected person (inside the padded person box, smaller than
       a hand-sized fraction of it), otherwise the hit is a 'floating' detection and is down-weighted.
2. `rule_dwell` - track-based dwell/loitering in BODY-HEIGHT units (perspective independent: a person who stays within
   ~2 body heights for >= dwell seconds), with the existing seated/workstation exclusions, optional dwell zones and a
   shorter requirement at night (time-of-day).
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .observations import Det

WEAPON_FLAG_LABEL = {"possible": "POSSIBLE WEAPON (low confidence, unverified flag)",
                     "probable": "PROBABLE WEAPON (flag, not a validated alert)"}
DEFAULTS = dict(vote_conf=0.40, window=3.0, min_possible_votes=2, min_probable_votes=3, probable_conf=0.55,
                single_conf=0.65, hand_pad=0.15, max_rel_area=0.35, ctx_frac_probable=0.5, gap=2.0)


def _in_hand_zone(w: Det, persons: list[Det], pad: float, max_rel_area: float):
    """True when the weapon box centre is inside a padded person box, smaller than max_rel_area of it, and not at the very
    top (head) of the box. Returns the person (or None)."""
    wa = w.w * w.h
    for p in persons:
        pw, ph = p.w, p.h
        if pw <= 0 or ph <= 0:
            continue
        if wa > max_rel_area * pw * ph:
            continue
        if p.box[0] - pad * pw <= w.cx <= p.box[2] + pad * pw and p.box[1] + 0.12 * ph <= w.cy <= p.box[3] + 0.05 * ph:
            return p
    return None


def weapon_flags(weapon: list[Det], persons: list[Det], cfg: dict | None = None) -> list[dict]:
    """-> [{tier, start, end, votes, ctx_votes, max_conf, mean_conf, box, why}] (time ordered).
    weapon: specialist 'weapon' detections (any conf >= vote_conf); persons: COCO person detections."""
    c = {**DEFAULTS, **(cfg or {})}
    ps_at: dict[float, list[Det]] = defaultdict(list)
    for p in persons:
        if p.conf >= 0.3:
            ps_at[p.t].append(p)
    hits = sorted([d for d in weapon if d.cls.lower() in ("weapon", "gun", "knife", "pistol") and d.conf >= c["vote_conf"]], key=lambda d: d.t)
    if not hits:
        return []
    ctx = {id(d): _in_hand_zone(d, ps_at.get(d.t, []), c["hand_pad"], c["max_rel_area"]) is not None for d in hits}
    # per sample time: best hit (a time is ONE vote, however many boxes fire)
    by_t: dict[float, Det] = {}
    for d in hits:
        if d.t not in by_t or (ctx[id(d)], d.conf) > (ctx[id(by_t[d.t])], by_t[d.t].conf):
            by_t[d.t] = d
    ts = sorted(by_t)
    # group votes into clusters (gap <= c['gap'])
    clusters, cur = [], [ts[0]]
    for t in ts[1:]:
        if t - cur[-1] <= c["gap"]:
            cur.append(t)
        else:
            clusters.append(cur); cur = [t]
    clusters.append(cur)
    out = []
    for cl in clusters:
        # best sliding window of c['window'] seconds inside the cluster
        best = None
        for i, t0 in enumerate(cl):
            win = [t for t in cl[i:] if t - t0 <= c["window"]]
            ds = [by_t[t] for t in win]
            nctx = sum(ctx[id(d)] for d in ds)
            conf = max(d.conf for d in ds)
            score = (len(win), nctx, conf)
            if best is None or score > best[0]:
                best = (score, win, ds, nctx, conf)
        _, win, ds, nctx, conf = best
        votes = len(win)
        ctx_ok = nctx >= max(1, math.ceil(c["ctx_frac_probable"] * votes))
        tier = None
        if votes >= c["min_probable_votes"] and conf >= c["probable_conf"] and ctx_ok:
            tier = "probable"
        elif votes >= c["min_possible_votes"] and nctx >= 1:
            tier = "possible"
        elif votes >= 1 and conf >= c["single_conf"] and nctx >= 1:
            tier = "possible"      # one strong hit that is in a hand zone: low-confidence flag only
        if tier is None:
            continue
        seg = [d for d in hits if cl[0] <= d.t <= cl[-1]]
        best_d = max(ds, key=lambda d: d.conf)
        out.append(dict(tier=tier, start=cl[0], end=cl[-1], votes=votes, ctx_votes=nctx, max_conf=round(conf, 3),
                        mean_conf=round(float(np.mean([d.conf for d in ds])), 3), box=[round(x, 4) for x in best_d.box],
                        n_hits=len(seg), why=f"{votes} detector votes in {c['window']:.0f}s, {nctx} in a hand zone, max conf {conf:.2f}"))
    return out


# ───────────────────────── dwell / loitering (28) ─────────────────────────

def rule_dwell(obs, cfg, sid):
    """Track-based dwell: one continuously observed upright person stays within `max_extent_bh` BODY HEIGHTS (default 2.5)
    for >= dwell_sec (default 30 s; x night_factor 0.5 when mean luma < night_lum) while still moving a little
    (path >= min_path_bh 0.15 body heights: not frozen/mannequin). Seated/workstation people and exclude_zones are dropped;
    optional `zones` restrict the dwell to polygons."""
    from .candidates import _in_poly, _mk, _union_box, relink
    from .rules_site import _dets, _dt, _merge_fragments, _seated_like, SEAT_OBJ, site_cfg, track_timeline
    cfg = site_cfg(obs, cfg)
    need = float(cfg.get("dwell_sec", cfg.get("loiter_sec", 30.0)))
    night_thr, night_f = cfg.get("night_lum", 100), cfg.get("night_factor", 0.5)
    max_ext, min_path = cfg.get("max_extent_bh", 2.5), cfg.get("min_path_bh", 0.15)
    zones = [np.array(z, np.float32) for z in cfg.get("zones", [])]
    excl = [np.array(z, np.float32) for z in cfg.get("exclude_zones", [])]
    objs_by_t: dict = defaultdict(list)
    for d in _dets(obs, SEAT_OBJ, 0.25):
        objs_by_t[d.t].append(d)
    dt = _dt(obs)
    min_h = cfg.get("min_h", 0.10)
    ptr = {k: [d for d in v if d.conf >= 0.3 and d.h >= min_h] for k, v in obs.tracks("coco", {"person"}).items() if k >= 0}
    for k, v in relink([d for d in obs.dets.get("coco", []) if d.cls == "person" and d.tid < 0 and d.conf >= 0.3 and d.h >= min_h], 0.05, 2.0).items():
        ptr[-1 - k] = v
    out = []
    for tid, tr in _merge_fragments({k: v for k, v in ptr.items() if v}, max_gap=3.0, max_dist=0.05).items():
        if zones:
            tr = [d for d in tr if any(_in_poly(z, d.cx, d.box[3]) for z in zones)]
        tr = [d for d in tr if not any(_in_poly(z, d.cx, d.box[3]) for z in excl)]
        if len(tr) < 5:
            continue
        night = bool(obs.luma and np.mean([_luma(obs, d.t) for d in tr]) < night_thr)
        need_t = need * (night_f if night else 1.0)
        span = tr[-1].t - tr[0].t
        if span < need_t:
            continue
        gaps = [b.t - a.t for a, b in zip(tr, tr[1:])]
        if max(gaps) > cfg.get("max_gap", 6.0) or len(tr) < cfg.get("min_coverage", 0.6) * span / dt:
            continue
        bh = float(np.median([d.h for d in tr]))
        xs, ys = [d.cx for d in tr], [d.box[3] for d in tr]
        ext = max(max(xs) - min(xs), max(ys) - min(ys)) / bh
        path = sum(math.hypot(b.cx - a.cx, b.box[3] - a.box[3]) for a, b in zip(tr, tr[1:])) / bh
        if ext > max_ext or path < min_path or _seated_like(tr, objs_by_t):
            continue
        out.append(_mk(sid, obs, tr[0].t, tr[-1].t, 0.5 + min(0.3, span / 300),
                       f"upright person stayed {span:.0f}s within {ext:.1f} body-heights{' (night)' if night else ''}, path {path:.1f} bh",
                       box=_union_box(tr[::max(1, len(tr) // 8)], 0.02), tids=[tid], extent_bh=round(ext, 2), path_bh=round(path, 2),
                       night=night, bbox_timeline=track_timeline({tid: tr}, "person", dt)))
    return out


def _luma(obs, t):
    if not obs.times:
        return 255.0
    i = int(np.argmin(np.abs(np.asarray(obs.times) - t)))
    return obs.luma[i]


# ───────────────────────── intrusion (26 zone, 19 night) ─────────────────────────

def rule_intrusion(obs, cfg, sid):
    """Virtual-fence intrusion from person tracks.
    26 (zone intrusion): REQUIRES a configured `roi` polygon or `line`: without a zone nothing is a violation, so the rule
        returns [] (the old 'any person counts' fallback fired on every pedestrian). A track must START outside the zone
        (or cross the line) and then dwell inside for >= min_inside_sec (anti-flicker), with >= min_hits detections, mean conf >= 0.4.
    19 (night intruder): the same entry logic when a zone exists; without a zone a person TRACK (>= min_track_sec,
        >= min_hits, mean conf >= 0.4, height >= 0.12 of the frame) in a low-light scene (mean luma < night_lum) is a 'night presence'
        flag with low rule score (time-of-day rule: nobody is expected)."""
    from .candidates import _best_box, _in_poly, _mk, _persons, _poly, _span, _luma_at
    poly, line = _poly(cfg), cfg.get("line")
    night_thr = cfg.get("night_lum", 100)
    min_hits, min_inside = cfg.get("min_hits", 3), cfg.get("min_inside_sec", 1.0)
    out = []
    if sid == 26 and poly is None and not line:
        return out
    for tid, tr in _persons(obs).items():
        tr = [d for d in tr if d.conf >= 0.3 and d.h >= cfg.get("min_h", 0.12)]
        if len(tr) < min_hits or float(np.mean([d.conf for d in tr])) < 0.4:
            continue
        night = bool(np.mean([_luma_at(obs, d.t) for d in tr]) < night_thr)
        if sid == 19 and not night:
            continue
        entered = crossed = False
        if poly is not None:
            flags_ = [_in_poly(poly, d.cx, d.box[3]) for d in tr]
            if flags_[0] is False or not flags_[0]:
                ins = [d for d, f in zip(tr, flags_) if f]
                entered = bool(ins) and _span(ins) >= min_inside
        if line:
            (x1, y1), (x2, y2) = line
            side = [np.sign((x2 - x1) * (d.cy - y1) - (y2 - y1) * (d.cx - x1)) for d in tr]
            crossed = any(a * b < 0 for a, b in zip(side, side[1:]))
        if entered or crossed:
            why, sc = ("entered the zone and stayed" if entered else "crossed the line"), 0.6
        elif sid == 19 and poly is None and not line and _span(tr) >= cfg.get("min_track_sec", 3.0):
            why, sc = "person track in a low-light scene (no zone configured)", 0.35
        else:
            continue
        out.append(_mk(sid, obs, tr[0].t, tr[-1].t, sc + (0.1 if night else 0.0), why, box=_best_box(tr), tids=[tid], night=night,
                       default_roi=poly is None and not line, hits=len(tr)))
    return out


# ───────────────────────── abandoned object (29), owner-leaves logic ─────────────────────────

def rule_abandoned_owner(obs, cfg, sid):
    """Static-object + owner-leaves abandoned-luggage logic (PETS2006 / i-LIDS AVSS style: item stationary and its owner farther
    than `owner_far` (default 3 body heights ~ the 3 m rule) for >= abandon_sec (default 30 s; the PETS2006 rule is 30 s)).
    1. static bag cluster (COCO backpack/handbag/suitcase), fixed camera only (camera_static precomputed or from gray frames);
    2. owner = the person nearest to the bag during its first 4 s (within `owner_near` body heights); if nobody was near when it
       first appeared the object is 'unowned' (still flagged, lower score);
    3. abandoned while no person is within `owner_far` body heights for abandon_sec (any person counts as attending: conservative).
    Dwell is counted from the last time anyone was near, so a person walking past resets it."""
    from .candidates import _mk, _union_box
    from .rules_site import BAGS, _cluster_static, _dets, _dt, camera_is_static, site_cfg, track_timeline
    cfg = site_cfg(obs, cfg)
    static, shift = camera_is_static(obs)
    if static is False and cfg.get("fixed_camera", True):
        return []
    need = cfg.get("abandon_sec", 30.0)
    far_bh, near_bh = cfg.get("owner_far", 3.0), cfg.get("owner_near", 1.5)
    classes = set(cfg.get("classes", BAGS))
    bags = _dets(obs, classes, cfg.get("min_conf", 0.3))
    persons = [p for p in _dets(obs, {"person"}, 0.3) if p.h >= 0.08]
    pf: dict = defaultdict(list)
    for p in persons:
        pf[p.t].append(p)
    dt = _dt(obs)
    out = []
    for c in _cluster_static(bags, tol_frac=0.5, min_tol=0.015, max_gap=cfg.get("max_gap", 10.0), same_class=True):
        n, span = len(c["dets"]), c["t1"] - c["t0"]
        if n < cfg.get("min_dets", 4) or span < need * 0.5:
            continue

        def dist_bh(p, c=c):       # ground-contact distance in that person's body heights
            return math.hypot(p.cx - c["cx"], p.box[3] - (c["cy"] + c["h"] / 2)) / max(p.h, 1e-3)

        ts = sorted({d.t for d in c["dets"]} | {t for t in pf if c["t0"] <= t <= c["t1"]})
        near_first = [(dist_bh(p), p) for t in ts if t <= c["t0"] + 4.0 for p in pf.get(t, [])]
        nearest = min(near_first, key=lambda x: x[0]) if near_first else None
        owner = nearest[1] if nearest and nearest[0] <= near_bh * 2 else None
        # time of last attendance, then the run of unattended time
        last_near, best_run, run_start = c["t0"], 0.0, None
        for t in ts:
            attended = any(dist_bh(p) < far_bh for p in pf.get(t, []))
            if attended:
                last_near, run_start = t, None
            else:
                run_start = last_near if run_start is None else run_start
                best_run = max(best_run, t - run_start)
        if best_run < need:
            continue
        tr = {0: sorted(c["dets"], key=lambda d: d.t)}
        out.append(_mk(sid, obs, c["t1"] - best_run if best_run < span else c["t0"], c["t1"], 0.65 if owner is not None else 0.5,
                       f"{c['cls']} static {span:.0f}s, nobody within {far_bh:.0f} body-heights for {best_run:.0f}s"
                       + (" after its owner left" if owner is not None else " (no owner seen arriving)"),
                       box=_union_box(c["dets"][:6], 0.05), object=c["cls"], unattended_sec=round(best_run, 1),
                       owner_seen=owner is not None, camera_static=static, bbox_timeline=track_timeline(tr, c["cls"], dt, c["t0"], c["t1"])))
    return out


def rule_abandoned_static(obs, cfg, sid):
    """Class-agnostic abandoned object (29): static-object events from the dual-background detector
    (detectors/static_object.py; computed from obs.gray, or precomputed in obs.extras['static_objects']) + owner-leaves logic:
    the object must be static >= abandon_sec (default 30 s) and no person within `owner_far` body heights of it for that long.
    Fixed camera only. Any COCO bag class box that overlaps the event is reported as its label (else 'object')."""
    from .candidates import _mk
    from .rules_site import _dets, _dt, camera_is_static, BAGS
    static, shift = camera_is_static(obs)
    if static is False and cfg.get("fixed_camera", True):
        return []
    events = (obs.extras or {}).get("static_objects")
    if events is None and getattr(obs, "gray", None):
        from vitasense.detectors.static_object import find_static_objects
        pa: dict = defaultdict(list)
        for p in _dets(obs, {"person"}, 0.25):
            pa[p.t].append(p.box)
        events = find_static_objects(obs.gray, obs.gray_t, pa, min_sec=cfg.get("static_min_sec", 6.0))
    if not events:
        return []
    need, far_bh, near_bh = cfg.get("abandon_sec", 30.0), cfg.get("owner_far", 3.0), cfg.get("owner_near", 1.5)
    persons = [p for p in _dets(obs, {"person"}, 0.3) if p.h >= 0.08]
    pf: dict = defaultdict(list)
    for p in persons:
        pf[p.t].append(p)
    bags = _dets(obs, BAGS, 0.25)
    out = []
    for e in events:
        if e["t1"] - e["t0"] < need:
            continue
        bx = e["box"]; ox, oy = (bx[0] + bx[2]) / 2, bx[3]
        ts = sorted(t for t in pf if e["t0"] - 4.0 <= t <= e["t1"])
        def d_bh(p):
            return math.hypot(p.cx - ox, p.box[3] - oy) / max(p.h, 1e-3)
        first = [d_bh(p) for t in ts if t <= e["t0"] + 4.0 for p in pf[t]]
        owner = bool(first) and min(first) <= near_bh * 2
        last_near, run_start, best_run = e["t0"], None, 0.0
        for t in sorted(set(ts) | {e["t1"]}):
            if any(d_bh(p) < far_bh for p in pf.get(t, [])):
                last_near, run_start = t, None
            else:
                run_start = last_near if run_start is None else run_start
                best_run = max(best_run, t - run_start)
        if best_run < need:
            continue
        label = next((b.cls for b in bags if b.box[0] < bx[2] and b.box[2] > bx[0] and b.box[1] < bx[3] and b.box[3] > bx[1]), "object")
        out.append(_mk(sid, obs, e["t1"] - best_run if best_run < e["t1"] - e["t0"] else e["t0"], e["t1"], 0.65 if owner else 0.45,
                       f"{label} static {e['t1'] - e['t0']:.0f}s, nobody within {far_bh:.0f} body-heights for {best_run:.0f}s"
                       + (" after its owner left" if owner else " (no owner seen arriving)"),
                       box=[max(0, bx[0] - 0.03), max(0, bx[1] - 0.03), min(1, bx[2] + 0.03), min(1, bx[3] + 0.03)], object=label,
                       unattended_sec=round(best_run, 1), owner_seen=owner, area=e["area"], camera_static=static))
    return out
