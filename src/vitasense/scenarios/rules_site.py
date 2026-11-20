"""Site / traffic rules: 34 parking occupancy, 35 vehicle type, 39 crowd density, 29 abandoned object,
5 package delivery, 32 speeding, 33 wrong-way, 31 ANPR gate, 28 loitering (tightened).

All rules take (obs, cfg, sid) like `candidates.py` and return Candidates that ALWAYS carry
  c.box (union evidence box), meta['bbox_timeline'] [{start_ts,end_ts,bbox,label,track_id}] and a plain-language reason.
They only read `obs.dets['coco']` (+ optional `obs.gray` for camera-motion / residual-blob checks), so cached
observations are reused. Nothing here is validated until enabled.json says so.

Honest limits (also in docs/scenarios/site_traffic.md):
  * 32 / 33 need per-camera calibration (px_per_meter rows / lane direction). Without it they return [] (UNAVAILABLE),
    the old "relative speed" and "inferred dominant flow" fallbacks are gone because they produce false alarms.
  * 31 needs plates >= ~100 px wide; gated on vehicle pixel width, otherwise [].
  * 35 cannot know EV / sub-type; only COCO car/truck/bus/motorcycle/bicycle.
  * 29/5 need a FIXED camera (checked from gray frames when present) and, for non-COCO parcels, a residual-blob cue.
Per-camera config: `SITE_CONFIG[<video basename>]` is merged under the call cfg (call cfg wins).
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .candidates import _in_poly, _mk, _persons, _poly, _union_box
from .observations import BAGS, Det

VEH = {"car", "truck", "bus", "motorcycle", "bicycle"}
MOTOR = {"car", "truck", "bus", "motorcycle"}     # can be 'parked'
SEAT_OBJ = {"chair", "couch", "bench", "laptop", "keyboard", "tv", "bed", "dining table", "mouse", "cell phone"}

# Per-camera calibration / zone config keyed by video basename. Example (illustrative, see docs):
#   "cam_gate.mp4": {"homography": {"image": [[x,y]*4 normalised road-plane points], "world": [[X,Y]*4 metres]},
#                    "speed_limit_kmh": 50, "lane_direction": [1, 0], "slots": [[[x,y],...], ...]}
#   side-on cameras may use "px_per_meter_rows": [[y_norm, px_per_m_at_original_width], ...] instead of a homography.
SITE_CONFIG: dict[str, dict] = {}   # no default calibration ships: 32/33 stay UNAVAILABLE until a camera is calibrated


def site_cfg(obs, cfg: dict) -> dict:
    base = SITE_CONFIG.get(Path(str(obs.video_path)).name, {})
    return {**base, **(cfg or {})}


# ───────────────────────── helpers ─────────────────────────

def _dt(obs) -> float:
    ts = sorted(obs.times) if obs.times else sorted({d.t for d in obs.dets.get("coco", [])})
    return float(np.median(np.diff(ts))) if len(ts) > 2 else 0.5


def _bt(d: Det):
    return (d.cx, d.box[3])      # bottom centre = ground contact point


def track_timeline(tracks: dict, label: str, dt: float, t0=None, t1=None, max_tracks=40) -> list[dict]:
    """tracks {id: [Det]} -> bbox_timeline entries (each box held until the next sample of that track)."""
    out = []
    for tid, tr in list(tracks.items())[:max_tracks]:
        tr = sorted(tr, key=lambda d: d.t)
        for i, d in enumerate(tr):
            a = d.t - dt / 2
            b = (tr[i + 1].t - dt / 2) if i + 1 < len(tr) and tr[i + 1].t - d.t <= 3 * dt else d.t + dt / 2
            if t0 is not None:
                a, b = max(a, t0), min(b, t1)
            if b <= a:
                continue
            out.append({"start_ts": round(max(a, 0.0), 2), "end_ts": round(b, 2),
                        "bbox": [round(float(max(0, min(1, x))), 4) for x in d.box], "label": label, "track_id": int(tid)})
    return out


def _merge_fragments(tracks: dict, max_gap=3.0, max_dist=0.10) -> dict:
    """ByteTrack at 2 fps breaks ids on fast objects: stitch a track that starts shortly after another ends nearby."""
    trs = sorted(([k, sorted(v, key=lambda d: d.t)] for k, v in tracks.items()), key=lambda kv: kv[1][0].t)
    out: list[list] = []
    for k, v in trs:
        for o in out:
            l = o[1][-1]
            if 0 < v[0].t - l.t <= max_gap and math.hypot(v[0].cx - l.cx, v[0].cy - l.cy) <= max_dist:
                o[1].extend(v)
                break
        else:
            out.append([k, list(v)])
    return {k: v for k, v in out}


def camera_is_static(obs, max_shift_px=2.5, frac=0.25) -> tuple[bool | None, float | None]:
    """Global-shift test on cached 320px gray frames (phase correlation, frames ~5 s apart). None = cannot tell."""
    g, gt = getattr(obs, "gray", None), getattr(obs, "gray_t", None)
    pre = (getattr(obs, "extras", None) or {}).get("camera_static")
    if not g and pre is not None:          # precomputed at extraction time (frames dropped to keep the obs cache small)
        return tuple(pre)
    if not g or len(g) < 6:
        return None, None
    step = max(1, int(round(5.0 / max(_dt(obs), 0.1))))
    moved, n = 0, 0
    win = cv2.createHanningWindow(g[0].shape[::-1], cv2.CV_32F)
    for i in range(0, len(g) - step, max(1, step // 2)):
        a, b = g[i].astype(np.float32), g[i + step].astype(np.float32)
        if a.shape != b.shape:
            continue
        (sx, sy), _ = cv2.phaseCorrelate(a, b, win)
        n += 1
        moved += math.hypot(sx, sy) > max_shift_px
    if not n:
        return None, None
    return (moved / n) < frac, round(moved / n, 3)


def _dets(obs, classes=None, min_conf=0.0, min_h=0.0):
    return [d for d in obs.dets.get("coco", []) if (classes is None or d.cls in classes) and d.conf >= min_conf and d.h >= min_h]


def _cluster_static(dets: list[Det], tol_frac=0.35, min_tol=0.012, max_gap=6.0, same_class=False) -> list[dict]:
    """Greedy position clusters of detections that do not move: {cx,cy,w,h,t0,t1,dets,cls}."""
    cl: list[dict] = []
    for d in sorted(dets, key=lambda x: x.t):
        best, bd = None, 1e9
        for o in cl:
            if d.t - o["t1"] > max_gap or (same_class and o["cls"] != d.cls):
                continue
            tol = max(min_tol, tol_frac * min(o["w"], d.w))
            dist = math.hypot(o["cx"] - d.cx, o["cy"] - d.cy)
            if dist < tol and dist < bd:
                best, bd = o, dist
        if best is None:
            cl.append(dict(cx=d.cx, cy=d.cy, w=d.w, h=d.h, t0=d.t, t1=d.t, dets=[d], cls=d.cls))
        else:
            best["dets"].append(d)
            best["t1"] = d.t
            n = len(best["dets"])
            xs = sorted(x.cx for x in best["dets"]); ys = sorted(x.cy for x in best["dets"])
            best["cx"], best["cy"] = xs[n // 2], ys[n // 2]
            best["w"] = float(np.median([x.w for x in best["dets"]])); best["h"] = float(np.median([x.h for x in best["dets"]]))
            vote: dict = defaultdict(int)
            for x in best["dets"]:
                vote[x.cls] += 1
            best["cls"] = max(vote, key=vote.get)
    return cl


def _as_tracks(clusters) -> dict:
    return {i: sorted(c["dets"], key=lambda d: d.t) for i, c in enumerate(clusters)}


# ───────────────────────── 34 parking occupancy ─────────────────────────

def parked_vehicles(obs, cfg) -> list[dict]:
    need = cfg.get("park_sec", 30.0)
    dets = _dets(obs, MOTOR, cfg.get("min_conf", 0.35))
    out = []
    for c in _cluster_static(dets, same_class=False):
        span = c["t1"] - c["t0"]
        # present most of the time (detector flicker allowed) and not a vehicle merely slowing down
        if span >= need and len(c["dets"]) >= max(4, 0.4 * span / max(_dt(obs), 1e-3)):
            out.append(c)
    return out


def rule_parking(obs, cfg, sid):
    """Occupancy = vehicles stationary >= park_sec. With `slots` (normalised polygons) occupancy is per slot (free = total - used).
    alert_when: 'any' (>= min_parked parked), 'full' (>= full_frac of slots), 'free' (>= 1 free slot, needs slots)."""
    cfg = site_cfg(obs, cfg)
    parked = parked_vehicles(obs, cfg)
    slots = cfg.get("slots")
    polys = [np.array(s, np.float32) for s in slots] if slots else None
    if polys:
        parked = [c for c in parked if any(_in_poly(p, c["cx"], c["cy"] + c["h"] / 2 * 0.8) for p in polys)]
    min_parked = cfg.get("min_parked", 3)
    if not parked:
        return []
    ts = sorted(obs.times) or sorted({d.t for c in parked for d in c["dets"]})
    series = [(round(t, 1), sum(1 for c in parked if c["t0"] <= t <= c["t1"])) for t in ts]
    peak = max(n for _, n in series)
    t0, t1 = min(c["t0"] for c in parked), max(c["t1"] for c in parked)
    used = None
    if polys:
        used = sum(1 for p in polys if any(_in_poly(p, c["cx"], c["cy"] + c["h"] / 2 * 0.8) for c in parked))
    mode = cfg.get("alert_when", "any")
    total = len(polys) if polys else None
    if mode == "full" and polys and used < cfg.get("full_frac", 0.95) * total:
        return []
    if mode == "free" and polys and used >= total:
        return []
    if mode == "any" and peak < min_parked:
        return []
    dur = obs.duration or t1
    events = [dict(kind="arrive", t=round(c["t0"], 1), cls=c["cls"]) for c in parked if c["t0"] > 3.0] + \
             [dict(kind="depart", t=round(c["t1"], 1), cls=c["cls"]) for c in parked if c["t1"] < dur - 3.0]
    tl = track_timeline(_as_tracks(parked), "parked vehicle", _dt(obs), t0, t1)
    why = f"{peak} vehicles stationary >= {cfg.get('park_sec', 30):.0f}s (parked)"
    if total:
        why += f"; {used} of {total} configured slots occupied, {total - used} free"
    else:
        why += "; no slot polygons configured, count by stationary clustering (no free-slot count)"
    return [_mk(sid, obs, t0, t1, 0.6, why, ev=[t0, (t0 + t1) / 2, t1], box=_union_box([c["dets"][0] for c in parked], 0.02),
                tids=list(range(len(parked))), occupied=peak, slots_used=used, total_slots=total,
                free_slots=None if total is None else total - used, events=sorted(events, key=lambda e: e["t"])[:20],
                occupancy_series=series[:: max(1, len(series) // 60)], bbox_timeline=tl, is_count_not_alert=True)]


# ───────────────────────── 35 vehicle type ─────────────────────────

def vehicle_tracks(obs, cfg) -> dict:
    tr = {k: v for k, v in obs.tracks("coco", VEH).items() if k >= 0 and len(v) >= cfg.get("min_dets", 3)}
    tr = _merge_fragments(tr)
    out = {}
    for k, v in tr.items():
        if v[-1].t - v[0].t < cfg.get("min_sec", 1.0) or float(np.mean([d.conf for d in v])) < cfg.get("min_conf", 0.40):
            continue
        out[k] = v
    return out


def track_type(v: list[Det]) -> str:
    """COCO majority class; a 'car' whose box is a very wide, low and large truck-like shape stays 'car' (no size override:
    absolute size is unknowable without calibration; size only recorded in meta)."""
    vote: dict = defaultdict(float)
    for d in v:
        vote[d.cls] += d.conf
    return max(vote, key=vote.get)


def _plural(typ, n):
    return typ if n == 1 else {"bus": "buses"}.get(typ, typ + "s")


def rule_vehicle_type(obs, cfg, sid):
    """One candidate per vehicle type and event window (windows of one type closer than `merge_gap` s are merged).
    Counts are track counts (approximate: id switches over-count, occlusion under-counts). EV / sub-type is NOT observable."""
    cfg = site_cfg(obs, cfg)
    trs = vehicle_tracks(obs, cfg)
    if not trs:
        return []
    by_type: dict = defaultdict(dict)
    for k, v in trs.items():
        by_type[track_type(v)][k] = v
    counts = {t: len(v) for t, v in by_type.items()}
    out = []
    for typ, tt in by_type.items():
        ivs = sorted((v[0].t, v[-1].t, k) for k, v in tt.items())
        groups: list[list] = []
        for a, b, k in ivs:          # event window = tracks of one type closer than merge_gap, capped at max_window seconds
            if groups and a - groups[-1][1] <= cfg.get("merge_gap", 10.0) and b - groups[-1][0] <= cfg.get("max_window", 30.0):
                groups[-1][1] = max(groups[-1][1], b); groups[-1][2].append(k)
            else:
                groups.append([a, b, [k]])
        for a, b, ks in groups:
            sub = {k: tt[k] for k in ks}
            big = max((d for v in sub.values() for d in v), key=lambda d: d.w * d.h)
            out.append(_mk(sid, obs, a, b, 0.55 + (0.1 if typ in ("truck", "bus", "motorcycle", "bicycle") else 0.0),
                           f"{len(ks)} {_plural(typ, len(ks))} (COCO class, track count) {a:.0f}-{b:.0f}s; clip totals {counts}; EV/sub-type not observable",
                           ev=[big.t], box=_union_box([big], 0.02), tids=ks[:20], vehicle_type=typ, n_tracks=len(ks),
                           type_counts=counts, bbox_timeline=track_timeline(sub, typ, _dt(obs), a, b, 25)))
    return sorted(out, key=lambda c: -c.score)


# ───────────────────────── 39 crowd density ─────────────────────────

def rule_crowd(obs, cfg, sid):
    """Crowd density (NOT occupancy/20): flagged only when persons-per-area exceeds a threshold for >= min_sec.
    Calibrated mode: roi_area_m2 -> persons/m2 >= density_per_m2 (default 2.0) and count >= min_count.
    Uncalibrated: density = persons per ROI-fraction-of-frame, flagged at count >= min_count (10) AND >= density_frame (10)."""
    cfg = site_cfg(obs, cfg)
    poly = _poly(cfg)
    roi_frac = cv2.contourArea(poly.reshape(-1, 1, 2)) if poly is not None else 1.0
    m2 = cfg.get("roi_area_m2")
    min_count, min_sec = cfg.get("min_count", 10), cfg.get("min_sec", 4.0)
    dens_m2, dens_frame = cfg.get("density_per_m2", 2.0), cfg.get("density_frame", 10.0)
    pf = obs.per_frame("coco", {"person"})
    raw = []
    for t in sorted(pf):
        ps = [d for d in pf[t] if d.conf >= cfg.get("min_conf", 0.35) and _in_poly(poly, d.cx, d.box[3])]
        raw.append((t, ps))
    # rolling median over `smooth` samples (default 5 = 2.5 s at 2 fps): detector flicker must not break or fake a sustained crowd
    k = cfg.get("smooth", 5)
    cnt = np.array([len(ps) for _, ps in raw], float)
    sm = [float(np.median(cnt[max(0, i - k // 2): i + k // 2 + 1])) for i in range(len(cnt))]
    rows = []
    for (t, ps), n in zip(raw, sm):
        dens = n / m2 if m2 else n / max(roi_frac, 1e-3)
        ok = n >= min_count and dens >= (dens_m2 if m2 else dens_frame)
        rows.append((t, int(round(n)), dens, ok, ps))
    out, cur = [], []
    for r in rows + [(1e9, 0, 0, False, [])]:
        if r[3] and (not cur or r[0] - cur[-1][0] <= 1.5):
            cur.append(r)
            continue
        if cur and cur[-1][0] - cur[0][0] >= min_sec:
            pk = max(cur, key=lambda x: x[1])
            ps = pk[4]
            tr = {i: [d] for i, d in enumerate(ps)}
            unit = "persons/m2" if m2 else "persons per frame-area"
            out.append(_mk(sid, obs, cur[0][0], cur[-1][0], 0.5 + min(0.4, pk[1] / 60),
                           f"crowd density {pk[2]:.1f} {unit} (threshold {dens_m2 if m2 else dens_frame}): {pk[1]} persons at peak, mean {np.mean([x[1] for x in cur]):.1f}, "
                           f"{cur[-1][0] - cur[0][0]:.0f}s. Density event, not an occupancy/identity count",
                           ev=[cur[0][0], pk[0], cur[-1][0]], box=_union_box(ps[:60], 0.02) if ps else None,
                           peak=pk[1], density=round(pk[2], 2), density_unit=unit, calibrated=bool(m2),
                           bbox_timeline=[{"start_ts": round(pk[0] - 0.25, 2), "end_ts": round(pk[0] + 0.25, 2), "bbox": [round(x, 4) for x in d.box],
                                           "label": "person", "track_id": i} for i, d in enumerate(ps[:80])]))
        cur = [r] if r[3] else []
    return out


# ───────────────────────── 29 abandoned object ─────────────────────────

def _owner_dist(obj, persons_at: dict, t):
    ps = persons_at.get(t, [])
    return min((math.hypot(p.cx - obj["cx"], (p.box[3] - obj["cy"])) for p in ps), default=9.0), ps


def rule_abandoned(obs, cfg, sid):
    """Bag/suitcase/backpack stationary and UNATTENDED (no person within `radius`, none overlapping it) for >= abandon_sec.
    Requires a fixed camera (refuses moving-camera footage when gray frames show global shift)."""
    cfg = site_cfg(obs, cfg)
    static, shift = camera_is_static(obs)
    if static is False and cfg.get("fixed_camera", True):
        return []
    need = cfg.get("abandon_sec", 20.0)
    classes = set(cfg.get("classes", BAGS))
    bags = _dets(obs, classes, cfg.get("min_conf", 0.25))
    pf = obs.per_frame("coco", {"person"})
    persons_at = {t: [p for p in ps if p.conf >= 0.3] for t, ps in pf.items()}
    dt = _dt(obs)
    out = []
    for c in _cluster_static(bags, tol_frac=0.5, min_tol=0.015, max_gap=cfg.get("max_gap", 10.0), same_class=True):
        n, span = len(c["dets"]), c["t1"] - c["t0"]
        if span < need or n < cfg.get("min_dets", 4):
            continue
        ts = [t for t in sorted(persons_at.keys() | {d.t for d in c["dets"]}) if c["t0"] <= t <= c["t1"]]
        rad = cfg.get("radius", max(0.12, 2.0 * c["h"] + 0.06))
        # object is attended when a person is within radius OR their box overlaps the bag box
        def attended(t):
            for p in persons_at.get(t, []):
                if math.hypot(p.cx - c["cx"], p.cy - c["cy"]) < rad:
                    return True
                if p.box[0] < c["cx"] + c["w"] / 2 and p.box[2] > c["cx"] - c["w"] / 2 and p.box[1] < c["cy"] + c["h"] / 2 and p.box[3] > c["cy"] - c["h"] / 2:
                    return True
            return False
        free = [not attended(t) for t in ts]
        # longest run of unattended samples (gaps in person detection do not break the run)
        best = run = 0.0
        for f in free:
            run = run + dt if f else 0.0
            best = max(best, run)
        if best < need:
            continue
        tr = {0: sorted(c["dets"], key=lambda d: d.t)}
        out.append(_mk(sid, obs, c["t0"], c["t1"], 0.55, f"{c['cls']} static {span:.0f}s, no person within {rad:.2f} of it for {best:.0f}s (fixed camera)",
                       ev=[c["t0"], (c["t0"] + c["t1"]) / 2, c["t1"]], box=_union_box(c["dets"][:6], 0.05), object=c["cls"],
                       unattended_sec=round(best, 1), camera_static=static, bbox_timeline=track_timeline(tr, c["cls"], dt, c["t0"], c["t1"])))
    return out


# ───────────────────────── 5 package delivery ─────────────────────────

def rule_package(obs, cfg, sid):
    """A person dwells/approaches a spot, an object appears there (COCO bag class, or residual blob on a fixed camera) and
    REMAINS >= remain_sec after every person has left. Without a COCO class the residual cue is weak: status stays candidate."""
    cfg = site_cfg(obs, cfg)
    static, shift = camera_is_static(obs)
    if static is False:
        return []
    dt = _dt(obs)
    remain = cfg.get("remain_sec", 6.0)
    out = []
    persons = [p for p in _dets(obs, {"person"}, 0.3, 0.06)]
    pt = sorted({p.t for p in persons})
    # 1) COCO bag/box-like objects that first appear while a person is near and stay after the person leaves
    for c in _cluster_static(_dets(obs, BAGS | {"suitcase"}, 0.25), tol_frac=0.5, min_tol=0.015, max_gap=8.0, same_class=True):
        if len(c["dets"]) < 3 or c["t1"] - c["t0"] < remain:
            continue
        near = [p for p in persons if abs(p.t - c["t0"]) <= 4 and math.hypot(p.cx - c["cx"], p.cy - c["cy"]) < 0.3]
        later = [p for p in persons if c["t0"] + 2 < p.t <= c["t1"] and math.hypot(p.cx - c["cx"], p.cy - c["cy"]) < 0.25]
        if near and (c["t1"] - max([p.t for p in later] + [c["t0"]])) >= remain:
            out.append(_mk(sid, obs, max(0, c["t0"] - 3), c["t1"], 0.45, f"{c['cls']} placed at the spot a person visited and left there {c['t1'] - c['t0']:.0f}s",
                           ev=[c["t0"], c["t1"]], box=_union_box(c["dets"][:6], 0.08), cue="coco_object", object=c["cls"],
                           bbox_timeline=track_timeline({0: c["dets"]}, c["cls"], dt)))
    # 2) residual blob (no class): needs gray frames on a fixed camera
    g, gt = getattr(obs, "gray", None), getattr(obs, "gray_t", None)
    if g and len(g) > 8 and persons:
        gt = np.asarray(gt)
        H, W = g[0].shape
        ptimes = np.array(pt)
        # episodes of person presence
        eps, s, last = [], None, None
        for t in pt:
            if s is None or t - last > 4.0:
                if s is not None:
                    eps.append((s, last))
                s = t
            last = t
        if s is not None:
            eps.append((s, last))
        for a, b in eps:
            if b - a < 1.5 or b + remain + 2 > gt[-1] or a - 2 < gt[0]:
                continue
            ia, ib2 = int(np.argmin(abs(gt - (a - 2)))), int(np.argmin(abs(gt - (b + 2.0))))
            ib3 = int(np.argmin(abs(gt - (b + 2 + remain))))
            # nobody visible after leaving
            if np.any((ptimes > b + 1) & (ptimes <= b + 2 + remain)):
                continue
            pre, post1, post2 = g[ia].astype(np.int16), g[ib2].astype(np.int16), g[ib3].astype(np.int16)
            d1 = (np.abs(post1 - pre) > cfg.get("diff_thr", 35)).astype(np.uint8)
            d2 = (np.abs(post2 - pre) > cfg.get("diff_thr", 35)).astype(np.uint8)
            m = cv2.morphologyEx(d1 & d2, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
            cands = [(stats[i, 4], i) for i in range(1, n) if cfg.get("min_area", 0.002) * W * H <= stats[i, 4] <= cfg.get("max_area", 0.06) * W * H]
            if not cands:
                continue
            _, i = max(cands)
            x, y, w, h = stats[i, :4]
            box = [x / W, y / H, (x + w) / W, (y + h) / H]
            # blob must be where the person had been (their footprint within 0.15) during the visit
            vis = [p for p in persons if a <= p.t <= b]
            if not any(math.hypot(p.cx - (box[0] + box[2]) / 2, p.box[3] - (box[1] + box[3]) / 2) < 0.25 for p in vis):
                continue
            out.append(_mk(sid, obs, max(0, a - 1), b + 2 + remain, 0.35, f"person visit {a:.0f}-{b:.0f}s then a new static object remains at the spot for {remain:.0f}s+ (residual blob, class unknown)",
                           ev=[a, b, b + 2 + remain], box=[max(0, box[0] - .03), max(0, box[1] - .03), min(1, box[2] + .03), min(1, box[3] + .03)],
                           cue="residual_blob", bbox_timeline=[{"start_ts": round(b + 2, 2), "end_ts": round(b + 2 + remain, 2), "bbox": [round(v, 4) for v in box], "label": "left object", "track_id": 0}]))
    return out


# ───────────────────────── 32 speeding / 33 wrong-way (calibrated only) ─────────────────────────

def ppm_at(cfg, y_norm: float, W: float) -> float | None:
    """Pixels-per-metre (at ORIGINAL frame width W) at normalised row y from `px_per_meter_rows` [[y,ppm],..] (linear) or px_per_meter."""
    rows = cfg.get("px_per_meter_rows")
    if rows:
        rows = sorted(rows)
        ys, ps = [r[0] for r in rows], [r[1] for r in rows]
        return float(np.interp(y_norm, ys, ps))
    return cfg.get("px_per_meter")


def speed_unavailable(cfg) -> str | None:
    if not (cfg.get("homography") or cfg.get("px_per_meter") or cfg.get("px_per_meter_rows")):
        return ("speeding needs per-camera calibration (homography image->ground metres, or px_per_meter / px_per_meter_rows "
                "for a side-on camera) - unavailable, not estimated")
    return None


def _ground_matrix(cfg):
    h = cfg.get("homography")
    if not h:
        return None
    src = np.array(h["image"], np.float32)       # 4 normalised image points ON THE ROAD PLANE
    dst = np.array(h["world"], np.float32)       # same 4 points in metres
    return cv2.getPerspectiveTransform(src, dst)


def track_speeds(obs, tr: list[Det], cfg) -> list[tuple[float, float, float]]:
    """[(t_mid, kmh, y)] over >= win_sec windows using bottom-centre ground points.
    Preferred: cfg['homography'] (perspective-correct metres). Else isotropic px/m (cfg px_per_meter[_rows]) - only valid for
    side-on cameras where depth is small."""
    W, Hh = obs.size[0] or 1920, obs.size[1] or 1080
    win = cfg.get("win_sec", 1.5)
    M = _ground_matrix(cfg)
    pts = [(d.t, d.cx, d.box[3]) for d in tr]
    out = []
    for i in range(len(pts)):
        j = next((j for j in range(i + 1, len(pts)) if pts[j][0] - pts[i][0] >= win), None)
        if j is None:
            break
        ym = (pts[i][2] + pts[j][2]) / 2
        if M is not None:
            a = cv2.perspectiveTransform(np.array([[[pts[i][1], pts[i][2]]]], np.float32), M)[0, 0]
            b = cv2.perspectiveTransform(np.array([[[pts[j][1], pts[j][2]]]], np.float32), M)[0, 0]
            metres = float(np.hypot(*(b - a)))
        else:
            ppm = ppm_at(cfg, ym, W)
            if not ppm:
                continue
            metres = math.hypot((pts[j][1] - pts[i][1]) * W, (pts[j][2] - pts[i][2]) * Hh) / ppm
        out.append(((pts[i][0] + pts[j][0]) / 2, metres / (pts[j][0] - pts[i][0]) * 3.6, ym))
    return out


def rule_speed(obs, cfg, sid):
    cfg = site_cfg(obs, cfg)
    if speed_unavailable(cfg):
        return []
    limit, tol = cfg.get("speed_limit_kmh", 50.0), cfg.get("speed_tol", 0.10)
    out = []
    for k, v in vehicle_tracks(obs, {**cfg, "min_sec": cfg.get("win_sec", 1.5) + 0.5}).items():
        if track_type(v) == "bicycle":
            continue
        sp = track_speeds(obs, v, cfg)
        if len(sp) < cfg.get("min_windows", 2):
            continue
        kmh = float(np.median([s[1] for s in sp]))   # median over windows: robust to detector jitter
        if kmh > limit * (1 + tol):
            out.append(_mk(sid, obs, v[0].t, v[-1].t, min(0.9, 0.5 + (kmh / limit - 1)), f"~{kmh:.0f} km/h > limit {limit:.0f} km/h (calibrated px/m, median of {len(sp)} windows)",
                           box=_union_box(v[::max(1, len(v) // 6)], 0.01), tids=[k], kmh=round(kmh), limit_kmh=limit, calibrated=True,
                           bbox_timeline=track_timeline({k: v}, f"{kmh:.0f} km/h", _dt(obs))))
    return out


def wrongway_unavailable(cfg) -> str | None:
    if not (cfg.get("lane_direction") or cfg.get("lanes")):
        return "wrong-way needs a configured lane_direction (or lanes=[{polygon,direction}]) - unavailable; flow inference removed (false alarms on two-way roads)"
    return None


def rule_wrongway(obs, cfg, sid):
    cfg = site_cfg(obs, cfg)
    if wrongway_unavailable(cfg):
        return []
    lanes = cfg.get("lanes") or [{"polygon": cfg.get("roi"), "direction": cfg["lane_direction"]}]
    min_disp, min_sec = cfg.get("min_disp", 0.12), cfg.get("min_sec", 2.0)
    out = []
    for k, v in vehicle_tracks(obs, {**cfg, "min_sec": min_sec}).items():
        if track_type(v) == "bicycle":
            continue
        a, b = v[0], v[-1]
        vec = np.array([b.cx - a.cx, b.box[3] - a.box[3]], float)
        if np.linalg.norm(vec) < min_disp:
            continue
        u = vec / np.linalg.norm(vec)
        for ln in lanes:
            poly = np.array(ln["polygon"], np.float32) if ln.get("polygon") else None
            if not (_in_poly(poly, *_bt(a)) or _in_poly(poly, *_bt(b))):
                continue
            ref = np.array(ln["direction"], float); ref /= np.linalg.norm(ref) + 1e-9
            cosv = float(u @ ref)
            if cosv < cfg.get("cos_thr", -0.7):
                out.append(_mk(sid, obs, a.t, b.t, 0.6, f"{track_type(v)} moves against the configured lane direction (cos {cosv:.2f}, net {np.linalg.norm(vec):.2f} of frame in {b.t - a.t:.0f}s)",
                               box=_union_box(v[::max(1, len(v) // 6)], 0.01), tids=[k], cos=round(cosv, 2), calibrated=True,
                               bbox_timeline=track_timeline({k: v}, "wrong-way", _dt(obs))))
                break
    return out


# ───────────────────────── 31 ANPR gate ─────────────────────────

def anpr_unavailable(obs, cfg) -> str | None:
    minw = cfg.get("min_vehicle_px", 400)
    W = obs.size[0] or 1920
    big = max((d.w * W for d in _dets(obs, MOTOR)), default=0.0)
    if big < minw:
        return f"largest vehicle is {big:.0f}px wide < {minw}px: plates are not legible at this camera distance"
    return None


def rule_anpr(obs, cfg, sid):
    cfg = site_cfg(obs, cfg)
    if anpr_unavailable(obs, cfg):
        return []
    from .candidates import rule_anpr as _base
    cands = _base(obs, {**cfg, "min_vehicle_w": cfg.get("min_vehicle_px", 400) / (obs.size[0] or 1920)}, sid)
    for c in cands:
        c.meta.setdefault("bbox_timeline", [{"start_ts": c.start_ts, "end_ts": c.end_ts, "bbox": list(c.box), "label": "plate/vehicle", "track_id": c.track_ids[0] if c.track_ids else 0}])
    return cands


# ───────────────────────── 28 loitering (tightened) ─────────────────────────

def _seated_like(tr: list[Det], objs_by_t: dict) -> str | None:
    """Reasons a long-stationary person is NOT loitering: seated / at a workstation."""
    asp = float(np.median([d.h / max(d.w, 1e-6) for d in tr]))
    if asp < 1.55:        # upright standing person boxes are ~2.2-3.2 tall:wide; seated/hunched ~1.0-1.6
        return f"seated/at-workstation posture (box h:w {asp:.2f})"
    hits = 0
    for d in tr:
        for o in objs_by_t.get(d.t, []):
            if o.cls in SEAT_OBJ and o.box[0] < d.box[2] and o.box[2] > d.box[0] and o.box[1] < d.box[3] and o.box[3] > d.box[1]:
                hits += 1
                break
    if hits >= 0.5 * len(tr):
        return "overlaps chair/desk/laptop (workstation)"
    return None


def rule_loiter(obs, cfg, sid):
    """Person lingers >= loiter_sec inside `extent` (+ optional dwell `zones`), with exclusions:
      * seated / at-workstation people (box aspect, chair/laptop overlap, optional `exclude_zones` polygons)
      * (near-)frozen boxes (extent < min_extent 0.06 of frame: seated/sleeping people, mannequins, duplicate detections - not lingering)
      * a person whose motion is purposeful (net displacement > extent).
    Movement semantics: loitering = stays in the area but not frozen: some movement (path >= min_path) inside it."""
    cfg = site_cfg(obs, cfg)
    need, max_ext = cfg.get("loiter_sec", 30.0), cfg.get("max_extent", 0.25)
    min_ext, min_path = cfg.get("min_extent", 0.06), cfg.get("min_path", 0.05)
    zones = [np.array(z, np.float32) for z in cfg.get("zones", [])]
    excl = [np.array(z, np.float32) for z in cfg.get("exclude_zones", [])]
    objs_by_t: dict = defaultdict(list)
    for d in _dets(obs, SEAT_OBJ, 0.25):
        objs_by_t[d.t].append(d)
    out = []
    dt = _dt(obs)
    ptr = {k: [d for d in v if d.conf >= 0.3 and d.h >= cfg.get("min_h", 0.10)] for k, v in obs.tracks("coco", {"person"}).items() if k >= 0}
    # real tracker ids (not centre-distance relinking: that welds different people into one 'loiterer'); only stitch tiny id breaks
    from .candidates import relink
    for k, v in relink([d for d in obs.dets.get("coco", []) if d.cls == "person" and d.tid < 0 and d.conf >= 0.3 and d.h >= cfg.get("min_h", 0.10)], 0.05, 2.0).items():
        ptr[-1 - k] = v                      # untracked detections (tid -1): conservative position relink
    for tid, tr in _merge_fragments({k: v for k, v in ptr.items() if v}, max_gap=3.0, max_dist=0.05).items():
        if zones:
            tr = [d for d in tr if any(_in_poly(z, d.cx, d.box[3]) for z in zones)]
        tr = [d for d in tr if not any(_in_poly(z, d.cx, d.box[3]) for z in excl)]
        if len(tr) < 6 or tr[-1].t - tr[0].t < need:
            continue
        gaps = [b.t - a.t for a, b in zip(tr, tr[1:])]
        if max(gaps) > cfg.get("max_gap", 6.0) or len(tr) < cfg.get("min_coverage", 0.6) * (tr[-1].t - tr[0].t) / dt:
            continue        # not one continuously observed person
        xs, ys = [d.cx for d in tr], [d.box[3] for d in tr]
        ext = max(max(xs) - min(xs), max(ys) - min(ys))
        path = sum(math.hypot(b.cx - a.cx, b.box[3] - a.box[3]) for a, b in zip(tr, tr[1:]))
        if ext > max_ext or ext < min_ext or path < min_path:
            continue
        if _seated_like(tr, objs_by_t):
            continue
        out.append(_mk(sid, obs, tr[0].t, tr[-1].t, 0.5 + min(0.3, (tr[-1].t - tr[0].t) / 300),
                       f"upright person stayed {tr[-1].t - tr[0].t:.0f}s within {ext:.2f} of frame (path {path:.2f}), not seated/at a workstation",
                       box=_union_box(tr[::max(1, len(tr) // 8)], 0.02), tids=[tid], extent=round(ext, 3), path=round(path, 3),
                       bbox_timeline=track_timeline({tid: tr}, "person", _dt(obs))))
    return out


# ───────────────────────── observation builder (hi-res COCO + gray, cached) ─────────────────────────

def build_site_obs(video_path: str, cache_dir: str | None = None, imgsz: int = 960, conf: float = 0.25, sample_fps: float = 2.0, max_seconds=None):
    """COCO-only tracked pass at higher resolution (small bags/cars) + 320px gray cache. Cached as a pickle per video."""
    from . import observations as O
    cpath = None
    if cache_dir and not max_seconds:
        cpath = Path(cache_dir) / f"site_{O.video_fingerprint(video_path)}_v1_fps{sample_fps:g}_{imgsz}.pkl.gz"
        if cpath.exists():
            o = O.load_obs(cpath, video_path)
            if o is not None:
                return o
    obs = O.new_obs(str(video_path), sample_fps, max_seconds)
    model = O._yolo("yolo11n.pt")
    dev = O._device()
    prev = None
    for t, fr in O.iter_frames(str(video_path), sample_fps, None, max_seconds, max_side=imgsz):
        g = cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2GRAY)
        obs.times.append(t); obs.luma.append(float(g.mean()))
        obs.motion.append(float(np.abs(g.astype(np.int16) - prev).mean()) if prev is not None else 0.0)
        prev = g.astype(np.int16)
        h, w = fr.shape[:2]
        s = 320 / max(h, w)
        obs.gray_t.append(t); obs.gray.append(cv2.cvtColor(cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
        try:
            r = model.track(fr, persist=True, tracker="bytetrack.yaml", conf=conf, verbose=False, imgsz=imgsz, device=dev)[0]
        except Exception:
            dev = "cpu"
            r = model.track(fr, persist=True, tracker="bytetrack.yaml", conf=conf, verbose=False, imgsz=imgsz, device=dev)[0]
        obs.dets.setdefault("coco", []).extend(O._boxes_from_result(r, r.names, t, w, h))
    obs.dets.setdefault("coco", [])
    try:
        model.predictor = None
    except Exception:
        pass
    obs.done |= {"basic", "gray", "coco"}
    if cpath:
        O.save_obs(obs, cpath)
    return obs


RULES = {34: rule_parking, 35: rule_vehicle_type, 39: rule_crowd, 29: rule_abandoned, 5: rule_package,
         32: rule_speed, 33: rule_wrongway, 31: rule_anpr, 28: rule_loiter}
