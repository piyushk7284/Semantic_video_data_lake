"""Stage 1: cheap candidate rules. One function per rule family; `specs.py` binds scenario ids.

Every rule takes (obs: VideoObs, cfg: dict, sid: int) -> list[Candidate]. Rules are heuristics
over sampled detections (default 2 fps); thresholds are overridable through `cfg`. None of them
has been tuned on labelled data -- see evals/scenario_report.md for what was measured.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

import cv2
import numpy as np

from vitasense import tuning as _tuning
from vitasense.lake import taxonomy as _taxonomy
from .observations import (ANIMALS, BAGS, VEHICLES, Det, VideoObs, flash_scan, get_flash, grab_frame,
                           gray_frames, iter_frames)
from .schema import Candidate

# ───────────────────────── helpers ─────────────────────────

def _poly(cfg, key="roi"):
    p = cfg.get(key)
    return np.array(p, np.float32) if p else None


def _in_poly(poly, x, y) -> bool:
    if poly is None:
        return True
    return cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(x), float(y)), False) >= 0


def _poly_area(poly) -> float:
    return 1.0 if poly is None else float(cv2.contourArea(poly.reshape(-1, 1, 2)))


def _mk(sid, obs, t0, t1, score, reason, ev=None, box=None, tids=None, **meta) -> Candidate:
    if not ev:
        ev = [t0, (t0 + t1) / 2, t1] if t1 - t0 > 1.0 else [(t0 + t1) / 2]
    ev = sorted({round(float(e), 2) for e in ev})[:4]
    return Candidate(scenario_id=sid, video_path=obs.video_path, start_ts=round(float(t0), 2),
                     end_ts=round(float(t1), 2), score=round(float(min(1, max(0, score))), 3),
                     reason=reason, evidence_ts=ev, box=box, track_ids=list(tids or []), meta=meta)


def _span(ds):
    return ds[-1].t - ds[0].t


def _path_len(ds):
    return sum(math.hypot(b.cx - a.cx, b.cy - a.cy) for a, b in zip(ds, ds[1:]))


def _disp(ds):
    return math.hypot(ds[-1].cx - ds[0].cx, ds[-1].cy - ds[0].cy)


def _union_box(ds, pad=0.04):
    x1 = min(d.box[0] for d in ds); y1 = min(d.box[1] for d in ds)
    x2 = max(d.box[2] for d in ds); y2 = max(d.box[3] for d in ds)
    return [max(0, x1 - pad), max(0, y1 - pad), min(1, x2 + pad), min(1, y2 + pad)]


def _best_box(ds):
    d = max(ds, key=lambda d: d.w * d.h)
    return _union_box([d], 0.05)


def _luma_at(obs: VideoObs, t: float) -> float:
    if not obs.times:
        return 128.0
    i = int(np.argmin(np.abs(np.asarray(obs.times) - t)))
    return obs.luma[i]


def relink(dets: list[Det], max_dist=0.15, max_gap=3.0) -> dict[int, list[Det]]:
    """Greedy centre-distance re-association; survives ByteTrack id breaks when a person falls."""
    tracks: list[list[Det]] = []
    for d in sorted(dets, key=lambda d: d.t):
        best, bd = None, 1e9
        for tr in tracks:
            l = tr[-1]
            if l.t == d.t or d.t - l.t > max_gap:
                continue
            dist = math.hypot(l.cx - d.cx, l.box[3] - d.box[3])   # feet point: stable while falling
            if dist < max_dist * (1 + (d.t - l.t)) and dist < bd:
                best, bd = tr, dist
        if best is None:
            tracks.append([d])
        else:
            best.append(d)
    return {i: tr for i, tr in enumerate(tracks)}


def runs(times, flags, max_gap=1.5):
    """Group sorted (t, flag) into [t_start, t_end] intervals of consecutive True with gaps<=max_gap."""
    out, s, last = [], None, None
    for t, f in zip(times, flags):
        if f:
            if s is None or t - last > max_gap:
                if s is not None:
                    out.append((s, last))
                s = t
            last = t
    if s is not None:
        out.append((s, last))
    return out


# ───────────────────────── posture: fall / collapse / sleep / fatigue ─────────────────────────

def posture(d: Det) -> str | None:
    """'lying' | 'upright' | None. Uses pose keypoints when present (torso angle), else bbox ratio."""
    if d.kpts:
        k = d.kpts
        if all(k[i][2] > 0.3 for i in (5, 6, 11, 12)):
            sx, sy = (k[5][0] + k[6][0]) / 2, (k[5][1] + k[6][1]) / 2
            hx, hy = (k[11][0] + k[12][0]) / 2, (k[11][1] + k[12][1]) / 2
            # keypoints are normalised by W,H separately -> convert to pixel-ish using box aspect
            dx, dy = hx - sx, (hy - sy)
            ang = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))
            if ang > 55 and d.w / max(d.h, 1e-6) > 0.9:
                return "lying"
            if ang < 30 and d.h / max(d.w, 1e-6) > 1.2:
                return "upright"
            return None
    r = d.w / max(d.h, 1e-6)
    if r > 1.15:
        return "lying"
    if r < 0.7:
        return "upright"
    return None


def _person_tracks(obs, min_h=0.08):
    model = "pose" if "pose" in obs.dets else "coco"
    dets = [d for d in obs.dets.get(model, []) if d.cls == "person" and d.h >= min_h]
    return relink(dets)


def rule_fall(obs, cfg, sid):
    """upright -> lying within `fall_window` s, then stays lying >= `min_lying` s.
    sid 10 (collapse) is stricter: abrupt (<=1.5s) and lying persists >= 4s without recovery."""
    strict = sid in (10, 7)
    win = cfg.get("fall_window", 1.5 if strict else 2.5)
    min_lying = cfg.get("min_lying", 4.0 if strict else 2.0)
    out = []
    for tid, tr in _person_tracks(obs).items():
        states = [(d, posture(d)) for d in tr]
        for i, (d, s) in enumerate(states):
            if s != "lying":
                continue
            prev_up = [x for x, st in states[:i] if st == "upright" and d.t - x.t <= win]
            if not prev_up:
                continue
            after = [(x, st) for x, st in states[i:] if x.t - d.t <= min_lying + 1.0]
            lying_t = sum(1 for _, st in after if st == "lying")
            span = after[-1][0].t - d.t if after else 0
            if span >= min_lying - 0.5 and lying_t / max(1, len(after)) >= 0.7:
                drop = d.cy - prev_up[-1].cy
                out.append(_mk(sid, obs, prev_up[-1].t, after[-1][0].t, 0.55 + min(0.3, drop * 2),
                               f"upright->lying in {d.t - prev_up[-1].t:.1f}s, lying {span:.1f}s",
                               ev=[prev_up[-1].t, d.t, after[-1][0].t], box=_union_box([prev_up[-1], d, after[-1][0]]),
                               tids=[tid], posture_source="pose" if d.kpts else "bbox"))
                break
    return _dedupe(out)


def rule_sleep(obs, cfg, sid):
    """Lying, near-stationary for >= `sleep_sec` (default 20s)."""
    need = cfg.get("sleep_sec", 20.0)
    out = []
    for tid, tr in _person_tracks(obs).items():
        lie = [d for d in tr if posture(d) == "lying"]
        if len(lie) < 3:
            continue
        for a, b in runs([d.t for d in lie], [True] * len(lie), 3.0):
            seg = [d for d in lie if a <= d.t <= b]
            if b - a >= need and _path_len(seg) / max(1e-6, b - a) < 0.01:
                out.append(_mk(sid, obs, a, b, 0.5, f"lying and still for {b - a:.0f}s",
                               box=_union_box(seg), tids=[tid]))
    return out


def rule_fatigue(obs, cfg, sid):
    """Upright, nearly stationary >= `fatigue_sec` with head-down (nose below shoulder line) most of the time. Needs pose."""
    need = cfg.get("fatigue_sec", 20.0)
    out = []
    for tid, tr in _person_tracks(obs).items():
        up = [d for d in tr if d.kpts and posture(d) == "upright"]
        if len(up) < 5 or _span(up) < need or _path_len(up) / _span(up) > 0.02:
            continue
        down = [d for d in up if d.kpts[0][2] > 0.3 and d.kpts[5][2] > 0.3 and d.kpts[6][2] > 0.3 and
                d.kpts[0][1] > min(d.kpts[5][1], d.kpts[6][1]) - 0.35 * d.h * 0.3]
        if len(down) / len(up) >= 0.5:
            out.append(_mk(sid, obs, up[0].t, up[-1].t, 0.4,
                           f"stationary {_span(up):.0f}s with head-down posture in {len(down)}/{len(up)} samples",
                           box=_union_box(up), tids=[tid]))
    return out


def _dedupe(c: list[Candidate], gap=3.0) -> list[Candidate]:
    c = sorted(c, key=lambda x: x.start_ts)
    out: list[Candidate] = []
    for x in c:
        if out and x.start_ts - out[-1].end_ts <= gap and out[-1].scenario_id == x.scenario_id:
            if x.score > out[-1].score:
                x.start_ts = min(x.start_ts, out[-1].start_ts)
                out[-1] = x
            else:
                out[-1].end_ts = max(out[-1].end_ts, x.end_ts)
        else:
            out.append(x)
    return out


# ───────────────────────── zone / dwell / entry ─────────────────────────

def _persons(obs, min_h=0.0):
    return obs.tracks("coco", {"person"})


def rule_presence(obs, cfg, sid):
    """Person dwelling >= `dwell_sec` (default 2s) inside the configured ROI (face-unlock / MFA / door / child-at-window)."""
    poly = _poly(cfg)
    need = cfg.get("dwell_sec", 2.0)
    out = []
    for tid, tr in _persons(obs).items():
        inside = [d for d in tr if _in_poly(poly, d.cx, d.box[3] if sid != 16 else d.cy)]
        if len(inside) >= 2 and _span(inside) >= need:
            if sid == 16:
                # child heuristic: smaller than every other person seen within +-2s, or smallest in frame (<0.35 frame height)
                others = [o for o in obs.dets.get("coco", []) if o.cls == "person" and o.tid != tid
                          and any(abs(o.t - d.t) < 2 for d in inside)]
                small = max(d.h for d in inside)
                tall_adult_near = [o for o in others if o.h > small * 1.4]
                if tall_adult_near:
                    continue
                if small > 0.6:
                    continue
            out.append(_mk(sid, obs, inside[0].t, inside[-1].t, 0.5 if poly is not None else 0.3,
                           f"person present {_span(inside):.1f}s" + ("" if poly is not None else " (no ROI configured: whole frame)"),
                           box=_best_box(inside), tids=[tid], default_roi=poly is None))
    return out


def rule_new_person(obs, cfg, sid):
    """Stranger proxy: a person appears after >= `empty_sec` of empty scene and stays >=2s."""
    empty = cfg.get("empty_sec", 5.0)
    fr = obs.per_frame("coco", {"person"})
    out, last_seen = [], -1e9
    for tid, tr in sorted(_persons(obs).items(), key=lambda kv: kv[1][0].t):
        if _span(tr) < 2.0:
            continue
        t0 = tr[0].t
        prior = [d.t for d in obs.dets.get("coco", []) if d.cls == "person" and d.t < t0 and d.tid != tid]
        if not prior or t0 - max(prior) >= empty:
            out.append(_mk(sid, obs, t0, tr[-1].t, 0.4, f"new person entered after {t0 - max(prior, default=0):.0f}s empty scene",
                           box=_best_box(tr), tids=[tid]))
    return out


def rule_perimeter(obs, cfg, sid):
    """Person track that starts outside the ROI and enters it (or crosses `line`). Night intrusion (19): same, only when luma < night threshold."""
    poly = _poly(cfg)
    line = cfg.get("line")
    night_thr = cfg.get("night_lum", 100)   # dim indoor night clips measured ~90 mean luma
    out = []
    for tid, tr in _persons(obs).items():
        if _span(tr) < 1.0:
            continue
        flags = [_in_poly(poly, d.cx, d.box[3]) for d in tr]
        entered = poly is not None and (not flags[0]) and any(flags)
        crossed = False
        if line:
            (x1, y1), (x2, y2) = line
            side = [np.sign((x2 - x1) * (d.cy - y1) - (y2 - y1) * (d.cx - x1)) for d in tr]
            crossed = any(a * b < 0 for a, b in zip(side, side[1:]))
        night = np.mean([_luma_at(obs, d.t) for d in tr]) < night_thr
        if sid == 19 and not night:
            continue
        if sid == 19 and poly is None and not line:
            hit, why, sc = True, "person active in low-light scene (no ROI configured)", 0.35
        elif entered or crossed:
            hit, why, sc = True, "entered ROI" if entered else "crossed line", 0.6
        elif poly is None and not line:
            hit, why, sc = _span(tr) >= 2.0, "person present (no ROI/line configured: any person counts)", 0.25
        else:
            hit = False
        if hit:
            out.append(_mk(sid, obs, tr[0].t, tr[-1].t, sc + (0.1 if night else 0), why,
                           box=_best_box(tr), tids=[tid], night=bool(night), default_roi=poly is None and not line))
    return out


def rule_loiter(obs, cfg, sid):
    """Person in ROI (or anywhere) >= `loiter_sec` (default 30s; 15s for 18) with small roaming extent."""
    poly = _poly(cfg)
    need = cfg.get("loiter_sec", 15.0 if sid == 18 else 30.0)
    night_thr = cfg.get("night_lum", 100)
    out = []
    for tid, tr in _persons(obs).items():
        ins = [d for d in tr if _in_poly(poly, d.cx, d.box[3])]
        if len(ins) < 4 or _span(ins) < need:
            continue
        ext = max(max(d.cx for d in ins) - min(d.cx for d in ins), max(d.cy for d in ins) - min(d.cy for d in ins))
        path = _path_len(ins)
        night = np.mean([_luma_at(obs, d.t) for d in ins]) < night_thr
        if sid == 18:
            if not night or path < 0.5 or path / max(_disp(ins), 0.05) < 2.0:
                continue
            why = f"night, {_span(ins):.0f}s moving, path {path:.1f} frames, net {_disp(ins):.2f}"
        else:
            if ext > cfg.get("max_extent", 0.45):
                continue
            why = f"stayed {_span(ins):.0f}s within {ext:.2f} of frame"
        out.append(_mk(sid, obs, ins[0].t, ins[-1].t, 0.5 + min(0.3, _span(ins) / 300), why,
                       box=_union_box(ins), tids=[tid], night=bool(night)))
    return out


def rule_count(obs, cfg, sid):
    """Occupancy / crowd: persons per sample inside ROI. Reports one candidate at the peak when count >= min."""
    poly = _poly(cfg)
    default_min = {39: 8, 40: 12, 20: 1, 21: 1, 22: 2, 23: 1, 30: 3}.get(sid, 1)
    need = cfg.get("min_count", default_min)
    pf = obs.per_frame("coco", {"person"})
    counts = {t: sum(1 for d in ds if _in_poly(poly, d.cx, d.box[3])) for t, ds in pf.items()}
    if not counts:
        return []
    ts = sorted(counts)
    hit = [counts[t] >= need for t in ts]
    out = []
    for a, b in runs(ts, hit, 1.5):
        seg = [t for t in ts if a <= t <= b]
        if sid in (39, 40) and b - a < cfg.get("min_sec", 3.0):
            continue
        pk = max(seg, key=lambda t: counts[t])
        mean_c = float(np.mean([counts[t] for t in seg]))
        meta = dict(peak=counts[pk], mean=round(mean_c, 1), density_per_roi=round(counts[pk] / max(_poly_area(poly), 1e-3), 1))
        if sid == 40:   # rally proxy: crowd that is mostly slow-moving
            tr = _persons(obs)
            sp = [_path_len(v) / max(_span(v), 1e-6) for v in tr.values() if _span(v) >= 3]
            meta["median_speed"] = round(float(np.median(sp)), 3) if sp else None
        if sid == 30:   # aggression proxy: close pair + high frame motion
            mot = [obs.motion[i] for i, t in enumerate(obs.times) if a <= t <= b]
            meta["motion"] = round(float(np.mean(mot)), 2) if mot else 0
            if not mot or np.mean(mot) < cfg.get("agg_motion", 6.0):
                continue
        out.append(_mk(sid, obs, a, b, min(0.9, 0.4 + counts[pk] / 30), f"{counts[pk]} persons at peak (mean {mean_c:.1f})",
                       ev=[a, pk, b], **meta))
    return out


# ───────────────────────── objects ─────────────────────────

def static_objects(dets: list[Det], classes: set, radius=0.04, max_gap=6.0):
    """Cluster detections of `classes` by position -> [{cls,cx,cy,t0,t1,dets}]."""
    objs = []
    for d in sorted((x for x in dets if x.cls in classes), key=lambda x: x.t):
        for o in objs:
            if o["cls"] == d.cls and math.hypot(o["cx"] - d.cx, o["cy"] - d.cy) < radius and d.t - o["t1"] <= max_gap:
                o["dets"].append(d); o["t1"] = d.t
                n = len(o["dets"]); o["cx"] += (d.cx - o["cx"]) / n; o["cy"] += (d.cy - o["cy"]) / n
                break
        else:
            objs.append(dict(cls=d.cls, cx=d.cx, cy=d.cy, t0=d.t, t1=d.t, dets=[d]))
    return objs


def _unattended(obs, o, radius=0.15):
    """Seconds of an object's lifetime during which no person is within `radius`."""
    pf = obs.per_frame("coco", {"person"})
    ts = [t for t in (obs.times or sorted({d.t for d in o["dets"]})) if o["t0"] <= t <= o["t1"]]
    if len(ts) < 2:
        return 0.0, ts
    free = [not any(math.hypot(p.cx - o["cx"], p.cy - o["cy"]) < radius for p in pf.get(t, [])) for t in ts]
    step = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.5
    return sum(step for f in free if f), ts


def rule_abandoned(obs, cfg, sid):
    need = cfg.get("abandon_sec", 15.0)
    out = []
    for o in static_objects(obs.dets.get("coco", []), BAGS):
        if len(o["dets"]) < 4 or o["t1"] - o["t0"] < need:
            continue
        un, _ = _unattended(obs, o)
        if un >= need * 0.8:
            out.append(_mk(sid, obs, o["t0"], o["t1"], 0.55, f"{o['cls']} static {o['t1'] - o['t0']:.0f}s, unattended {un:.0f}s",
                           box=_union_box(o["dets"][:5], 0.06), object=o["cls"]))
    return out


def rule_package(obs, cfg, sid):
    """Static bag-like object that appeared while a person was within 0.2 and stayed after they left (>=5s)."""
    out = []
    for o in static_objects(obs.dets.get("coco", []), BAGS):
        if len(o["dets"]) < 3 or o["t1"] - o["t0"] < 5:
            continue
        near_at_start = [p for p in obs.dets.get("coco", []) if p.cls == "person" and abs(p.t - o["t0"]) < 4
                         and math.hypot(p.cx - o["cx"], p.cy - o["cy"]) < 0.25]
        un, _ = _unattended(obs, o, 0.25)
        if near_at_start and un >= 4:
            out.append(_mk(sid, obs, max(0, o["t0"] - 2), o["t1"], 0.4, f"{o['cls']} left at spot after person visit",
                           ev=[o["t0"] - 1, o["t0"] + 1, o["t1"]], box=_union_box(o["dets"][:5], 0.1), object=o["cls"]))
    return out


PET_CLASSES = _taxonomy.group("pet_scenario")   # COCO often calls night-IR cats/pups 'bird'/'sheep' (lake/taxonomy.json)


def _bl(d: Det) -> float:
    """Body length proxy = bbox diagonal (normalised units) so speeds are camera-distance independent."""
    return max(1e-3, math.hypot(d.w, d.h))


def _iou(a: Det, b: Det) -> float:
    x1, y1 = max(a.box[0], b.box[0]), max(a.box[1], b.box[1])
    x2, y2 = min(a.box[2], b.box[2]), min(a.box[3], b.box[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / max(1e-9, a.w * a.h + b.w * b.h - i)


def _motion_blobs(obs, animals_by_t, cfg):
    """Fallback for animals YOLO misses: frame-diff blobs (small, outside any animal box) near animals.
    Returns {t: [(cx, cy, area)]} for sampled frames where >=1 animal is visible within +-1s."""
    out, prev = {}, None
    near = cfg.get("blob_near", 0.35)
    ats = sorted(animals_by_t)
    for t, g0 in gray_frames(obs, cfg.get("max_seconds")):
        g = cv2.GaussianBlur(g0, (5, 5), 0)
        if prev is not None:
            ref = [d for tt in ats if abs(tt - t) <= 1.0 for d in animals_by_t[tt]]
            if ref:
                m = (cv2.absdiff(g, prev) > cfg.get("blob_thr", 28)).astype(np.uint8)
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                n, _, st, cen = cv2.connectedComponentsWithStats(m)
                H, W = g.shape
                blobs = []
                for i in range(1, n):
                    area = st[i, cv2.CC_STAT_AREA] / (H * W)
                    if not (0.0004 <= area <= 0.03):
                        continue
                    cx, cy = cen[i][0] / W, cen[i][1] / H
                    if any(d.box[0] <= cx <= d.box[2] and d.box[1] <= cy <= d.box[3] for d in ref):
                        continue   # already explained by a detection
                    if min(math.hypot(cx - d.cx, cy - d.cy) for d in ref) <= near:
                        blobs.append((cx, cy, area))
                if blobs:
                    out[t] = blobs
        prev = g
    return out


def rule_animal(obs, cfg, sid):
    """48: any wild-ish animal visible >=2s.
    17 (pet distress/unusual activity): body-length-normalised events, merged into <=20s windows:
      interaction  >=2 animals overlapping/touching with high relative motion (or crowding within 1 body length)
      burst        peak speed (p90) >= 3x median and >= 1.5 body-lengths/s
      stillness    median speed < 0.05 BL/s for >= still_sec while lying/flat
      unseen       frame-diff blobs near animals that no detection explains (small undetected animal)
    Thresholds are generic (body lengths), not tuned to one clip; all in cfg."""
    if sid == 48:
        out = []
        for tid, tr in obs.tracks("coco", ANIMALS).items():
            if _span(tr) >= 2.0 and len(tr) >= 3:
                out.append(_mk(sid, obs, tr[0].t, tr[-1].t, 0.5, f"{tr[0].cls} visible {_span(tr):.0f}s", box=_union_box(tr), tids=[tid]))
        return out

    dets = [d for d in obs.dets.get("coco", []) if d.cls in PET_CLASSES and d.conf >= cfg.get("pet_conf", 0.3)]
    if not dets:
        return []
    by_t = defaultdict(list)
    for d in dets:
        by_t[d.t].append(d)
    ev = []   # (kind, t0, t1, score, box, peak_t, times, text)
    blob_ev = []
    # 1) interaction
    inter_t, boxes_t = [], {}
    rel_gate = cfg.get("inter_min_motion", 0.5)     # BL/s: either animal moving
    tr_all = relink(dets, 0.25, 3.0)
    speed_at = {}
    for tr in tr_all.values():
        for a, b in zip(tr, tr[1:]):
            speed_at[(id(b))] = math.hypot(b.cx - a.cx, b.cy - a.cy) / max(1e-3, b.t - a.t) / _bl(b)
    for t, ds in by_t.items():
        best = None
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                a, b = ds[i], ds[j]
                dist = math.hypot(a.cx - b.cx, a.cy - b.cy) / ((_bl(a) + _bl(b)) / 2)
                if _iou(a, b) > 0.03 or dist < cfg.get("inter_dist_bl", 1.0):
                    mv = max(speed_at.get(id(a), 0), speed_at.get(id(b), 0))
                    if best is None or dist < best[0]:
                        best = (dist, a, b, mv)
        if best:
            inter_t.append(t); boxes_t[t] = (best[1], best[2], best[3])
    for a, b in runs(inter_t, [True] * len(inter_t), 3.0):
        seg = [t for t in inter_t if a <= t <= b]
        mot = float(np.mean([boxes_t[t][2] for t in seg]))
        if len(seg) >= cfg.get("inter_min_frames", 2) and mot >= rel_gate * 0.4:
            pk = max(seg, key=lambda t: boxes_t[t][2])
            bx = _union_box([x for t in seg for x in boxes_t[t][:2]], 0.03)
            ev.append(("interaction", a, b, min(0.9, 0.5 + 0.1 * len(seg) ** 0.5 + 0.1 * min(mot, 2)), bx, pk, seg,
                       f"{len(seg)} samples with >=2 animals touching/crowded, mean motion {mot:.1f} BL/s"))
    # 2) burst + 3) stillness per relinked track
    for tid, tr in tr_all.items():
        if len(tr) < 4:
            continue
        sp = np.array([math.hypot(b.cx - a.cx, b.cy - a.cy) / max(1e-3, b.t - a.t) / _bl(b) for a, b in zip(tr, tr[1:])])
        med, p90 = float(np.median(sp)), float(np.percentile(sp, 90))
        if p90 >= cfg.get("burst_bl", 1.5) and p90 >= cfg.get("burst_ratio", 3.0) * max(med, 0.1):
            i = int(np.argmax(sp))
            ev.append(("burst", tr[max(0, i - 1)].t, tr[min(len(tr) - 1, i + 2)].t, min(0.8, 0.35 + p90 / 8),
                       _union_box(tr[max(0, i - 1): i + 3], 0.04), tr[i + 1].t, [tr[i].t, tr[i + 1].t],
                       f"sudden burst {p90:.1f} BL/s vs median {med:.2f}"))
        if _span(tr) >= cfg.get("still_sec", 20.0) and med < cfg.get("still_bl", 0.05) and np.mean([d.w / d.h > 1.0 for d in tr]) > 0.5:
            ev.append(("stillness", tr[0].t, tr[-1].t, 0.35, _union_box(tr), tr[len(tr) // 2].t, [tr[0].t, tr[-1].t],
                       f"lying/flat and still {_span(tr):.0f}s (median {med:.3f} BL/s)"))
    # 4) undetected small animal fallback
    if cfg.get("motion_fallback", True):
        blobs = _motion_blobs(obs, by_t, cfg)
        bt = sorted(blobs)
        heavy = [t for t in bt if len(blobs[t]) >= cfg.get("blob_min", 2)]
        for a, b in runs(heavy, [True] * len(heavy), 3.0):
            seg = [t for t in heavy if a <= t <= b]
            if len(seg) >= cfg.get("blob_frames", 3):
                pts = [(x, y) for t in seg for x, y, _ in blobs[t]]
                bx = [max(0, min(p[0] for p in pts) - .05), max(0, min(p[1] for p in pts) - .05), min(1, max(p[0] for p in pts) + .05), min(1, max(p[1] for p in pts) + .05)]
                blob_ev.append(("unseen_motion", a, b, 0.0, bx, seg[len(seg) // 2], seg,
                                f"{len(seg)} samples of unexplained small motion blobs next to animals (possible undetected small animal)"))
    # The blob fallback is noisy on its own (limbs, tails, bedding move too: measured on benign cat/dog clips),
    # so it only corroborates an interaction/burst/stillness event that overlaps in time; never a standalone candidate.
    real = list(ev)
    for b_ev in blob_ev:
        ov = [e for e in real if e[1] - 3 <= b_ev[2] and b_ev[1] <= e[2] + 3]
        if ov:
            lo, hi = min(e[1] for e in ov) - 3, max(e[2] for e in ov) + 3
            seg = [t for t in b_ev[6] if lo <= t <= hi]
            if seg:
                ev.append(("unseen_motion", seg[0], seg[-1], 0.0, b_ev[4], seg[len(seg) // 2], seg,
                           f"{len(seg)} samples of unexplained small motion blobs near animals (possible undetected small animal)"))
    if not [e for e in ev if e[0] != "unseen_motion"]:
        return []
    # merge overlapping events (gap<=4s) and cap windows at 20s
    ev.sort(key=lambda e: e[1])
    groups = []
    for e in ev:
        if groups and e[1] - groups[-1][-1][2] <= 4.0 or (groups and e[1] <= max(x[2] for x in groups[-1])):
            groups[-1].append(e)
        else:
            groups.append([e])
    out = []
    for g in groups:
        times = sorted({t for e in g for t in e[6]} | {e[5] for e in g})
        t0, t1 = min(e[1] for e in g), max(e[2] for e in g)
        chunks = [(t0, t1)] if t1 - t0 <= 20 else [(x, min(t1, x + 20)) for x in np.arange(t0, t1, 20)]
        for c0, c1 in chunks:
            ts = [t for t in times if c0 <= t <= c1] or [c0, c1]
            sub = [e for e in g if e[2] >= c0 and e[1] <= c1]
            if not sub:
                continue
            q = [ts[int(round(f * (len(ts) - 1)))] for f in (0.0, 0.34, 0.67, 1.0)]
            kinds = sorted({e[0] for e in sub})
            bx = _union_box([Det(0, "x", 1, tuple(e[4]), 0) for e in sub], 0.0)
            sc = max(e[3] for e in sub) + 0.05 * (len(kinds) - 1)
            sc = min(sc, 0.95)
            bt = {f"{t:.2f}": _union_box([boxes_t[t][0], boxes_t[t][1]], 0.0) for t in boxes_t if c0 <= t <= c1}
            out.append(_mk(sid, obs, c0, c1, sc, "; ".join(e[7] for e in sub)[:240], ev=q, box=bx,
                           kinds=kinds, frames_plus_crop=True, boxes_t=bt))
    return out


def rule_stove(obs, cfg, sid):
    """Oven/microwave visible AND (flame/fire detected OR no person present for >= `unattended_sec`)."""
    oven = [d for d in obs.dets.get("coco", []) if d.cls in ("oven", "microwave")]
    if not oven or not obs.times:
        return []
    ts = [t for t in obs.times]
    pf = obs.per_frame("coco", {"person"})
    fire = [d for d in obs.dets.get("fire", []) if d.cls.lower() == "fire" and d.conf >= 0.4]
    need = cfg.get("unattended_sec", 30.0)
    out = []
    if fire:
        out.append(_mk(sid, obs, fire[0].t, fire[-1].t, 0.5, "appliance in view with flame detection", box=_union_box(fire[:5]), fire_dets=len(fire)))
    empty = [t for t in ts if t not in pf]
    for a, b in runs(ts, [t not in pf for t in ts], 2.0):
        if b - a >= need:
            out.append(_mk(sid, obs, a, b, 0.3, f"oven/stove in view, nobody present for {b - a:.0f}s (state of burners unknown)",
                           box=_best_box(oven)))
            break
    return out


# ───────────────────────── fire / smoke / sparks / explosion ─────────────────────────

def rule_fire(obs, cfg, sid):
    """Fire/smoke detector hits: >=3 hits within a window, conf>=0.4. 15 (overheating) -> smoke only."""
    min_conf = cfg.get("fire_conf", 0.4)
    hits = [d for d in obs.dets.get("fire", []) if d.conf >= min_conf and (sid != 15 or d.cls.lower() == "smoke")]
    if len(hits) < cfg.get("min_hits", 3):
        return []
    ts = sorted({d.t for d in hits})
    out = []
    for a, b in runs(ts, [True] * len(ts), 2.5):
        seg = [d for d in hits if a <= d.t <= b]
        if len({d.t for d in seg}) < 2 and len(seg) < 3:
            continue
        kinds = sorted({d.cls.lower() for d in seg})
        best = max(seg, key=lambda d: d.conf)
        out.append(_mk(sid, obs, a, b, best.conf, f"{'/'.join(kinds)} detected in {len({d.t for d in seg})} samples (max conf {best.conf:.2f})",
                       ev=[a, best.t, b], box=_union_box(seg[:10]), classes=kinds))
    return out


def rule_flash(obs, cfg, sid):
    """14 sparks: small bright transient (<2% frame). 38 explosion/firework: large transient (>=6%) or fire detector at night."""
    fl = get_flash(obs, cfg.get("max_seconds"))
    sel = [f for f in fl if (f["area"] <= 0.02 if sid == 14 else f["area"] >= cfg.get("flash_area", 0.06))]
    out = []
    if sid == 38:
        night = np.mean(obs.luma) < 90 if obs.luma else False
        for f in [f for f in obs.dets.get("fire", []) if f.conf >= 0.5 and f.w * f.h > 0.03][:1]:
            out.append(_mk(sid, obs, f.t, f.t + 1, f.conf, "large fire/smoke region", box=list(f.box)))
        _ = night
    ts = [f["t"] for f in sel]
    for a, b in runs(ts, [True] * len(ts), 1.0):
        seg = [f for f in sel if a <= f["t"] <= b]
        pk = max(seg, key=lambda f: f["area"])
        out.append(_mk(sid, obs, a, b + 0.5, 0.4, f"{len(seg)} flash frames, peak area {pk['area']:.3f}", ev=[max(0, a - 0.3), pk["t"], b + 0.3],
                       box=pk["box"] if sid == 14 else None, peak_area=pk["area"]))
    return _dedupe(out, 1.0)


# ───────────────────────── vehicles ─────────────────────────

def _veh(obs, minlen=1.5):
    return {k: v for k, v in obs.tracks("coco", VEHICLES - {"bicycle"}).items() if len(v) >= 3 and _span(v) >= minlen}


def _speed(tr):  # frame-widths per second, robust (median of step speeds)
    sp = [math.hypot(b.cx - a.cx, b.cy - a.cy) / max(1e-3, b.t - a.t) for a, b in zip(tr, tr[1:])]
    return float(np.median(sp)) if sp else 0.0


def rule_speed(obs, cfg, sid):
    ppm = cfg.get("px_per_meter")      # pixels (at original width) per metre at the road plane
    limit = cfg.get("speed_limit_kmh", 60.0)
    rel = cfg.get("rel_speed", 0.25)   # uncalibrated: frame widths per second
    W = obs.size[0] or 1920
    out = []
    for tid, tr in _veh(obs).items():
        if _disp(tr) < 0.1:
            continue
        s = _speed(tr)
        if ppm:
            kmh = s * W / ppm * 3.6
            if kmh > limit:
                out.append(_mk(sid, obs, tr[0].t, tr[-1].t, 0.6, f"~{kmh:.0f} km/h > {limit:.0f}", box=_union_box(tr), tids=[tid], kmh=round(kmh), calibrated=True))
        elif s > rel:
            out.append(_mk(sid, obs, tr[0].t, tr[-1].t, 0.35, f"fast vs scene: {s:.2f} frame-widths/s (uncalibrated)", box=_union_box(tr), tids=[tid], rel_speed=round(s, 3), calibrated=False))
    return out


def rule_wrongway(obs, cfg, sid):
    lane = cfg.get("lane_direction")
    trs = {k: v for k, v in _veh(obs).items() if _disp(v) >= 0.1}
    vecs = {k: np.array([v[-1].cx - v[0].cx, v[-1].cy - v[0].cy]) for k, v in trs.items()}
    vecs = {k: v / (np.linalg.norm(v) + 1e-9) for k, v in vecs.items()}
    inferred = False
    if lane:
        ref = np.array(lane, float); ref /= np.linalg.norm(ref) + 1e-9
    else:
        if len(vecs) < cfg.get("min_tracks", 4):
            return []
        m = np.mean(list(vecs.values()), axis=0)
        if np.linalg.norm(m) < 0.5:
            return []   # no dominant flow (two-way road): cannot infer legal direction
        ref = m / np.linalg.norm(m); inferred = True
    out = []
    for k, v in vecs.items():
        if float(v @ ref) < -0.5:
            tr = trs[k]
            out.append(_mk(sid, obs, tr[0].t, tr[-1].t, 0.5 if lane else 0.3, "moves against " + ("configured lane direction" if lane else "dominant traffic flow (inferred)"),
                           box=_union_box(tr), tids=[k], inferred_direction=inferred))
    return out


def rule_parking(obs, cfg, sid):
    need = cfg.get("park_sec", 10.0)
    slots = cfg.get("slots")   # list of polygons
    parked = []
    for tid, tr in obs.tracks("coco", VEHICLES - {"bicycle"}).items():
        if len(tr) >= 3 and _span(tr) >= need and _disp(tr) < 0.03:
            if slots is None or any(_in_poly(np.array(s, np.float32), tr[0].cx, tr[0].cy) for s in slots):
                parked.append(tr)
    if not parked:
        return []
    t0 = min(p[0].t for p in parked); t1 = max(p[-1].t for p in parked)
    return [_mk(sid, obs, t0, t1, 0.6, f"{len(parked)} stationary vehicles" + (f" of {len(slots)} slots" if slots else ""),
                ev=[t0, (t0 + t1) / 2, t1], occupied=len(parked), total_slots=len(slots) if slots else None,
                boxes=[_union_box(p[:3]) for p in parked[:12]])]


def rule_vehicle_type(obs, cfg, sid):
    out = []
    for tid, tr in obs.tracks("coco", VEHICLES).items():
        if len(tr) >= 3:
            votes = defaultdict(int)
            for d in tr:
                votes[d.cls] += 1
            cls = max(votes, key=votes.get)
            big = max(tr, key=lambda d: d.w * d.h)
            out.append(_mk(sid, obs, tr[0].t, tr[-1].t, 0.6, f"COCO class '{cls}'", ev=[big.t], box=_union_box([big], 0.02), tids=[tid], coco_class=cls))
    return out


def rule_anpr(obs, cfg, sid):
    from vitasense.detectors import ocr
    if ocr.backend() == "none":
        return []
    tr = sorted(_veh(obs, 1.0).items(), key=lambda kv: -max(d.w * d.h for d in kv[1]))[: cfg.get("max_vehicles", 6)]
    out = []
    for tid, v in tr:
        big = max(v, key=lambda d: d.w * d.h)
        if big.w < cfg.get("min_vehicle_w", 0.08):
            continue
        fr = grab_frame(obs.video_path, big.t, max_side=2000)
        if fr is None:
            continue
        H, W = fr.shape[:2]
        x1, y1, x2, y2 = [int(a) for a in (big.box[0] * W, big.box[1] * H, big.box[2] * W, big.box[3] * H)]
        plates = ocr.read_plates(fr[max(0, y1):y2, max(0, x1):x2])
        if plates:
            out.append(_mk(sid, obs, v[0].t, v[-1].t, plates[0][1] * 0.7, f"OCR text {plates[0][0]!r}", ev=[big.t], box=list(big.box),
                           tids=[tid], plate=plates[0][0], ocr_conf=plates[0][1]))
    return out


def _gap(a: Det, b: Det) -> float:
    dx = max(0, max(a.box[0], b.box[0]) - min(a.box[2], b.box[2]))
    dy = max(0, max(a.box[1], b.box[1]) - min(a.box[3], b.box[3]))
    return math.hypot(dx, dy)


def rule_proximity(obs, cfg, sid):
    """43/42: person within `near` (frame fraction) of a truck/car/bus AND closing, or in `danger_roi` (42)."""
    near = cfg.get("near", 0.03)
    pf = obs.per_frame("coco", {"person"}); vf = obs.per_frame("coco", {"truck", "car", "bus"})
    ts = sorted(set(pf) & set(vf))
    hist: dict = {}
    out, hit_ts = [], []
    for t in ts:
        best = min(((_gap(p, v), p, v) for p in pf[t] for v in vf[t]), key=lambda x: x[0], default=None)
        if best:
            hist[t] = best
            prev = [hist[s][0] for s in ts if s < t and t - s <= 2.0 and s in hist]
            if best[0] < near and (not prev or best[0] <= min(prev) + 0.005):
                hit_ts.append(t)
    for a, b in runs(hit_ts, [True] * len(hit_ts), 2.0):
        g, p, v = min((hist[t] for t in hit_ts if a <= t <= b), key=lambda x: x[0])
        out.append(_mk(sid, obs, a, b, 0.5, f"person within {g:.3f} of {v.cls} and not receding", box=_union_box([p, v]),
                       vehicle_class=v.cls, note="forklifts are not a COCO class; any truck/car/bus counts"))
    if sid == 42 and cfg.get("danger_roi"):
        poly = _poly(cfg, "danger_roi")
        for tid, tr in _persons(obs).items():
            ins = [d for d in tr if _in_poly(poly, d.cx, d.box[3])]
            if len(ins) >= 2:
                out.append(_mk(sid, obs, ins[0].t, ins[-1].t, 0.55, "person inside configured danger zone", box=_union_box(ins), tids=[tid]))
    return out


# ───────────────────────── PPE ─────────────────────────

def rule_ppe(obs, cfg, sid):
    """Person without helmet (or vest) in samples where the PPE model proves this is a PPE context.
    Requires >=1 PPE item detected anywhere in the clip; otherwise returns [] (never flag generic scenes)."""
    ppe = obs.dets.get("ppe", [])
    if not any(d.cls.lower() in ("helmet", "vest") and d.conf >= 0.4 for d in ppe):
        return []
    need = cfg.get("required", ["helmet", "vest"])
    by_t = defaultdict(list)
    for d in ppe:
        if d.conf >= 0.35:
            by_t[d.t].append(d)
    out = []
    for tid, tr in _persons(obs).items():
        tr = [d for d in tr if d.h >= 0.12]
        if len(tr) < 3:
            continue
        miss = defaultdict(int)
        for p in tr:
            items = by_t.get(p.t, [])
            for r in need:
                ok = any(i.cls.lower() == r and p.box[0] - 0.02 <= i.cx <= p.box[2] + 0.02 and p.box[1] - 0.05 <= i.cy <= p.box[3] for i in items)
                if not ok:
                    miss[r] += 1
        bad = [r for r in need if miss[r] / len(tr) >= 0.8]
        if bad:
            out.append(_mk(sid, obs, tr[0].t, tr[-1].t, 0.5, f"no {'/'.join(bad)} detected on person in {len(tr)} samples",
                           box=_best_box(tr), tids=[tid], missing=bad))
    return out


def _hr_weapon_obs(obs, cfg):
    """Person-anchored high-res weapon observations (scenarios/weapon_hr.py) or None. Runs the pass lazily when the cached
    observations predate it (cfg weapon_hr_lazy, needs a readable video); cfg weapon_hr=False switches the whole path off."""
    if not cfg.get("weapon_hr", True):
        return None
    if "weapon_hr" not in obs.done:
        import os
        if not cfg.get("weapon_hr_lazy", True) or not os.path.exists(str(obs.video_path)):
            return None
        from . import weapon_hr as WH
        WH.run_pass(obs, None, cfg.get("max_seconds"), cfg)
    return obs.extras.get("weapon_hr")


def _hr_weapon_flags(obs, cfg, sid, hr):
    from . import flags as F
    from . import weapon_hr as WH
    out = []
    for f in WH.hr_flags(hr["hits"], hr["persons"], {k: v for k, v in cfg.items() if k in WH.FLAG_DEFAULTS}):
        sc = {"probable": 0.7, "possible": 0.4}[f["tier"]] + 0.2 * f["max_conf"]
        pb, gb = f["pbox"], f["box"]
        box = [max(0.0, min(pb[0], gb[0]) - 0.01), max(0.0, min(pb[1], gb[1]) - 0.01), min(1.0, max(pb[2], gb[2]) + 0.01), min(1.0, max(pb[3], gb[3]) + 0.01)]
        out.append(_mk(sid, obs, f["start"], f["end"], sc, f"{F.WEAPON_FLAG_LABEL[f['tier']]}: {f['why']}", box=box, tids=[f["tid"]],
                       detector="weapon_hr", detector_conf=f["max_conf"], mode="tiered_hr", tier=f["tier"], flag_only=True,
                       flag_label=F.WEAPON_FLAG_LABEL[f["tier"]], hits=f["votes"], ctx_votes=f["votes"], static_rejected=f["n_static"],
                       gun_box=gb))
    return out


# Tuned for the fine-tuned detector on held-out VAL-scene clips (every val clip with a real gun had >=5 votes in 3 s at max conf >= 0.77;
# test-scene negatives with 5+ votes stayed below 0.75): probable = >=5 votes and conf >= 0.75, 'possible' is switched off (min votes 99): on held-out clips it was 4 true / 7 false flags. A lone hit never flags.
def ft_flag_cfg() -> dict:
    """Temporal-vote / hand-zone settings of the fine-tuned gun detector flags (vitasense/tuning.json "weapon_ft_flags")."""
    return _tuning.section("weapon_ft_flags")


def _ft_weapon_flags(obs, cfg, sid):
    """Fine-tuned full-frame gun detector (observations.run_weapon_ft) -> tiered flags (same temporal voting and hand-zone context
    as the legacy path, thresholds tuning.json weapon_ft_flags). None when the weights are missing / cfg weapon_ft=False."""
    from . import flags as F
    from . import observations as O
    if not cfg.get("weapon_ft", True) or not O.weapon_ft_available():
        return None
    if "weapon_ft" not in obs.done:
        import os
        if not os.path.exists(str(obs.video_path)):
            return None
        O.run_weapon_ft(obs, None, cfg.get("max_seconds"))
    persons = [d for d in obs.dets.get("coco", []) if d.cls == "person"]
    fc = {**ft_flag_cfg(), **{k: v for k, v in cfg.items() if k in F.DEFAULTS}}
    from . import enabled as _en
    labels = dict(F.WEAPON_FLAG_LABEL)
    if _en.is_alert_unvalidated(sid):       # shown as an alert with the Unvalidated badge, not as a hidden low-confidence flag
        labels = {"possible": "POSSIBLE WEAPON (unvalidated alert)", "probable": "PROBABLE WEAPON (unvalidated alert)"}
    from vitasense.alerts.boxes import _timeline
    out = []
    for f in F.weapon_flags(obs.dets.get("weapon_ft", []), persons, fc):
        sc = {"probable": 0.7, "possible": 0.4}[f["tier"]] + 0.2 * f["max_conf"]
        per_t: dict = {}                    # the gun box at every sample time of the flag (the person moves, a single static box would drift off the gun)
        for d in obs.dets.get("weapon_ft", []):
            if f["start"] - 1e-6 <= d.t <= f["end"] + 1e-6 and d.conf >= fc["vote_conf"]:
                if d.t not in per_t or d.conf > per_t[d.t][0][2]:
                    per_t[d.t] = [(d.box, 0, d.conf)]
        tl = _timeline({t: [(b, tid) for b, tid, _ in v] for t, v in per_t.items()}, f["start"], f["end"], 1.0 / max(obs.sample_fps, 2.0), "gun") if per_t else []
        out.append(_mk(sid, obs, f["start"], f["end"], sc, f"{labels[f['tier']]}: {f['why']}", box=f["box"], bbox_timeline=tl,
                       detector="weapon_ft", detector_conf=f["max_conf"], mode="tiered_ft", tier=f["tier"], flag_only=True,
                       flag_label=labels[f["tier"]], hits=f["votes"], ctx_votes=f["ctx_votes"], gun_box=f["box"]))
    return out


def _rule_weapon_tiered(obs, cfg, sid):
    """Default: confidence-tiered 'possible/probable weapon' FLAGS (scenarios/flags.py): temporal voting + hand-zone context.
    Candidates are flag_only; the verifier turns them into verdict 'flag' (never a validated alert).
    Two sources: the legacy full-frame specialist hits (flags.weapon_flags) and the small-object person-anchored pass
    (weapon_hr.hr_flags). cfg weapon_hr_mode: 'union' (default: both), 'replace' (hr only when its pass exists), 'off' (legacy only)."""
    from . import flags as F
    mode = cfg.get("weapon_hr_mode", "union")
    hr = None if mode == "off" else _hr_weapon_obs(obs, cfg)
    out = []
    if hr is not None:
        out += _hr_weapon_flags(obs, cfg, sid, hr)
    ft = None if mode == "off" else _ft_weapon_flags(obs, cfg, sid)
    if ft is not None:          # the fine-tuned detector supersedes the legacy full-frame specialist (AP 0.96 vs 0.29 on held-out frames)
        out += ft
    elif hr is None or mode != "replace":
        # person context: COCO persons, plus the specialist weapon model's own 'person' class (it sees dark/low-res people COCO misses)
        persons = [d for d in obs.dets.get("coco", []) if d.cls == "person"] + [d for d in obs.dets.get("weapon", []) if d.cls.lower() == "person"]
        for f in F.weapon_flags(obs.dets.get("weapon", []), persons, {k: v for k, v in cfg.items() if k in F.DEFAULTS}):
            sc = {"probable": 0.7, "possible": 0.4}[f["tier"]] + 0.2 * f["max_conf"]
            out.append(_mk(sid, obs, f["start"], f["end"], sc, f"{F.WEAPON_FLAG_LABEL[f['tier']]}: {f['why']}", box=f["box"],
                           detector="weapon", detector_conf=f["max_conf"], mode="tiered", tier=f["tier"], flag_only=True,
                           flag_label=F.WEAPON_FLAG_LABEL[f["tier"]], hits=f["votes"], ctx_votes=f["ctx_votes"]))
    return sorted(out, key=lambda c: c.start_ts)


def rule_weapon(obs, cfg, sid):
    """Specialist weapon detector (weights/weapon_yolov8_cctv.pt) with temporal persistence.
    strict (default): conf >= weapon_conf (0.5), >= weapon_min_hits (3) distinct sample times spanning >= weapon_min_span (1.0 s).
    weapon_mode='flag_any': any single confirmed hit (conf >= weapon_any_conf, default 0.6) is flagged (more recall, less precision).
    The CLIP verifier (verifier.py) then has to agree before an alert is emitted."""
    if cfg.get("weapon_mode", "tiered") == "tiered":
        return _rule_weapon_tiered(obs, cfg, sid)
    flag_any = cfg.get("weapon_mode", "strict") == "flag_any"
    conf = cfg.get("weapon_any_conf", 0.6) if flag_any else cfg.get("weapon_conf", 0.5)
    hits = sorted([d for d in obs.dets.get("weapon", []) if d.cls.lower() == "weapon" and d.conf >= conf], key=lambda d: d.t)
    min_hits, min_span = (1, 0.0) if flag_any else (cfg.get("weapon_min_hits", 3), cfg.get("weapon_min_span", 1.0))
    out = []
    ts = [d.t for d in hits]
    for a, b in runs(ts, [True] * len(ts), 2.0):
        seg = [d for d in hits if a <= d.t <= b]
        n = len({d.t for d in seg})
        if n >= min_hits and (b - a) >= min_span:
            best = max(seg, key=lambda d: d.conf)
            out.append(_mk(sid, obs, a, b, best.conf, f"weapon detector hits {n} over {b - a:.1f}s, max conf {best.conf:.2f}",
                           ev=[a, best.t, b], box=_union_box([best], 0.1), hits=n, span=round(b - a, 2),
                           detector="weapon", detector_conf=round(best.conf, 3), mode="flag_any" if flag_any else "strict"))
    return out


# ───────────────────────── door / window state ─────────────────────────

def rule_door(obs, cfg, sid):
    """State change inside ROI: patch differs from baseline (median of first 5 samples) by > thr for >=3 samples with no person overlapping."""
    poly = _poly(cfg)
    thr = cfg.get("door_thr", 18.0)
    pf = obs.per_frame("coco", {"person"})
    patches, ts = [], []
    for t, g in gray_frames(obs, cfg.get("max_seconds")):
        H, W = g.shape[:2]
        if poly is not None:
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [(poly * [W, H]).astype(np.int32)], 255)
            ys, xs = np.nonzero(m)
            p = cv2.resize(g[ys.min():ys.max() + 1, xs.min():xs.max() + 1], (48, 48))
        else:
            p = cv2.resize(g, (48, 48))
        covered = any(_in_poly(poly, d.cx, d.cy) or (poly is None and d.w * d.h > 0.1) for d in pf.get(t, []))
        if not covered:
            patches.append(p.astype(np.float32)); ts.append(t)
    if len(patches) < 8:
        return []
    base = np.median(np.stack(patches[:5]), axis=0)
    ch = [float(np.abs(p - base).mean()) for p in patches]
    flags = [c > thr for c in ch]
    out = []
    for a, b in runs(ts, flags, 1.0):
        if sum(1 for t, f in zip(ts, flags) if f and a <= t <= b) >= 3:
            out.append(_mk(sid, obs, max(0, a - 2), b, 0.45, f"ROI changed vs. baseline (mean abs diff {max(ch):.0f})", ev=[ts[0], a, b],
                           default_roi=poly is None))
            break
    return out


# ───────────────────────── audio ─────────────────────────

def rule_audio(obs, cfg, sid):
    from vitasense.detectors import audio_events as ae
    if "audio" in obs.extras:          # precomputed by the shared pass (audio decoded + analysed once per video)
        ev = obs.extras["audio"]
        if ev is None:
            return []
    else:
        y, sr = ae.load_audio(obs.video_path)
        if y is None:
            return []
        ev = dict(cry=ae.cry_events(y, sr), glass=ae.glass_break_events(y, sr))
    out = []
    if sid == 9:
        for e in ev["cry"]:
            out.append(_mk(sid, obs, e["start"], e["end"], 0.3, f"sustained high-pitched voiced audio (f0~{e['f0']:.0f} Hz)", audio=True))
    else:
        for e in ev["glass"]:
            out.append(_mk(sid, obs, max(0, e["t"] - 0.5), e["t"] + 1.0, 0.35, f"loud broadband high-centroid transient ({e['centroid']:.0f} Hz)", ev=[e["t"]], audio=True))
    return out


def rule_gunshot(obs, cfg, sid):
    """Reuses detectors.GunshotDetector (audio onset + visual flash fusion)."""
    res = obs.extras["gunshot"] if "gunshot" in obs.extras else compute_gunshot(obs.video_path)
    out = []
    for ev in res.get("events", []):
        t = ev["timestamp_sec"]
        out.append(_mk(sid, obs, max(0, t - 0.5), t + 1.0, ev["fusion_conf"], f"{ev.get('type', 'gunshot')} audio={ev['audio_conf']} visual={ev['visual_conf']}",
                       ev=[max(0, t - 0.2), t, t + 0.4], audio=res.get("audio_available", False)))
    return out


# ───────────────────────── no-detector scenarios ─────────────────────────

def rule_no_detector(obs, cfg, sid):
    """Scenarios with no detector or physical signal (gas leak, ergonomics, blackout...): nothing can be verified
    without a general vision-language model, so they never produce candidates."""
    return []


_GUNSHOT = None


def compute_gunshot(video_path: str) -> dict:
    """GunshotDetector.detect with a process-wide detector (CLIP is loaded once, not per video)."""
    global _GUNSHOT
    if _GUNSHOT is None:
        from vitasense.detectors.gunshot_detector import AudioVisualGunshotDetector
        _GUNSHOT = AudioVisualGunshotDetector()
    return _GUNSHOT.detect(video_path)


def compute_audio_events(video_path: str):
    """{'cry': [...], 'glass': [...]} from ONE audio decode, or None when the clip has no audio."""
    from vitasense.detectors import audio_events as ae
    y, sr = ae.load_audio(video_path)
    if y is None:
        return None
    return ae.compute_events(y, sr)


def side_worker(video_path: str) -> dict:
    """Audio events + gunshot detection for one video; runs in a helper PROCESS (no GIL / MPS contention with
    the GPU passes). Never raises."""
    out = {}
    try:
        import torch
        torch.set_num_threads(2)
    except Exception:
        pass
    try:
        out["audio"] = compute_audio_events(video_path)
    except Exception:
        out["audio"] = None
    try:
        out["gunshot"] = compute_gunshot(video_path)
    except Exception as e:
        out["gunshot"] = {"events": [], "audio_available": False, "error": str(e)}
    return out
