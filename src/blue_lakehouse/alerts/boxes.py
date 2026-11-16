"""Evidence boxes for alerts, derived from cached observations (no VLM, no new model passes).

derive_box(obs, sid, t0, t1) -> {"bbox", "bbox_timeline", "bbox_source", "bbox_note"}
  bbox          normalised [x1,y1,x2,y2] (the peak / most relevant evidence region)
  bbox_timeline [{start_ts,end_ts,bbox,label,track_id}] (same shape as lake.service; overlapping entries
                = several boxes drawn at once, e.g. one per person)
  bbox_source   detector    person/fire box from the detector passes
                flash       bright-transient region (flash_scan)
                roi_diff    region that changed vs. a baseline / previous frames
                motion      person with the largest motion
                fallback_full_frame  nothing visible: whole frame, FLAGGED (audit these)
"""
from __future__ import annotations

import math

import cv2
import numpy as np

FULL = [0.0, 0.0, 1.0, 1.0]
SOURCES = ("detector", "flash", "roi_diff", "motion", "rule", "fallback_full_frame")
_DOOR = {4}
_FIRE = {11, 13, 15, 38, 45}
_AUDIO = {9, 36, 37}


def _clip(b, pad=0.0):
    return [round(max(0.0, min(1.0, float(v))), 4) for v in (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)]


def _union(boxes, pad=0.02):
    return _clip([min(b[0] for b in boxes), min(b[1] for b in boxes),
                  max(b[2] for b in boxes), max(b[3] for b in boxes)], pad)


def _area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def _step(obs):
    ts = sorted(obs.times)
    return float(np.median(np.diff(ts))) if len(ts) > 2 else 0.5


def _timeline(per_t: dict, t0: float, t1: float, dt: float, label: str):
    """per_t: {t: [(box, tid), ...]} -> timeline entries held until the next sample, clamped to [t0,t1]."""
    ts = sorted(per_t)
    out = []
    for i, t in enumerate(ts):
        a = t0 if i == 0 else t - dt / 2
        b = t1 if i == len(ts) - 1 else ts[i + 1] - dt / 2
        for box, tid in per_t[t]:
            out.append({"start_ts": round(max(a, 0), 2), "end_ts": round(max(b, a + 0.1), 2),
                        "bbox": _clip(box), "label": label, "track_id": int(tid)})
    return out


def _window(t0, t1, pad=0.0, min_len=2.0):
    if t1 - t0 < min_len:
        c = (t0 + t1) / 2
        t0, t1 = c - min_len / 2, c + min_len / 2
    return max(0.0, t0 - pad), t1 + pad


def _person_boxes(obs, t0, t1, cls=("person",)):
    pf = obs.per_frame("coco", set(cls))
    return {t: [(d.box, d.tid) for d in ds] for t, ds in pf.items() if t0 <= t <= t1 and ds}


def _gray_in(obs, t0, t1):
    return [(t, g) for t, g in zip(obs.gray_t, obs.gray) if t0 <= t <= t1]


def _largest_region(mask, min_frac=0.0004):
    mask = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    H, W = mask.shape
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = st[i, :4]
    if st[i, cv2.CC_STAT_AREA] < min_frac * H * W:
        return None
    return [x / W, y / H, (x + w) / W, (y + h) / H]


def _diff_box(obs, t0, t1, baseline: bool, thr=28):
    """Region that changed inside the window: vs. a pre-window baseline (door/window) or vs. consecutive frames."""
    fr = _gray_in(obs, t0, t1)
    if len(fr) < 2 and not baseline:
        return None, None
    acc = None
    if baseline:
        pre = _gray_in(obs, max(0, t0 - 4), t0 - 0.25) or [(t, g) for t, g in zip(obs.gray_t, obs.gray)][:5]
        if not pre or not fr:
            return None, None
        base = np.median(np.stack([g for _, g in pre]), axis=0).astype(np.int16)
        diffs = [(t, np.abs(g.astype(np.int16) - base)) for t, g in fr]
    else:
        diffs = [(b[0], np.abs(b[1].astype(np.int16) - a[1].astype(np.int16))) for a, b in zip(fr, fr[1:])]
    if not diffs:
        return None, None
    acc = np.mean([(d > thr).astype(np.float32) for _, d in diffs], axis=0)
    box = _largest_region(acc > 0.3) or _largest_region(acc > 0.1)
    peak_t = max(diffs, key=lambda x: float((x[1] > thr).mean()))[0]
    return box, peak_t


def _flash_box(obs, t0, t1):
    fl = [f for f in (obs.flash or []) if t0 <= f["t"] <= t1 and f.get("box")]
    if not fl:
        return None, None
    pk = max(fl, key=lambda f: f["area"])
    return _clip(pk["box"], 0.03), pk["t"]


def _fire_boxes(obs, t0, t1, min_conf=0.25):
    ds = [d for d in obs.dets.get("fire", []) if t0 <= d.t <= t1 and d.conf >= min_conf]
    per_t: dict = {}
    for d in ds:
        per_t.setdefault(d.t, []).append((d.box, d.tid))
    return per_t, ds


def _motion_person(obs, t0, t1):
    tr = {k: v for k, v in obs.tracks("coco", {"person"}).items()}
    best, bm = None, 0.0
    for k, ds in tr.items():
        seg = [d for d in ds if t0 <= d.t <= t1]
        for a, b in zip(seg, seg[1:]):
            m = math.hypot(b.cx - a.cx, b.cy - a.cy) / max(b.t - a.t, 1e-3)
            if m > bm:
                best, bm = (a, b), m
    return best


def _result(box, tl, src, note=""):
    return {"bbox": box, "bbox_timeline": tl, "bbox_source": src, "bbox_note": note}


def derive_box(obs, sid: int, t0: float, t1: float, label: str = "") -> dict:
    """Best-effort evidence box for the window; never returns a null bbox (worst case flagged full-frame)."""
    dt = _step(obs)
    w0, w1 = _window(t0, t1, 0.25)
    label = label or {20: "person"}.get(sid, "evidence")

    def persons():
        pb = _person_boxes(obs, w0, w1)
        if not pb:
            return None
        pk = max(pb, key=lambda t: len(pb[t]))
        return _result(_union([b for b, _ in pb[pk]]), _timeline(pb, t0, max(t1, t0 + 0.5), dt, "person"), "detector",
                       f"{len(pb[pk])} person(s) at t={pk:.1f}s")

    def fire():
        pf, ds = _fire_boxes(obs, w0, w1)
        if not ds:
            return None
        pk = max(ds, key=lambda d: d.conf * d.w * d.h)
        return _result(_clip(pk.box, 0.02), _timeline(pf, t0, max(t1, t0 + 0.5), dt, pk.cls or "fire"), "detector",
                       f"{pk.cls} conf {pk.conf:.2f} at t={pk.t:.1f}s")

    def flash():
        b, t = _flash_box(obs, *_window(t0, t1, 0.3, 1.0))
        if not b:
            return None
        return _result(b, [{"start_ts": round(t0, 2), "end_ts": round(max(t1, t0 + 0.5), 2), "bbox": b,
                            "label": "flash", "track_id": 0}], "flash", f"bright transient at t={t:.1f}s")

    def diff(baseline):
        b, t = _diff_box(obs, w0, w1, baseline)
        if not b:
            return None
        b = _clip(b, 0.02)
        return _result(b, [{"start_ts": round(t0, 2), "end_ts": round(max(t1, t0 + 0.5), 2), "bbox": b,
                            "label": "change", "track_id": 0}], "roi_diff", f"changed region peak t={t:.1f}s")

    def motion():
        m = _motion_person(obs, w0, w1)
        if not m:
            return None
        b = _clip(m[1].box, 0.02)
        return _result(b, [{"start_ts": round(t0, 2), "end_ts": round(max(t1, t0 + 0.5), 2), "bbox": b,
                            "label": "person", "track_id": int(m[1].tid)}], "motion", "person with largest motion")

    if sid in _DOOR:
        order = [lambda: diff(True), fire, persons, lambda: diff(False)]
    elif sid in _FIRE:
        order = [fire, flash, lambda: diff(False), persons]
    elif sid in _AUDIO:
        order = [flash, motion, lambda: diff(False), fire, persons]
    elif sid in (14,):
        order = [flash, fire, persons]
    else:
        order = [persons, fire, flash, lambda: diff(False)]
    for f in order:
        try:
            r = f()
        except Exception:
            r = None
        if r:
            if r["bbox_source"] in ("roi_diff", "flash") and _area(r["bbox"]) > 0.5:
                r["bbox_note"] += " [weak: box covers >50% of frame, likely global lighting change]"
            return r
    return _result(list(FULL), [], "fallback_full_frame", "no visible evidence found; whole frame (audit)")


def ensure_bbox(alert: dict) -> dict:
    """Guarantee a non-null bbox (flagged fallback when nothing better exists). In place; returns the alert."""
    bb = alert.get("bbox")
    if not bb or len(bb) < 4:
        alert["bbox"] = list(FULL)
        alert["bbox_source"] = "fallback_full_frame"
        alert.setdefault("bbox_note", "no evidence box available; whole frame")
    else:
        alert.setdefault("bbox_source", "rule")
    alert.setdefault("bbox_timeline", [])
    return alert


def annotate_candidate(obs, c) -> None:
    """Attach evidence-box info to a Candidate WITHOUT touching c.box (c.box steers VLM crops / verdict cache keys).
    meta: evidence_box, bbox_timeline, bbox_source, bbox_note."""
    if c.box:
        c.meta.update(evidence_box=list(c.box), bbox_source="rule", bbox_timeline=c.meta.get("bbox_timeline", []))
        return
    r = derive_box(obs, c.scenario_id, c.start_ts, c.end_ts)
    c.meta.update(evidence_box=r["bbox"], bbox_timeline=r["bbox_timeline"], bbox_source=r["bbox_source"], bbox_note=r["bbox_note"])


def alert_fields(cand: dict) -> dict:
    """Build-side helper: {bbox, bbox_source, bbox_timeline, bbox_note} from a candidate dict (as in candidates.json)."""
    m = cand.get("meta") or {}
    bb = cand.get("box") or m.get("evidence_box")
    out = {"bbox": [float(x) for x in bb] if bb else None, "bbox_source": m.get("bbox_source") or ("rule" if cand.get("box") else None),
           "bbox_timeline": m.get("bbox_timeline") or [], "bbox_note": m.get("bbox_note", "")}
    if not out["bbox_source"]:
        del out["bbox_source"]
    return ensure_bbox(out)
