"""Model-free static-object detector for abandoned/left-behind object flagging (class-agnostic).

Why: COCO has only backpack/handbag/suitcase; real left-behind items (box, bag in odd pose, parcel, coat) are not detected
at all by the COCO detector (measured: 0 bag detections in 6/6 left-item clips, see evals/results/flags_abandoned_object.md).
The classic fixed-camera method (PETS2006/AVSS, i-LIDS) is a dual-rate background model:
  * slow background (tau ~ 4 min, selective update)  -> differs from the frame for ANY new object
  * fast background (tau ~ 5 s)                      -> has already absorbed an object that stopped moving
  new-and-stationary = differs from slow AND NOT from fast, minus (dilated) person boxes, held for >= min_sec.
Cost: a few OpenCV ops per 320 px gray frame (no model). Limits: fixed camera only, lighting changes (global-change
frames are skipped), removed objects ('ghosts') look like left objects, crowds that stand still are masked only if a person
detector boxes them.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def find_static_objects(grays, times, persons_at=None, tau_slow=240.0, tau_fast=5.0, diff_thr=28, min_sec=6.0,
                        min_area=0.0004, max_area=0.05, global_frac=0.25, person_pad=0.15, edge_min=1.0):
    """grays: list of uint8 gray frames (same size), times: seconds. persons_at: {t: [(x1,y1,x2,y2) normalised]} (person boxes to
    mask; times matched by nearest key). Returns [{t0, t1, box (normalised), area, n}] for objects static >= min_sec."""
    if len(grays) < 4:
        return []
    persons_at = persons_at or {}
    pt = np.array(sorted(persons_at)) if persons_at else np.array([])
    H, W = grays[0].shape[:2]
    g0 = cv2.GaussianBlur(grays[0], (5, 5), 0).astype(np.float32)
    slow, fast = g0.copy(), g0.copy()
    acc = np.zeros((H, W), np.float32)
    since = np.full((H, W), -1.0, np.float32)      # time each pixel started differing from the slow background
    k3 = np.ones((3, 3), np.uint8)
    tracks: list[dict] = []          # {box, t_first_stable, t_last, area, n}
    prev_t = times[0]
    for g, t in zip(grays[1:], times[1:]):
        dt = max(1e-3, t - prev_t)
        prev_t = t
        f = cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
        fg_slow = np.abs(f - slow) > diff_thr
        fg_fast = np.abs(f - fast) > diff_thr
        since = np.where(fg_slow, np.where(since < 0, t, since), -1.0)
        pm = np.zeros((H, W), np.uint8)
        if len(pt):
            key = pt[int(np.argmin(np.abs(pt - t)))]
            if abs(key - t) <= 1.0:
                for x1, y1, x2, y2 in persons_at[float(key)]:
                    bw, bh = (x2 - x1) * person_pad, (y2 - y1) * person_pad
                    pm[max(0, int((y1 - bh) * H)):int((y2 + bh) * H) + 1, max(0, int((x1 - bw) * W)):int((x2 + bw) * W) + 1] = 1
        glob = fg_slow.mean() > global_frac            # lighting change / camera shake: skip and let the models adapt
        cand = (fg_slow & ~fg_fast & (pm == 0))
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, k3).astype(bool)
        if glob:
            acc[:] = 0
        else:
            acc = np.where(cand, acc + dt, np.maximum(acc - 2 * dt, 0.0))
        # model updates: fast always; slow only where nothing foreign is held (selective update) + very slow everywhere
        a_f = 1 - math.exp(-dt / tau_fast)
        a_s = 1 - math.exp(-dt / tau_slow)
        fast += a_f * (f - fast)
        upd = ~(acc > 0)
        slow = np.where(upd, slow + (1 - math.exp(-dt / 20.0)) * (f - slow) * (pm == 0) * (~fg_slow), slow + a_s * (f - slow))
        stable = (acc >= min_sec).astype(np.uint8)
        if not stable.any():
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(stable, connectivity=8)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            fa = area / float(H * W)
            if not (min_area <= fa <= max_area):
                continue
            box = (x / W, y / H, (x + w) / W, (y + h) / H)
            appeared = float(np.median(since[lab == i]))
            er = _edge_ratio(f, slow, x, y, w, h)        # >1: edges appear in the frame (abandoned); <1: edges vanish (removed 'ghost')
            for tr in tracks:
                if _iou(tr["box"], box) > 0.3 and t - tr["t_last"] < 10:
                    tr["t_last"], tr["box"], tr["area"], tr["n"] = t, box, fa, tr["n"] + 1
                    tr["er"].append(er); tr["t0"] = min(tr["t0"], appeared)
                    break
            else:
                tracks.append(dict(box=box, t_first_stable=t, t_last=t, area=fa, n=1, er=[er], t0=appeared))
    return [dict(t0=round(max(0.0, tr["t0"]), 2), t1=round(tr["t_last"], 2), box=[round(x, 4) for x in tr["box"]],
                 area=round(tr["area"], 5), n=tr["n"], edge_ratio=round(float(np.median(tr["er"])), 2)) for tr in tracks if tr["n"] >= 2 and float(np.median(tr["er"])) >= edge_min]


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _edge_ratio(f, bg, x, y, w, h):
    """Mean gradient magnitude of the region in the current frame / in the slow background (removed-object 'ghost' test)."""
    def e(a):
        r = a[y:y + h, x:x + w]
        if r.size < 4:
            return 0.0
        gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3)
        return float(np.mean(np.hypot(gx, gy)))
    return (e(f) + 1.0) / (e(bg) + 1.0)
