"""Fight / physical-altercation cues. PURE functions (numpy/math only, no model, no I/O) so they are unit-testable and shared by

  * scenarios/rules_fight.py   offline rule over cached yolov8n-pose tracks (scenario 30), and
  * lake/data_lake.py          the ingest-time `fight_alert` tag: `FightGate` decides, from cheap motion energy inside the
                               pair's union crop, whether the (expensive, weak) CLIP pair-crop check is worth running at all.

Literature basis (skeleton / motion based violence detection, e.g. DIFEM-style velocity + joint-proximity features, pose
interaction features on RWF-2000 / Hockey / UCF fighting; optical-flow / frame-difference energy as the cheap RGB-free cue):
a fight is characterised by (1) two or more people in close contact, (2) high ARTICULATED limb motion (arms/legs moving fast
relative to the torso, which separates it from two people merely walking past each other), (3) wrists/ankles entering the other
person's body box (strikes, grabs, grappling), (4) sustained for >= ~1.5-2 s (a single arm wave or a hug is not a fight).
A CLIP image-text score on a pair crop sees none of (2)-(4), so it is only ever used AFTER these cues fire.
"""
from __future__ import annotations

import math
from typing import Sequence

# COCO-17 keypoint ids
WRISTS, ELBOWS, ANKLES, KNEES = (9, 10), (7, 8), (15, 16), (13, 14)
HIPS, SHOULDERS = (11, 12), (5, 6)
LIMBS = WRISTS + ELBOWS + ANKLES + KNEES


def _kp(k, i, conf=0.3):
    if k is None or k[i][2] < conf:
        return None
    return k[i][0], k[i][1]


def hip_center(k, conf=0.3):
    pts = [p for p in (_kp(k, i, conf) for i in HIPS) if p is not None]
    if not pts:
        pts = [p for p in (_kp(k, i, conf) for i in SHOULDERS) if p is not None]   # torso proxy when the hips are occluded
    if not pts:
        return None
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def limb_speed(ka, kb, dt: float, body_h: float, aspect: float = 1.0, conf: float = 0.3) -> float:
    """Articulated limb speed in body-heights/s between two keypoint sets of ONE person: limb positions are taken relative
    to the hip centre (so walking / whole-body translation cancels), x is scaled by `aspect`=W/H so units are isotropic.
    Returns the mean of the two fastest limb points (robust to one noisy keypoint), 0.0 if nothing is measurable."""
    if ka is None or kb is None or dt <= 0 or body_h <= 1e-6:
        return 0.0
    ha, hb = hip_center(ka, conf), hip_center(kb, conf)
    if ha is None or hb is None:
        return 0.0
    sp = []
    for i in LIMBS:
        a, b = _kp(ka, i, conf), _kp(kb, i, conf)
        if a is None or b is None:
            continue
        dx = ((b[0] - hb[0]) - (a[0] - ha[0])) * aspect
        dy = (b[1] - hb[1]) - (a[1] - ha[1])
        sp.append(math.hypot(dx, dy) / body_h / dt)
    if not sp:
        return 0.0
    sp.sort(reverse=True)
    return sum(sp[:2]) / len(sp[:2])


def box_gap(a: Sequence[float], b: Sequence[float], aspect: float = 1.0) -> float:
    """Gap between two normalised boxes in units of the larger box height (0 when they touch/overlap)."""
    gx = max(0.0, max(a[0], b[0]) - min(a[2], b[2])) * aspect
    gy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(gx, gy) / max(a[3] - a[1], b[3] - b[1], 1e-6)


def reach_contact(k, other_box: Sequence[float], aspect: float = 1.0, pad: float = 0.05, conf: float = 0.3) -> bool:
    """True when a wrist/ankle of the person with keypoints `k` is inside the OTHER person's box (padded): strike, grab, grapple.
    Limbs inside the other's torso box is the pose-interaction cue; standing side by side does not trigger it."""
    if k is None:
        return False
    x0, y0, x1, y1 = other_box
    px, py = pad / max(aspect, 1e-6), pad
    for i in WRISTS + ANKLES:
        p = _kp(k, i, conf)
        if p is not None and x0 - px <= p[0] <= x1 + px and y0 - py <= p[1] <= y1 + py:
            return True
    return False


def window_score(active_frac: float, contact_frac: float, mean_act: float, act_thr: float = 1.3) -> float:
    """Fuse the per-window cues into 0..1: how many samples had close people with fast limbs, how often limbs entered the other's
    box, and how fast the limbs were. Needs both an activity share and some contact; either alone scores low."""
    if active_frac <= 0:
        return 0.0
    s = 0.5 * min(1.0, active_frac / 0.6) + 0.3 * min(1.0, contact_frac / 0.4) + 0.2 * min(1.0, mean_act / (2.0 * act_thr))
    return round(min(1.0, s) * (1.0 if contact_frac > 0 else 0.6), 3)


def merge_windows(wins: list[tuple[float, float, float]], gap: float = 1.0) -> list[tuple[float, float, float]]:
    """Merge (t0, t1, score) windows closer than `gap` s into events (max score)."""
    out: list[list[float]] = []
    for t0, t1, s in sorted(wins):
        if out and t0 - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], t1)
            out[-1][2] = max(out[-1][2], s)
        else:
            out.append([t0, t1, s])
    return [tuple(x) for x in out]


def motion_energy(prev_gray, cur_gray) -> float:
    """Mean absolute difference (0-255) of two equal-shape small gray crops; cheap frame-difference motion energy."""
    import numpy as np
    return float(np.abs(cur_gray.astype("int16") - prev_gray.astype("int16")).mean())


class FightGate:
    """Ingest-time pre-check for the lake's `fight_alert` tag. Keeps, per person pair, the last small gray crop of the pair's
    union box and a short history of (t, motion energy, overlap). `ready(...)` is true only when the pair has been in close
    contact for `min_contact` s and its crop shows sustained motion energy >= `energy_thr` (mean frame-difference): two people
    standing / sitting / walking apart never reach the CLIP check. Pure state machine; the caller supplies crops."""

    def __init__(self, energy_thr: float = 6.0, min_contact: float = 1.0, window: float = 2.0, min_hits: int = 2, reset_gap: float = 1.5):
        self.reset_gap = reset_gap
        self.energy_thr, self.min_contact, self.window, self.min_hits = energy_thr, min_contact, window, min_hits
        self.prev: dict = {}
        self.hist: dict = {}
        self.first: dict = {}

    def update(self, key, ts: float, gray_crop) -> float:
        """Record this sample; returns the crop's motion energy (0 for the first sample of a pair)."""
        e = 0.0
        h0 = self.hist.get(key)
        if h0 and ts - h0[-1][0] > self.reset_gap:      # contact was broken: start a new contact episode
            self.reset(key)
        p = self.prev.get(key)
        if p is not None and p.shape == gray_crop.shape:
            e = motion_energy(p, gray_crop)
        self.prev[key] = gray_crop
        h = self.hist.setdefault(key, [])
        h.append((ts, e))
        while h and ts - h[0][0] > self.window:
            h.pop(0)
        self.first.setdefault(key, ts)
        return e

    def reset(self, key) -> None:
        for d in (self.prev, self.hist, self.first):
            d.pop(key, None)

    def ready(self, key, ts: float) -> bool:
        h = self.hist.get(key, [])
        if ts - self.first.get(key, ts) < self.min_contact:
            return False
        return sum(1 for _, e in h if e >= self.energy_thr) >= self.min_hits


def motion_burst_score(window_motion: Sequence[float], baseline: float, abs_thr: float = 8.0, rel_thr: float = 2.0) -> float:
    """Global frame-difference energy of a short window vs the clip's own baseline (median). Returns 0..1; 0 when the window is
    not both absolutely energetic (>= abs_thr, 0-255 mean abs diff) and a burst relative to the scene's normal activity (>= rel_thr x
    baseline). Frame-difference / optical-flow energy is the strongest single cheap cue on RWF-2000 / XD-Violence style footage; on its
    own it also fires on camera shake, so rules_fight only uses it while >= 2 people are in close contact."""
    if len(window_motion) == 0:
        return 0.0
    m = sum(window_motion) / len(window_motion)
    if m < abs_thr or m < rel_thr * max(baseline, 1.0):
        return 0.0
    return round(min(1.0, 0.5 * min(1.0, m / (2.0 * abs_thr)) + 0.5 * min(1.0, m / (3.0 * max(baseline, 1.0)))), 3)


def count_close_pairs(boxes: Sequence[Sequence[float]], aspect: float = 1.0, max_gap: float = 0.35) -> int:
    """Number of person-box pairs in close contact (box_gap <= max_gap) in one sample."""
    n = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if box_gap(boxes[i], boxes[j], aspect) <= max_gap:
                n += 1
    return n
