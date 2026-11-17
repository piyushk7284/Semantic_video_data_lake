"""Driver using a mobile phone (51): dashcam / in-cabin rule.

Measured on the one labelled clip we have (driver-phone-anomaly.mp4, three drivers, 42 hand-labelled 10 s frames): the cues a
pose or object detector offers are weak here -- wrist-near-head separates phone use from driving with AUC 0.62 (drinking,
scratching and steering all put a hand near the head) and COCO `cell phone` fires in only 3% of true phone frames (small, held
in the hand or at the ear). A CLIP zero-shot score of the driver's upper body (phone-to-ear / looking at phone vs hands on the
wheel / drinking / scratching) separates them with AUC 0.82, so that is the per-second cue:

  1. driver = the largest COCO person not clipped by the left/right frame edge (or inside `driver_roi`); the passenger in a
     cabin view is cut by the frame. Only people are ever considered: vehicles seen through the windscreen are not candidates.
  2. every `step_s` seconds the upper 60% of the driver box is scored: probability mass on the phone prompts (verifier.PROMPTS[51]).
  3. samples with score >= `clip_thr` form runs (gap <= `gap_s`); a run lasting >= `min_s` with >= `min_hits` samples is a
     candidate whose box is the upper-body union, so the verifier's evidence crops are the same view.
The verifier (verifier_cal.json) then re-scores evidence crops and applies its own threshold and persistence.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import candidates as C


def _is_driver(d, cfg) -> bool:
    roi = C._poly(cfg, "driver_roi")
    if roi is not None:
        return C._in_poly(roi, d.cx, d.cy)
    return d.box[0] > 0.01 and d.box[2] < 0.99          # not clipped by the left/right frame edge


def upper_body(box, frac: float = 0.6, pad: float = 0.02):
    x1, y1, x2, y2 = box
    return [max(0.0, x1 - pad), max(0.0, y1 - pad), min(1.0, x2 + pad), min(1.0, y1 + frac * (y2 - y1))]


def phone_mass(images) -> np.ndarray:
    """Probability mass on the phone prompts for in-memory PIL crops (same prompts/scale as the verifier)."""
    from . import verifier as V
    return V.zeroshot_scores(51, V.embed_pil(images))[0]


def driver_samples(obs, cfg, step_s: float):
    """[(t, driver Det)] at ~step_s spacing."""
    pers = obs.per_frame("coco", {"person"})
    out, last = [], -1e9
    for t in sorted(pers):
        if t - last < step_s - 1e-6:
            continue
        c = [d for d in pers[t] if _is_driver(d, cfg) and d.h >= 0.25]
        if c:
            out.append((t, max(c, key=lambda d: d.w * d.h)))
            last = t
    return out


def score_samples(video_path: str, samples) -> list:
    """CLIP phone mass per (t, driver) sample, reading frames with one capture."""
    from PIL import Image
    cap = cv2.VideoCapture(video_path)
    ims, keep = [], []
    try:
        for i, (t, d) in enumerate(samples):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, fr = cap.read()
            if not ok:
                continue
            H, W = fr.shape[:2]
            x1, y1, x2, y2 = upper_body(d.box)
            crop = fr[int(y1 * H):int(y2 * H), int(x1 * W):int(x2 * W)]
            if crop.size == 0:
                continue
            ims.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
            keep.append(i)
    finally:
        cap.release()
    sc = np.zeros(len(samples))
    for i in range(0, len(ims), 32):
        sc[keep[i:i + 32]] = phone_mass(ims[i:i + 32])
    return sc.tolist()


def candidates_from_scores(obs, sid, samples, scores, cfg) -> list:
    thr = float(cfg.get("clip_thr", 0.25))
    gap_s = float(cfg.get("gap_s", 8.0))
    min_s = float(cfg.get("min_s", 2.0))
    min_hits = int(cfg.get("min_hits", 2))
    ts = [t for t, _ in samples]
    flags = [s >= thr for s in scores]
    by_t = {t: (d, s) for (t, d), s in zip(samples, scores)}
    out = []
    for a, b in C.runs(ts, flags, gap_s):
        hit = [t for t in ts if a <= t <= b and by_t[t][1] >= thr]
        if b - a < min_s or len(hit) < min_hits:
            continue
        ds = [by_t[t][0] for t in hit]
        box = upper_body(C._union_box(ds, 0.0))
        out.append(C._mk(sid, obs, a, b, float(np.mean([by_t[t][1] for t in hit])),
                         f"driver phone-use look for {b - a:.1f}s ({len(hit)} samples, CLIP >= {thr:.2f})",
                         box=box, hits=len(hit), clip_peak=float(max(by_t[t][1] for t in hit)), driver_only=True,
                         timeline=[{"start_ts": round(t, 2), "end_ts": round(t + 1.0, 2), "bbox": [round(v, 4) for v in upper_body(by_t[t][0].box)],
                                    "label": "driver on phone", "track_id": 0} for t in hit],
                         note="CLIP-on-driver cue; pose/phone-box cues were too weak (see module docstring)"))
    return out


def rule_driver_phone(obs, cfg, sid):
    samples = driver_samples(obs, cfg, float(cfg.get("step_s", 1.0)))
    if not samples:
        return []
    return candidates_from_scores(obs, sid, samples, score_samples(obs.video_path, samples), cfg)
