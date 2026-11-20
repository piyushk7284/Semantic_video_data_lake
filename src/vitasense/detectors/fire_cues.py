"""Cheap temporal cues for fire / smoke / explosion flagging (no model, numpy + cv2 only).

Used BEFORE the CLIP verifier: a YOLO fire/smoke hit (or a flash) only becomes an event if the pixels behind it behave
like flame/smoke and not like a lamp:

  fire_frac    share of bright orange/yellow pixels (hue 5-35, sat>=100, val>=170, R>G>B)
  fire_motion  share of the frame that is fire-coloured AND changing (flames move; lamps, sunsets, signs do not)
  red_frac     bright saturated pure-red pixels (brake / tail lights, red signs)
  red_ratio    red / (red + fire): ~1 for brake lights
  flicker      XOR/union of the fire mask between consecutive samples (shape change of flames)
  smoke_motion low-saturation, mid-grey, changing pixels (smoke); global brightness change is excluded (fog / exposure)
  flash        luma jump versus the median of the previous second + share of near-white pixels (explosion onset)

`cue_series(video)` returns per-sample dicts; `fire_events(series, dets, params)` / `explosion_events(series, params)`
turn them into persistent events (hysteresis + minimum duration + growth). All thresholds live in a params dict so that
scripts/eval_fire.py can fit them on DEV only.
"""
from __future__ import annotations

import cv2
import numpy as np

DEFAULT_FIRE = dict(min_motion=0.004, min_flicker=0.15, max_red_ratio=0.6, min_dur=2.0, min_hits=3, gap=2.5, yolo_conf=0.35,
                    cut_corr=0.5, min_density=0.0, min_cue=0.0, need_motion_colour=False, yolo_conf2=0.3, agree_s=1.0)
DEFAULT_EXPL = dict(flash_jump=35.0, bright_frac=0.04, tail=3.0, lead=0.5, need_fire=0.002, gap=1.5, min_corr=0.0, min_follow=0, follow_conf=0.4)


def frame_cues(fr: np.ndarray, prev_gray, prev_fire, luma_hist: list) -> tuple[dict, np.ndarray, np.ndarray]:
    """fr: BGR small frame (~160 px wide). Returns (cues, gray, fire_mask) so the caller can chain."""
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(np.int16) for i in range(3))
    b, g, r = (fr[..., i].astype(np.int16) for i in range(3))
    fire = (h >= 5) & (h <= 35) & (s >= 100) & (v >= 170) & (r > g) & (g > b)
    red = ((h <= 4) | (h >= 170)) & (s >= 120) & (v >= 150)
    gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    luma = float(gray.mean())
    corr = 1.0
    if prev_gray is not None:
        a_, b_ = gray.ravel().astype(np.float32), prev_gray.ravel().astype(np.float32)
        da, db = a_ - a_.mean(), b_ - b_.mean()
        corr = float((da @ db) / (np.sqrt((da @ da) * (db @ db)) + 1e-6))     # ~1 same shot, low on a hard cut
        diff = np.abs(gray - prev_gray)
        moving = diff > 18
        gshift = float(diff.mean())
        # a global exposure change is not local motion: remove the median shift
        moving = moving & (diff > (np.median(diff) + 18))
    else:
        moving, gshift = np.zeros_like(fire), 0.0
    smoke = (s < 70) & (v > 70) & (v < 225) & moving
    ff, rf = float(fire.mean()), float(red.mean())
    fl = 0.0
    if prev_fire is not None:
        u = float((fire | prev_fire).mean())
        fl = float((fire ^ prev_fire).mean() / u) if u > 1e-4 else 0.0
    ref = float(np.median(luma_hist[-4:])) if luma_hist else luma
    cues = dict(fire_frac=ff, fire_motion=float((fire & moving).mean()), red_frac=rf, red_ratio=rf / max(rf + ff, 1e-4),
                flicker=fl, smoke_motion=float(smoke.mean()), luma=luma, luma_jump=luma - ref,
                bright_frac=float((v >= 240).mean()), gshift=gshift, corr=corr)
    return cues, gray, fire


def cue_series(video: str, sample_fps: float = 4.0, max_seconds: float = 300.0, width: int = 160,
               keep_frames_every: int = 0, start: float = 0.0):
    """One cheap decode. Returns (series, frames): series = [{t, ...cues}], frames = [(t, BGR 640-wide)] every
    `keep_frames_every`-th sample (for a YOLO pass), empty by default."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return [], []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / sample_fps)))
    series, frames, prev_g, prev_f, hist, i, k = [], [], None, None, [], 0, 0
    if start > 0:                                   # seek; i keeps absolute frame numbers so t stays absolute
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
        i = int(start * fps)
    while True:
        if not cap.grab():
            break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if not ok:
                break
            t = i / fps
            if t > max_seconds:
                break
            sm = cv2.resize(fr, (width, max(8, int(fr.shape[0] * width / fr.shape[1]))), interpolation=cv2.INTER_AREA)
            c, prev_g, prev_f = frame_cues(sm, prev_g, prev_f, hist)
            hist.append(c["luma"])
            c["t"] = round(t, 3)
            series.append(c)
            if keep_frames_every and k % keep_frames_every == 0:
                frames.append((t, cv2.resize(fr, (640, int(fr.shape[0] * 640 / fr.shape[1])))))
            k += 1
        i += 1
    cap.release()
    return series, frames


def window_features(video: str, start: float, end: float, max_span: float = 30.0) -> dict:
    """Mean cues over a candidate window (used by the verifier's gate stage; no model)."""
    s, _ = cue_series(video, 4.0, min(end, start + max_span), start=max(0.0, start - 0.5))
    s = [w for w in s if w["t"] >= start - 0.5]
    if len(s) < 2:
        return {}
    m = lambda k: float(np.mean([w[k] for w in s]))
    return dict(fire_motion=round(m("fire_motion"), 5), smoke_motion=round(m("smoke_motion"), 5), cue_flicker=round(m("flicker"), 3),
                cue_red_ratio=round(m("red_ratio"), 3), cue_fire_frac=round(m("fire_frac"), 5), cue_n=len(s))


def confirm_features(video: str, start: float, end: float, second=None, n_second: int = 12, cut_corr: float = 0.7,
                     max_span: float = 60.0) -> dict:
    """Verifier-stage features for a fire/smoke candidate window (no CLIP):
      shot_dur    longest stretch of the window without a hard cut (seconds); movie edits / camera switches break it
      cue_red_ratio / fire_motion / smoke_motion / cue_flicker  (see window_features)
      agree_hits  frames (of `n_second` evenly spaced) where an independent second detector `second(video, t) -> conf`
                  also sees fire/smoke (conf >= 0.5): two detectors with different training data rarely share errors
    """
    end = min(end, start + max_span)
    s, _ = cue_series(video, 4.0, end, start=max(0.0, start - 0.5))
    s = [w for w in s if w["t"] >= start - 0.5]
    if len(s) < 2:
        return {}
    m = lambda k: float(np.mean([w[k] for w in s]))
    ids = shot_ids(s, cut_corr)
    shot_dur = max((s[[i for i, k in enumerate(ids) if k == sh][-1]]["t"] - s[[i for i, k in enumerate(ids) if k == sh][0]]["t"])
                   for sh in set(ids)) + 0.25
    out = dict(shot_dur=round(shot_dur, 2), fire_motion=round(m("fire_motion"), 5), smoke_motion=round(m("smoke_motion"), 5),
               cue_flicker=round(m("flicker"), 3), cue_red_ratio=round(m("red_ratio"), 3), cue_fire_frac=round(m("fire_frac"), 5), cue_n=len(s))
    if second is not None:
        out["agree_hits"] = sum(1 for t in np.linspace(start, max(start, end - 0.1), n_second) if second(video, float(t)) >= 0.5)
    return out


def _runs(ts: list[float], gap: float):
    out, a, b = [], None, None
    for t in ts:
        if a is None:
            a = b = t
        elif t - b <= gap:
            b = t
        else:
            out.append((a, b)); a = b = t
    if a is not None:
        out.append((a, b))
    return out


def lamp_like(window: list[dict], p: dict) -> str | None:
    """Reason a window of samples looks like a lamp / brake light / sunset instead of fire, else None.
    A saturated red source that does not move (brake light, red sign) is always rejected; with p['need_motion_colour']
    any fire-coloured source that neither moves nor flickers (sunset, orange lamp, lit window) is rejected too."""
    if not window:
        return "empty"
    rr = float(np.mean([w["red_ratio"] for w in window]))
    mo = float(np.mean([w["fire_motion"] for w in window]))
    fl = float(np.mean([w["flicker"] for w in window]))
    if rr > p["max_red_ratio"] and (mo < 3 * p["min_motion"] or fl < p["min_flicker"]):
        return f"red lamp (red_ratio {rr:.2f})"
    if p.get("need_motion_colour") and mo < p["min_motion"] and fl < p["min_flicker"]:
        return f"static colour (motion {mo:.4f}, flicker {fl:.2f})"
    return None


def shot_ids(series: list[dict], cut_corr: float) -> list[int]:
    """Shot index per sample: a hard cut (grey correlation with the previous sample < cut_corr) starts a new shot."""
    out, k = [], 0
    for w in series:
        if w.get("corr", 1.0) < cut_corr:
            k += 1
        out.append(k)
    return out


def fire_events(series: list[dict], dets: list[dict], p: dict | None = None, dets2: list[dict] | None = None) -> list[dict]:
    """dets: specialist hits [{t, conf, cls}] sampled at 2 fps. Event = hits that persist INSIDE ONE SHOT (hard cuts reset
    persistence: movie edits and camera switches are the main source of spurious YOLO fire/smoke hits), with
    >= min_hits hits, >= min_dur seconds, hit density >= min_density, and pixels that do not look like a lamp
    (lamp_like) and show some flame/smoke-coloured motion (min_cue). Interval = first..last hit (+0.5 s)."""
    p = {**DEFAULT_FIRE, **(p or {})}
    if not series:
        return []
    ts = np.array([w["t"] for w in series])
    shots = shot_ids(series, p["cut_corr"])
    ds = [d for d in dets if d["conf"] >= p["yolo_conf"]]
    if dets2 is not None:                      # two independent detectors must agree (same time +-agree_s): different training
        t2 = np.array(sorted(d["t"] for d in dets2 if d["conf"] >= p["yolo_conf2"]))   # sets, mostly independent errors
        ds = [d for d in ds if len(t2) and float(np.abs(t2 - d["t"]).min()) <= p["agree_s"]]
    hits = [(round(d["t"], 2), shots[int(np.abs(ts - d["t"]).argmin())]) for d in ds]
    out = []
    for sh in sorted({s for _, s in hits}):
        hit_ts = sorted({t for t, s in hits if s == sh})
        for a, b in _runs(hit_ts, p["gap"]):
            n = sum(1 for t in hit_ts if a <= t <= b)
            if n < p["min_hits"] or (b - a) < p["min_dur"] or n / ((b - a) * 2 + 1) < p["min_density"]:
                continue
            win = [w for w in series if a - 0.5 <= w["t"] <= b + 0.5]
            if lamp_like(win, p):
                continue
            if win and float(np.mean([w["fire_frac"] + w["smoke_motion"] for w in win])) < p["min_cue"]:
                continue
            out.append(dict(start=a, end=b + 0.5, hits=n, score=float(np.mean([w["fire_motion"] + w["smoke_motion"] for w in win]))))
    return out


def explosion_events(series: list[dict], p: dict | None = None, dets: list[dict] | None = None) -> list[dict]:
    """Sudden brightness jump + large near-white area (same shot: grey correlation >= min_corr), followed within `tail` s
    by fire-coloured pixels / expansion.
    Lamps switching on are rejected by requiring the fire/smoke cue after the flash; static scenes do not jump."""
    p = {**DEFAULT_EXPL, **(p or {})}
    on = [w["t"] for w in series if w["luma_jump"] >= p["flash_jump"] and w["bright_frac"] >= p["bright_frac"]
          and w.get("corr", 1.0) >= p["min_corr"]]          # a cut also jumps in brightness; a blast keeps the scene structure
    out = []
    for a, b in _runs(on, p["gap"]):
        after = [w for w in series if a <= w["t"] <= b + p["tail"]]
        if not after or max(w["fire_frac"] + w["smoke_motion"] for w in after) < p["need_fire"]:
            continue
        if p["min_follow"] and dets is not None:       # specialist fire/smoke detector must see flame/smoke after the flash
            if sum(1 for d in dets if a <= d["t"] <= b + p["tail"] and d["conf"] >= p["follow_conf"]) < p["min_follow"]:
                continue
        end = max([w["t"] for w in after if w["fire_frac"] + w["smoke_motion"] >= p["need_fire"]] + [b])
        out.append(dict(start=max(0.0, a - p["lead"]), end=end + 1.0, score=max(w["luma_jump"] for w in after) / 255.0))
    return out
