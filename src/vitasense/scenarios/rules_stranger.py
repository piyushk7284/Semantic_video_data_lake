"""Scenario 3 - stranger alert = ENROLMENT-BASED identity check (replaces the withdrawn 'new person after empty scene').

A person TRACK is a stranger iff it does not match any person enrolled in the gallery linked to the source.
Nothing is emitted without a gallery with >=1 enrolled person (`cfg['gallery']`).

Two-tier identity resolver per person track (person tracks are reused from the cached observations; no detection re-run):
  face tier  : on the K best (largest) frames of the track, crop the head region from the FULL-RES frame, detect + embed the
               face (detectors/faces.py), gate on quality (px width, detector score, yaw, sharpness), compare to the gallery.
  body tier  : weak HSV torso/legs descriptor vs gallery whole-body photos; supporting evidence only.
Decision per track (see `decide`):
  known            >=1 quality face frame with cosine >= t_match to an enrolled person
  known_body       no usable face, but a strong consistent body match (t_body_known)
  stranger         >= min_face_frames quality faces, ALL below t_reject            (alerts, face-verified)
  stranger_unverified  no usable face; body clearly unlike every enrolled body on a consistent track   (alert only if
                   cfg['alert_unverified']; lower confidence, labelled 'unverified face')
  unresolved       anything else (no/low quality evidence, ambiguous similarity): NEVER alerts; surfaced as 'unidentified'
Thresholds live in DEFAULTS and were calibrated on our own footage by scripts/eval_stranger.py (docs/KNOWN_PEOPLE.md).
Verification: scenario 3 is verified by the identity resolver (enrolment), the image verifier only checks that a person is visible.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np

from .candidates import _mk

DEFAULTS = dict(
    max_frames=12,        # frames examined per track (largest boxes, >= spacing apart)
    spacing=0.9,          # s between examined frames
    min_track_span=1.0,   # s; shorter tracks are ignored (detector flicker)
    min_track_obs=3,
    min_box_h=0.10,       # normalised person height below which a face cannot be usable
    min_face_px=26,       # face width in SOURCE pixels (quality gate)
    min_det=0.70,         # YuNet score
    max_yaw=0.55,         # yaw_ratio (0 frontal)
    min_sharp=8.0,        # scale-normalised Laplacian variance
    t_match=0.40,         # cosine >= -> known            (calibrated: docs/KNOWN_PEOPLE.md)
    t_reject=0.10,        # all good frames <  -> stranger
    min_face_frames=2,    # quality faces required to call a stranger
    agg_k=3,              # a track's face statistic = mean of its k best per-frame cosines (known decision)
    t_body_known=0.97,
    t_body_reject=0.60,
    min_body_frames=4,
    alert_unverified=False,
    t_same=0.05,          # within-track face cosine below which two good faces are different people (tracker ID switch)
)


# Per-engine decision thresholds (cosine scales differ): SFace calibrated in docs/KNOWN_PEOPLE.md; ArcFace (w600k_r50) from the
# LFW identification sweep (scripts/eval_face_identity.py, evals/results/face_identity.md): t_match applies to the top-3-mean track
# statistic (known 95-99 % at 28-64 px faces, <=0.4 % strangers called known for galleries <= 40), t_reject to the best frame.
ENGINE_OVERRIDES = {"arcface": dict(t_match=0.30, t_reject=0.20, t_same=0.10)}


def defaults() -> dict:
    from vitasense.detectors import faces as F
    return {**DEFAULTS, **ENGINE_OVERRIDES.get(F.default_kind(), {})}


@dataclass
class Rec:
    """Evidence from one examined frame of one track."""
    t: float
    box: list                       # normalised person box
    face: bool = False
    face_px: float = 0.0
    det: float = 0.0
    yaw: float = 1.0
    sharp: float = 0.0
    good: bool = False
    sims: dict = field(default_factory=dict)        # person -> cosine
    body_sims: dict = field(default_factory=dict)
    face_box: list | None = None    # normalised
    emb: np.ndarray | None = field(default=None, repr=False)        # face embedding (eval/debug)
    crop: np.ndarray | None = field(default=None, repr=False)       # head crop (BGR) for evidence
    person_crop: np.ndarray | None = field(default=None, repr=False)

    def public(self) -> dict:
        d = asdict(self)
        d.pop("crop"); d.pop("person_crop"); d.pop("emb")
        return d


@dataclass
class Decision:
    label: str                      # known | known_body | stranger | stranger_unverified | unresolved
    score: float = 0.0              # confidence of the label (0..1); for known/stranger = calibrated probability (`prob`)
    person: str = ""                # matched person (known*) or closest person (others)
    best_face: float | None = None  # max per-frame cosine to the closest enrolled person
    agg_face: float | None = None   # track statistic: mean of the 3 best per-frame cosines (what `known` is decided on)
    prob: float | None = None       # calibrated P(known) of the closest person (detectors.faces.match_probability)
    face_px: float | None = None    # median face width (px) of the good frames
    n_good: int = 0
    n_frames: int = 0
    best_body: float | None = None
    why: str = ""


def is_good(r: Rec, P: dict) -> bool:
    return r.face and r.face_px >= P["min_face_px"] and r.det >= P["min_det"] and r.yaw <= P["max_yaw"] and r.sharp >= P["min_sharp"]


def decide(recs: list[Rec], P: dict, has_body_gallery: bool = False, n_obs: int = 0) -> Decision:
    """Pure decision function (unit-tested with synthetic evidence)."""
    P = {**defaults(), **(P or {})}
    good = [r for r in recs if r.good and r.sims]
    d = Decision("unresolved", n_good=len(good), n_frames=len(recs))
    bodies = [max(r.body_sims.values()) for r in recs if r.body_sims]
    if bodies:
        d.best_body = float(max(bodies))
    if good:
        from vitasense.detectors import faces as F
        per: dict[str, list] = {}
        for r in good:
            for p, s in r.sims.items():
                per.setdefault(p, []).append(s)
        k = int(P["agg_k"])
        stat = {p: (float(np.mean(sorted(v, reverse=True)[:k])), float(max(v))) for p, v in per.items()}   # person -> (top-k mean, max)
        p, (agg, best) = max(stat.items(), key=lambda kv: kv[1][0])
        px = float(np.median([r.face_px for r in good]))
        d.person, d.best_face, d.agg_face, d.face_px = p, float(best), float(agg), px
        d.prob = F.match_probability(agg, px)
        if agg >= P["t_match"]:
            # a track is `known` on its top-k mean similarity, not on one lucky frame (lowest EER of the aggregators compared on
            # LFW tracks, evals/results/face_identity.md)
            d.label, d.score = "known", float(d.prob)
            d.why = f"face matches {p}: {d.prob:.0%} match probability (cos {agg:.2f} over {min(k, len(good))} best of {len(good)} frames)"
        elif len(good) >= P["min_face_frames"] and best < P["t_reject"]:
            d.label = "stranger"
            # 1 - P(known), discounted when only a few quality faces back the call (2 faces: x0.90, 4+: x1.0)
            d.score = float(min(0.99, max(0.5, (1.0 - F.match_probability(best, px)) * (0.8 + 0.05 * min(len(good), 4)))))
            d.why = f"{len(good)} quality faces, none resembles an enrolled person (best cos {best:.2f} < {P['t_reject']:.2f}; {d.score:.0%} confidence)"
        else:
            d.why = f"ambiguous face evidence ({len(good)} good, cos {agg:.2f}/{best:.2f} in [{P['t_reject']:.2f},{P['t_match']:.2f}))"
        return d
    nb = len(bodies)
    if has_body_gallery and nb >= P["min_body_frames"]:
        by = {}
        for r in recs:
            for p, s in r.body_sims.items():
                by[p] = max(by.get(p, -1.0), s)
        p, bb = max(by.items(), key=lambda kv: kv[1])
        d.person = p
        if bb >= P["t_body_known"]:
            d.label, d.score, d.why = "known_body", 0.4, f"no usable face; body resembles {p} ({bb:.2f})"
        elif bb < P["t_body_reject"] and n_obs >= P["min_track_obs"] + 1:
            d.label, d.score = "stranger_unverified", 0.35
            d.why = f"no usable face; body unlike every enrolled person (best {bb:.2f} < {P['t_body_reject']:.2f})"
        else:
            d.why = f"no usable face; body evidence inconclusive ({bb:.2f})"
        return d
    d.why = "no usable face and no body gallery/evidence"
    return d


def split_segments(recs: list[Rec], P: dict) -> list[list[Rec]]:
    """Split a track at tracker identity switches: consecutive quality faces whose embeddings disagree
    (cos < t_same with the running segment centroid) start a new segment (>=2 quality faces, else merged back).
    A switch between a known person and a stranger would otherwise let the track match 'known' and hide the stranger."""
    P = {**defaults(), **(P or {})}
    good = sorted([r for r in recs if r.good and r.emb is not None], key=lambda r: r.t)
    if len(good) < 2 * 2:
        return [recs]
    segs = [[good[0]]]
    for r in good[1:]:
        c = np.mean([g.emb for g in segs[-1]], axis=0)
        c = c / (np.linalg.norm(c) + 1e-9)
        if float(c @ r.emb) >= P["t_same"]:
            segs[-1].append(r)
        else:
            segs.append([r])
    merged = [segs[0]]
    for sg in segs[1:]:
        if len(sg) < 2 or len(merged[-1]) < 2:
            merged[-1] = merged[-1] + sg
        else:
            merged.append(sg)
    if len(merged) == 1:
        return [recs]
    cuts = [m[0].t for m in merged[1:]]
    out = [[] for _ in merged]
    for r in recs:
        out[sum(1 for c in cuts if r.t >= c)].append(r)
    return out


# ───────────────────────── evidence gathering ─────────────────────────
def pick_frames(track, k: int, spacing: float, min_h: float):
    """Frames to examine for one track. Long tracks are covered in time: the track is cut into `k` equal time bins and the largest
    box (biggest face) of each bin is taken, so a tracker identity switch late in a track (or a person who is large only briefly)
    cannot hide the rest of it. Short tracks (< k*spacing) take the largest boxes first, at least `spacing` s apart."""
    ok = [d for d in track if d.h >= min_h]
    if not ok:
        return []
    t0, t1 = min(d.t for d in ok), max(d.t for d in ok)
    if t1 - t0 >= k * spacing:
        w = (t1 - t0) / k
        bins: dict[int, object] = {}
        for d in ok:
            b = min(k - 1, int((d.t - t0) / w))
            if b not in bins or d.w * d.h > bins[b].w * bins[b].h:
                bins[b] = d
        return sorted(bins.values(), key=lambda d: d.t)
    chosen = []
    for d in sorted(ok, key=lambda d: -(d.w * d.h)):
        if all(abs(d.t - c.t) >= spacing for c in chosen):
            chosen.append(d)
        if len(chosen) >= k:
            break
    return sorted(chosen, key=lambda d: d.t)


def person_tracks(obs) -> dict:
    """Person tracks split at hard shot cuts: the tracker keeps one id across a cut when the next shot has a similarly placed
    person (compilations, camera switches), which would make two people one identity."""
    from . import observations as O
    tr = obs.tracks("coco", {"person"})
    try:
        return O.split_at_cuts(tr, O.shot_cuts(obs.video_path))
    except Exception:
        return tr


def read_frames(video_path: str, times: list[float], max_side: int = 1920) -> dict:
    from . import observations as O
    cap, _ = O._open_readable(video_path)
    out = {}
    try:
        for t in sorted(set(times)):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, fr = cap.read()
            if not ok:
                continue
            h, w = fr.shape[:2]
            s = max_side / max(h, w)
            out[t] = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else fr
    finally:
        cap.release()
    return out


def head_region(box, W, H):
    """Pixel crop (x0,y0,x1,y1) likely to contain the face of a person box (normalised)."""
    x1, y1, x2, y2 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    w, h = x2 - x1, y2 - y1
    hh = h if h < 1.4 * w else 0.45 * h          # seated/close-up/short box: use the whole box
    px = 0.10 * w
    return (int(max(0, x1 - px)), int(max(0, y1 - 0.03 * h)), int(min(W, x2 + px)), int(min(H, y1 + hh)))


def examine(frame, det, engine, gallery, P) -> Rec:
    """Detect+embed the face in the head region of one person detection and score it against the gallery."""
    from vitasense.detectors import faces as F
    H, W = frame.shape[:2]
    r = Rec(t=det.t, box=[float(x) for x in det.box])
    x0, y0, x1, y1 = head_region(det.box, W, H)
    px0, py0, px1, py1 = [int(v) for v in (det.box[0] * W, det.box[1] * H, det.box[2] * W, det.box[3] * H)]
    pc = frame[py0:py1, px0:px1]
    if pc.size:
        r.person_crop = pc
        if gallery is not None and len(gallery.body):
            bd = F.body_descriptor(pc)
            if bd is not None:
                r.body_sims = gallery.body_sims(bd)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return r
    s = 1.0
    if max(crop.shape[:2]) < 256:
        s = 256.0 / max(crop.shape[:2])
        crop_up = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    else:
        crop_up = crop
    fs = [f for f in engine.detect(crop_up) if f.score >= 0.5]
    if not fs:
        return r
    f = max(fs, key=lambda f: f.box[2] * f.box[3])
    r.face, r.det, r.face_px = True, f.score, f.box[2] / s
    r.yaw, r.sharp = F.yaw_ratio(f), F.sharpness(crop_up, f)
    fx, fy, fw, fh = f.box
    r.face_box = [(x0 + fx / s) / W, (y0 + fy / s) / H, (x0 + (fx + fw) / s) / W, (y0 + (fy + fh) / s) / H]
    r.crop = crop_up[max(0, int(fy - 0.25 * fh)):int(fy + 1.25 * fh), max(0, int(fx - 0.25 * fw)):int(fx + 1.25 * fw)]
    r.good = is_good(r, P)
    r.emb = engine.embed(crop_up, f)
    if gallery is not None and len(gallery.face_owner):
        r.sims = gallery.face_sims(r.emb)
    return r


def gather(obs, gallery, P: dict, engine=None, frames: dict | None = None) -> dict[int, list[Rec]]:
    """tid -> [Rec] for every person track long enough. `frames` may inject {t: frame} (tests)."""
    from vitasense.detectors import faces as F
    engine = engine or F.get_engine()
    tracks = {tid: tr for tid, tr in person_tracks(obs).items()
              if tid >= 0 and len(tr) >= P["min_track_obs"] and tr[-1].t - tr[0].t >= P["min_track_span"]}
    picks = {tid: pick_frames(tr, P["max_frames"], P["spacing"], P["min_box_h"]) for tid, tr in tracks.items()}
    times = sorted({d.t for ds in picks.values() for d in ds})
    out: dict[int, list[Rec]] = {}
    # decode in time-ordered chunks to bound memory (full-res frames are ~6 MB each)
    for lo in range(0, len(times), 24):
        chunk = set(times[lo:lo + 24])
        got = frames if frames is not None else read_frames(obs.video_path, chunk)
        for tid, ds in picks.items():
            for d in ds:
                if d.t in chunk and d.t in got:
                    out.setdefault(tid, []).append(examine(got[d.t], d, engine, gallery, P))
        del got
    for tid in tracks:
        out.setdefault(tid, [])
        out[tid].sort(key=lambda r: r.t)
    return out


# ───────────────────────── rule ─────────────────────────
def _save(img, d: Path, name: str):
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(p)


def evaluate_tracks(obs, cfg: dict, engine=None, frames=None):
    """-> (gallery, [(tid, track, recs, Decision)]); shared by the rule and the eval script."""
    from vitasense.lake import gallery as G
    P = {**defaults(), **{k: cfg[k] for k in DEFAULTS if k in cfg}}
    gal = G.Gallery(cfg["gallery"]) if cfg.get("gallery") else None
    if not gal:
        return gal, []
    res = gather(obs, gal, P, engine, frames)
    tracks = person_tracks(obs)
    rows = []
    for tid, recs in res.items():
        tr = tracks[tid]
        segs = split_segments(recs, P)
        for i, seg in enumerate(segs):
            sub = tr
            if len(segs) > 1:      # a split segment keeps only its own time slice of the track
                lo = tr[0].t if i == 0 else seg[0].t
                hi = tr[-1].t if i == len(segs) - 1 else segs[i + 1][0].t
                sub = [d for d in tr if lo <= d.t < hi + 1e-6] or tr
            rows.append((tid, sub, seg, decide(seg, P, bool(len(gal.body)), len(sub))))
    return gal, rows


def _emit(obs, cfg, sid, want):
    """One Candidate per stranger track (first appearance). No gallery / empty gallery -> []. Unresolved -> not emitted
    (cfg['report'] list, if given, receives every track decision for the audit/'unidentified' list)."""
    P = {**defaults(), **{k: cfg[k] for k in DEFAULTS if k in cfg}}
    gal, rows = evaluate_tracks(obs, cfg)
    if not gal:
        return []
    base = Path(cfg.get("evidence_dir") or Path(tempfile.gettempdir()) / "stranger_evidence")
    key = hashlib.md5(str(obs.video_path).encode()).hexdigest()[:8]
    out = []
    for tid, tr, recs, dec in rows:
        if isinstance(cfg.get("report"), list):
            cfg["report"].append({"track_id": tid, "start": tr[0].t, "end": tr[-1].t, **asdict(dec)})
        alert = want(dec, P)
        if not alert:
            continue
        known = dec.label.startswith("known")
        faced = [r for r in recs if r.good] or [r for r in recs if r.face]
        best = max(faced, key=lambda r: r.face_px) if faced else max(recs, key=lambda r: (r.box[2] - r.box[0]) * (r.box[3] - r.box[1]), default=None)
        ev, face_box, box = [], None, [float(x) for x in max(tr, key=lambda d: d.w * d.h).box]
        if best is not None:
            box = best.box
            face_box = best.face_box
            if best.crop is not None and best.crop.size:
                ev.append(_save(best.crop, base, f"{key}_t{tid}_s{int(round(tr[0].t * 10))}_face.jpg"))
            if best.person_crop is not None and best.person_crop.size:
                ev.append(_save(best.person_crop, base, f"{key}_t{tid}_s{int(round(tr[0].t * 10))}_person.jpg"))
        tl = [{"start_ts": round(d.t, 2), "end_ts": round(d.t + 0.5, 2), "bbox": [round(float(x), 4) for x in d.box],
               "label": (dec.person or "known person") if known else ("stranger" if dec.label == "stranger" else "stranger (unverified face)"), "track_id": int(tid)} for d in tr]
        label = (f"known person {dec.person}" if known else "stranger" if dec.label == "stranger" else "stranger (unverified face)")
        out.append(_mk(sid, obs, tr[0].t, tr[-1].t, dec.score, f"{label}: {dec.why}",
                       ev=[best.t] if best is not None else None, box=[float(x) for x in box], tids=[tid],
                       gallery=cfg["gallery"], identity=asdict(dec), face_box=face_box, evidence_crops=ev,
                       bbox_timeline=tl, bbox_source="detector", rule_verified=True,
                       frames=[r.public() for r in recs][:12]))
    return out


def rule_stranger(obs, cfg, sid):
    """cfg['with_known'] (stranger_check.run_check): also emit the tracks that match an enrolled person (identity.label == 'known'),
    so one face pass serves both scenario 3 and scenario 52; the caller splits them by `meta['identity']['label']`."""
    with_known = bool(cfg.get("with_known"))
    return _emit(obs, cfg, sid, lambda dec, P: dec.label == "stranger" or (dec.label == "stranger_unverified" and P["alert_unverified"])
                 or (with_known and dec.label == "known"))


def rule_known_person(obs, cfg, sid):
    """Scenario 52: one Candidate per track whose face matches an enrolled person (face tier only; body-only matches are not reported)."""
    return _emit(obs, cfg, sid, lambda dec, P: dec.label == "known")
