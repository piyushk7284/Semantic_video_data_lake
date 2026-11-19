"""Per-camera operator feedback: 'Not correct' / 'Correct' on a result or alert (the cheapest way to get a site below its
false-alarm budget without retraining anything).

For a source (camera) and a scenario the operator's verdicts are stored in `<state dir>/feedback.json`:

  * 'neg' (Not correct): the event's *signature* (mean, L2-normalised OpenCLIP embedding of its evidence crops) plus its
    time span. Later candidates of the same source+scenario whose signature has cosine >= NEG_SIM to a stored negative are
    rejected by the verifier, and results/alerts overlapping a rejected span are hidden in the UI straight away.
  * 'pos' (Correct): same signature. A candidate whose signature has cosine >= POS_SIM to a stored positive gets its
    verifier threshold lowered by POS_STEP per matching positive, never by more than POS_MAX and never below
    THR_FLOOR; a hard negative always wins over a positive.

The thresholds are deliberately conservative (see evals/results/feedback_eval.md for how NEG_SIM was chosen): one camera sees
the same room and people all day, so crops of a true event and of a false alarm are close in CLIP space; a loose threshold
would silently reject real events.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np

NAME = "feedback.json"
from vitasense import tuning as _tuning

_T = _tuning.section("feedback")      # thresholds: vitasense/tuning.json
NEG_SIM = _T["neg_sim"]   # cosine of event signatures at/above which a candidate is "the same false alarm again"
POS_SIM = _T["pos_sim"]   # cosine at/above which a candidate resembles a confirmed event
POS_STEP = _T["pos_step"]   # verifier-threshold reduction per matching positive
POS_MAX = _T["pos_max"]   # ... at most this much in total
THR_FLOOR = _T["thr_floor"]   # ... and never below this absolute threshold
CAP = 30            # stored examples per (source, scenario, kind); the oldest are dropped first
_LOCK = threading.Lock()


def state_dir() -> Path:
    base = os.environ.get("VITASENSE_STATE_DIR")
    if base:
        return Path(base)
    return Path(os.environ.get("VITASENSE_UPLOAD_DIR", "vitasense_uploads")).resolve().parent / ".vitasense"


def path() -> Path:
    return state_dir() / NAME


def load() -> dict:
    try:
        d = json.loads(path().read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def version() -> float:
    try:
        return path().stat().st_mtime
    except OSError:
        return 0.0


def _save(d: dict) -> None:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(p)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def signature(emb: np.ndarray) -> np.ndarray:
    """One vector for an event from the embeddings of its evidence crops (rows)."""
    emb = np.atleast_2d(np.asarray(emb, dtype=np.float32))
    return _unit(emb.mean(axis=0))


def add(source: str, sid: int, sig, kind: str, start: float = 0.0, end: float = 0.0) -> dict:
    """Store one verdict; kind in {'neg', 'pos'}. Returns the new {'neg': n, 'pos': n} counts for the source+scenario."""
    assert kind in ("neg", "pos")
    rec = {"emb": [round(float(x), 4) for x in _unit(sig)] if sig is not None else [], "start": round(float(start), 2),
           "end": round(float(end), 2), "ts": time.time()}
    with _LOCK:
        d = load()
        slot = d.setdefault(str(source), {}).setdefault(str(int(sid)), {"neg": [], "pos": []})
        # opposite verdict for the same span is superseded
        other = "pos" if kind == "neg" else "neg"
        slot[other] = [r for r in slot[other] if not _overlaps(r, start, end)]
        slot[kind] = [r for r in slot[kind] if not _overlaps(r, start, end)][-(CAP - 1):] + [rec]
        _save(d)
        return {"neg": len(slot["neg"]), "pos": len(slot["pos"])}


def _overlaps(r: dict, start: float, end: float, min_frac: float = 0.5) -> bool:
    a, b = float(r.get("start", 0)), float(r.get("end", 0))
    inter = min(b, end) - max(a, start)
    return inter > 0 and inter >= min_frac * max(min(b - a, end - start), 1e-6)


def entries(source: str, sid: int, kind: str) -> list:
    return load().get(str(source), {}).get(str(int(sid)), {}).get(kind, [])


def counts(source: str | None = None) -> dict:
    """{'neg': n, 'pos': n} over all scenarios of `source` (or over everything when source is None)."""
    n = {"neg": 0, "pos": 0}
    for src, per in load().items():
        if source is not None and src != source:
            continue
        for slot in per.values():
            n["neg"] += len(slot.get("neg", []))
            n["pos"] += len(slot.get("pos", []))
    return n


def rejected(source: str, sid: int | None, start: float, end: float) -> bool:
    """True when the operator already marked an overlapping span of this source+scenario as not correct (UI-side hiding).
    `sid` None/0 (generic search results) matches a rejection made on any scenario of the source."""
    per = load().get(str(source), {})
    slots = per.values() if not sid else [per.get(str(int(sid)), {})]
    return any(_overlaps(r, start, end) for slot in slots for r in slot.get("neg", []))


def _sims(source: str, sid: int, sig, kind: str) -> list[float]:
    s = _unit(sig)
    out = []
    for r in entries(source, sid, kind):
        e = r.get("emb") or []
        if len(e) == len(s):
            out.append(float(np.dot(s, np.asarray(e, dtype=np.float32))))
    return out


def judge(source: str, sid: int, sig) -> tuple[bool, float, float, float]:
    """Verifier hook. -> (reject, threshold_delta, max_neg_sim, max_pos_sim); threshold_delta <= 0 lowers the threshold."""
    neg, pos = _sims(source, sid, sig, "neg"), _sims(source, sid, sig, "pos")
    mn, mp = max(neg, default=-1.0), max(pos, default=-1.0)
    if mn >= NEG_SIM:
        return True, 0.0, mn, mp
    n_pos = sum(s >= POS_SIM for s in pos)
    return False, -min(POS_MAX, POS_STEP * n_pos), mn, mp


def clear(source: str, sid: int | None = None) -> None:
    """Forget a source's feedback (all scenarios, or one)."""
    with _LOCK:
        d = load()
        if sid is None:
            d.pop(str(source), None)
        else:
            d.get(str(source), {}).pop(str(int(sid)), None)
        _save(d)


def has_any(source: str, sid: int) -> bool:
    slot = load().get(str(source), {}).get(str(int(sid)))
    return bool(slot and (slot.get("neg") or slot.get("pos")))


# ── event signatures from video frames (UI side; same crop recipe as verifier.extract_evidence) ──
def event_signature(video_path: str, start: float, end: float, bbox, sid: int, k: int = 3, pad: float = 0.4):
    """Embed up to k frames of [start, end] (cropped to `bbox` with padding unless the scenario is whole-scene) and return
    their signature, or None when no frame can be read. Loads the OpenCLIP model of the verifier (unload it afterwards)."""
    import cv2
    from PIL import Image
    from . import verifier as V
    from .observations import grab_frame
    full = int(sid or 0) in V.FULL_FRAME
    crop = (not full) and bbox is not None and len(bbox) >= 4 and (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) < 0.6
    ts = [start + (end - start) * (i + 0.5) / k for i in range(k)] if end - start > 0.5 else [(start + end) / 2.0]
    ims = []
    for t in ts:
        fr = grab_frame(video_path, float(t), 1280)
        if fr is None:
            continue
        if crop:
            H, W = fr.shape[:2]
            x1, y1, x2, y2 = bbox[:4]
            pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
            fr = fr[int(max(0, y1 - ph) * H): int(min(1, y2 + ph) * H), int(max(0, x1 - pw) * W): int(min(1, x2 + pw) * W)]
            if fr.size == 0:
                continue
        ims.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
    if not ims:
        return None
    return signature(V.embed_pil(ims))
