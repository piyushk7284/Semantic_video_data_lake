"""Cheap frame-difference motion gating for the ingest detector loop (no models, numpy + cv2 only).

``MotionGate.update(frame, ts, force=False)`` -> True when the frame should go to the detector. A frame is skipped
only when (a) its downscaled, blurred difference against the *last processed* reference frame is below threshold
(comparing to the last processed frame, not the previous one, so slow drift accumulates and is not missed), and
(b) fewer than ``heartbeat_s`` seconds passed since the last processed frame (a heartbeat frame always runs, so slow or
nearly static objects are still seen and tracks keep their hit count). ``force`` (specialist-due frames) never skips.
Skipped frames are handled by the caller by carrying the previous detections forward (no new crops).

Also holds two small per-track helpers used to cut CLIP work: ``TrackCropBank`` (top-k crops by area*conf) and
``ema_update`` (one running embedding per track). They are pure and not wired into ingest by default: the lake already
embeds exactly one crop per track, so they are for callers that want multi-crop quality at the same cost.

Env: VITASENSE_MOTION_GATE (0/1), VITASENSE_MOTION_THR (mean abs diff on 0-255, default 1.5),
VITASENSE_MOTION_PIX (changed-pixel fraction, default 0.01), VITASENSE_MOTION_HEARTBEAT (seconds, default 0.4).
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from vitasense import config as _cfg

_SIZE = (160, 90)


def enabled() -> bool:
    return str(_cfg.env("VITASENSE_MOTION_GATE", "0")).strip().lower() in ("1", "true", "yes", "on")


class MotionGate:
    def __init__(self, thr: float = None, pix_frac: float = None, heartbeat_s: float = None, pix_delta: int = 18):
        self.thr = float(_cfg.env("VITASENSE_MOTION_THR", 1.5)) if thr is None else float(thr)
        self.pix_frac = float(_cfg.env("VITASENSE_MOTION_PIX", 0.01)) if pix_frac is None else float(pix_frac)
        self.heartbeat_s = float(_cfg.env("VITASENSE_MOTION_HEARTBEAT", 0.4)) if heartbeat_s is None else float(heartbeat_s)
        self.pix_delta = int(pix_delta)
        self._ref: Optional[np.ndarray] = None
        self._ref_ts: Optional[float] = None
        self.n_seen = 0
        self.n_run = 0

    @staticmethod
    def _small(frame) -> np.ndarray:
        g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, _SIZE, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(g, (5, 5), 0)

    def score(self, g: np.ndarray) -> tuple:
        if self._ref is None:
            return 255.0, 1.0
        d = cv2.absdiff(g, self._ref)
        return float(d.mean()), float((d > self.pix_delta).mean())

    def update(self, frame, ts: float, force: bool = False) -> bool:
        """True = run the detector on this frame."""
        self.n_seen += 1
        g = self._small(frame)
        run = bool(force) or self._ref is None or (ts - self._ref_ts) >= self.heartbeat_s - 1e-6
        if not run:
            m, p = self.score(g)
            run = m >= self.thr or p >= self.pix_frac
        if run:
            self._ref, self._ref_ts = g, float(ts)
            self.n_run += 1
        return run

    def reset(self) -> None:
        self._ref = self._ref_ts = None

    @property
    def skip_rate(self) -> float:
        return 0.0 if not self.n_seen else 1.0 - self.n_run / self.n_seen


class TrackCropBank:
    """Keeps the k best crops per track by score (area * conf)."""

    def __init__(self, k: int = 3):
        self.k = int(k)
        self._b: dict = {}

    def add(self, tid, crop, area: float, conf: float = 1.0) -> None:
        lst = self._b.setdefault(tid, [])
        lst.append((float(area) * max(float(conf), 1e-3), len(lst), crop))
        if len(lst) > self.k:
            lst.sort(key=lambda x: -x[0])
            del lst[self.k:]

    def top(self, tid) -> list:
        return [c for _, _, c in sorted(self._b.get(tid, []), key=lambda x: -x[0])]


def ema_update(prev: Optional[np.ndarray], feat: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """EMA of L2-normalised embeddings, re-normalised: one embedding per track however many crops were encoded."""
    f = np.asarray(feat, dtype=np.float32).reshape(-1)
    f = f / max(float(np.linalg.norm(f)), 1e-8)
    if prev is None:
        return f
    e = alpha * f + (1.0 - alpha) * np.asarray(prev, dtype=np.float32).reshape(-1)
    return e / max(float(np.linalg.norm(e)), 1e-8)
