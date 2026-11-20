"""Cascade stage 2 for fight (30) / aggression (53): a small Kinetics-400 video network run ONLY on the candidate windows.

The always-on stage is the pose-interaction model (`rules_violence`, ms per video). For each candidate event (a few per hour of
footage) this module scores up to three 2.5 s sub-windows with torchvision S3D (8.3 M parameters, Kinetics-400 weights, MPS on the
M1) and turns the 400-way output into one cue: the probability mass on the violent Kinetics actions (boxing, wrestling, slapping,
kicks, sword fighting, capoeira, arm wrestling). The cue is zero-shot (no violence-specific training), complements the pose features
(RGB appearance + motion vs skeleton geometry) and costs ~0.3 s per window, so total cost scales with the number of candidates, not
with video length. `scripts/violence_cascade.py` fits the tiny fusion head (pose p, cue) on dev and reports on test.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

VIOLENT_K400 = (6, 43, 105, 152, 258, 259, 302, 314, 345, 395)   # arm wrestling, capoeira, drop kick, high kick, punching bag/person, side kick, slapping, sword fighting, wrestling
NFRAMES, WIN_S, MAX_WINDOWS = 16, 2.5, 3
MODELS_DIR = Path(os.environ.get("TORCH_HOME") or Path(__file__).resolve().parents[3] / "models" / "torch")


def _device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=1)
def _net():
    import torch
    from torchvision.models.video import S3D_Weights, s3d
    torch.hub.set_dir(str(MODELS_DIR))
    m = s3d(weights=S3D_Weights.KINETICS400_V1).eval().to(_device())
    return m


def unload():
    _net.cache_clear()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def sub_windows(s: float, e: float, peak_t: float | None = None, dur: float | None = None):
    """Up to MAX_WINDOWS non-identical 2.5 s windows covering the event: around the peak, near the start, near the end."""
    L = min(WIN_S, max(e - s, 1.0))
    cands = [peak_t if peak_t is not None else 0.5 * (s + e), s + 0.5 * L, e - 0.5 * L]
    out = []
    for c in cands:
        a = max(0.0, c - 0.5 * L)
        if dur:
            a = min(a, max(0.0, dur - L))
        if all(abs(a - o[0]) >= 0.75 for o in out):
            out.append((a, a + L))
    return out[:MAX_WINDOWS]


def read_clip(video_path: str, a: float, b: float, nframes: int = NFRAMES, height: int = 224):
    """[3, T, H, W] float tensor in [0,1] (aspect preserved, height `height`, width capped at 2x) or None."""
    import cv2
    import torch
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    try:
        for t in np.linspace(a, b, nframes, endpoint=False):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, fr = cap.read()
            if not ok:
                if frames:
                    frames.append(frames[-1])
                continue
            h, w = fr.shape[:2]
            nw = int(min(max(round(w * height / h / 8) * 8, height), 2 * height))
            frames.append(cv2.cvtColor(cv2.resize(fr, (nw, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) < nframes // 2:
        return None
    while len(frames) < nframes:
        frames.append(frames[-1])
    x = torch.from_numpy(np.stack(frames[:nframes])).permute(3, 0, 1, 2).float() / 255.0
    mean = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)
    return (x - mean) / std


def score_windows(video_path: str, wins) -> list[dict]:
    """[{a,b,viol,vmax,top}] per window: probability mass on the violent Kinetics classes (+ strongest single class)."""
    import torch
    net, dev = _net(), _device()
    out = []
    for a, b in wins:
        x = read_clip(video_path, a, b)
        if x is None:
            continue
        with torch.no_grad():
            p = torch.softmax(net(x.unsqueeze(0).to(dev)).float(), dim=1)[0].cpu().numpy()
        v = p[list(VIOLENT_K400)]
        out.append(dict(a=float(a), b=float(b), viol=float(v.sum()), vmax=float(v.max()), top=int(p.argmax()), top_p=float(p.max())))
    return out


def event_cue(scored: list[dict]) -> float:
    """Event-level cue = the strongest window (a fight is a burst inside a longer candidate)."""
    return max((w["viol"] for w in scored), default=0.0)
