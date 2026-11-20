"""CLIP zero-shot "people fighting" score over time for the fight rule (scenario 30). No training: fixed prompts, fixed encoder.

The pose-interaction model (rules_violence.py) sees motion and body geometry but not the scene; CLIP sees the scene but not motion. On CCTV
clips (SCVD, 1280x720) they are complementary: Violence-vs-Normal AUC pose 0.81, CLIP 0.86, average of the two 0.91 (clip level, exploratory).
One frame every `step` seconds is embedded with ViT-B/32 (the same open_clip model as the lake) and scored as the softmax mass of the fight
prompts against calm / look-alike prompts. Cached per video (mtime + size) so a re-run costs nothing.
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache

from pathlib import Path

import numpy as np

from vitasense import tuning as _tuning

def prompts() -> tuple[list, list]:
    """(fight prompts, calm prompts) -- vitasense/tuning.json "fight_clip"."""
    t = _tuning.section("fight_clip")
    return list(t["fight_prompts"]), list(t["calm_prompts"])


def _step() -> float:
    return float(_tuning.get("fight_clip", "step"))


@lru_cache(maxsize=1)
def _model():
    import open_clip
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    m = m.to(dev).eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    with torch.no_grad():
        fight, calm = prompts()
        t = m.encode_text(tok(fight + calm).to(dev))
        t = t / t.norm(dim=-1, keepdim=True)
    return m, pre, t, dev


def unload() -> None:
    _model.cache_clear()
    import gc
    gc.collect()


def _cache_path(video_path: str, step: float, cache_dir) -> Path | None:
    if not cache_dir:
        return None
    st = os.stat(video_path)
    h = hashlib.md5(f"{os.path.abspath(video_path)}|{st.st_size}|{int(st.st_mtime)}|{step}|{prompts()}".encode()).hexdigest()[:16]   # prompts are part of the key: editing them invalidates the cache
    return Path(cache_dir) / f"fightclip_{h}.npz"


def series(video_path: str, step: float | None = None, cache_dir=None):
    """(times, scores): fight-prompt probability of the frame at each `step` seconds (times are frame centres)."""
    step = float(step or _step())
    cp = _cache_path(video_path, step, cache_dir)
    if cp is not None and cp.exists():
        z = np.load(cp)
        return z["t"], z["c"]
    import cv2
    import torch
    from PIL import Image
    m, pre, T, dev = _model()
    n_fight = len(prompts()[0])
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    every = max(1, int(round(step * fps)))
    ts, ims, i = [], [], 0
    while i < n:
        if not cap.grab():
            break
        if i % every == 0:
            ok, f = cap.retrieve()
            if ok:
                ims.append(pre(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))))
                ts.append(i / fps)
        i += 1
    cap.release()
    if not ims:
        return np.zeros(0), np.zeros(0)
    out = []
    with torch.no_grad():
        for k in range(0, len(ims), 32):
            e = m.encode_image(torch.stack(ims[k:k + 32]).to(dev))
            e = e / e.norm(dim=-1, keepdim=True)
            out.append((100 * e @ T.T).softmax(-1)[:, :n_fight].sum(-1).cpu().numpy())
    t, c = np.array(ts), np.concatenate(out)
    if cp is not None:
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cp, t=t, c=c)
    return t, c


def at(times, ct, cs, half: float = 1.0):
    """Max CLIP score within +-half s of each time (a fight window is 2 s long; the max keeps a short burst of evidence)."""
    ct, cs = np.asarray(ct), np.asarray(cs)
    if not len(ct):
        return np.zeros(len(times))
    return np.array([cs[(ct >= t - half) & (ct <= t + half)].max() if ((ct >= t - half) & (ct <= t + half)).any()
                     else cs[np.argmin(np.abs(ct - t))] for t in times])
