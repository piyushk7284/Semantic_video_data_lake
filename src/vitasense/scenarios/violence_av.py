"""Audio-visual fusion for fight (30) / aggression (53): AudioSet cues per pose window.

The pose-interaction model (`rules_violence`) cannot hear. Real fights are loud: shouting / screaming / grunts / impact sounds (slap,
thump, bang, smash) / crowd noise, so the EfficientAT AudioSet tagger already used for cry and glass-break (`detectors.audio_events`,
mn10_as, ONNX CPU, ~15 ms per 2 s window) supplies 22 extra window features: for each of 11 sound groups the max probability inside
the pose window and that max minus the clip's median (so a movie that is loud throughout does not count as "loud now").
Music and speech groups are included as negative evidence (soundtrack, conversation).

`window_matrix_av(obs, audio)` = pose features (28) + audio features (22); `audio` is `(centres, P[N,527])` or None (no audio track:
callers fall back to the pose-only model). The fused model is a separate JSON (`violence_av_model.json`, same TreeModel format).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import rules_violence as V
from .rules_fall_ml import TreeModel

MODEL_PATH = Path(__file__).with_name("violence_av_model.json")
# AudioSet ontology indices (models/audioset_labels.csv)
GROUPS = {
    "shout": (8, 9, 10, 11, 12, 13),       # Shout, Bellow, Whoop, Yell, Battle cry, Children shouting
    "scream": (14,),
    "grunt": (38, 39, 41, 45),             # Groan, Grunt, Breathing, Pant
    "impact": (440, 460, 466, 467, 469, 470),   # Crack, Thump, Bang, Slap, Smash, Breaking
    "shot": (426, 427, 428, 429, 433),     # Explosion, Gunshot, Machine gun, Fusillade, Firecracker
    "speech": (0, 1, 2, 3),
    "crowd": (66, 68, 69, 70),             # Cheering, Chatter, Crowd, Hubbub
    "music": (137, 138, 267, 270),
    "laugh": (16, 17, 20),
    "cry": (22,),
    "siren": (310, 323, 396, 400),
}
AUDIO_FEATURES = [f"{g}_{k}" for g in GROUPS for k in ("max", "rel")]
FEATURES = V.FEATURES + AUDIO_FEATURES


def group_series(P: np.ndarray) -> dict:
    """{group: per-audio-window score} (max over the group's AudioSet classes)."""
    P = np.asarray(P, np.float32)
    return {g: P[:, list(ix)].max(axis=1) if len(P) else np.zeros(0) for g, ix in GROUPS.items()}


def audio_window_features(centres, P, starts, win: float = V.WIN) -> np.ndarray:
    """[len(starts) x 22]: for each pose window [t, t+win) the max / relative-max of every sound group over audio windows whose
    centre lies in the pose window (an audio window is 2 s long, so centres are the localisation)."""
    centres = np.asarray(centres, float)
    S = group_series(P)
    base = {g: float(np.median(s)) if len(s) else 0.0 for g, s in S.items()}
    out = np.zeros((len(starts), len(AUDIO_FEATURES)))
    for i, t in enumerate(starts):
        sel = (centres >= t + 0.25) & (centres <= t + win - 0.25)
        if not sel.any():
            sel = np.abs(centres - (t + 0.5 * win)) <= 1.0
        for j, g in enumerate(GROUPS):
            m = float(S[g][sel].max()) if sel.any() else 0.0
            out[i, 2 * j], out[i, 2 * j + 1] = m, m - base[g]
    return out


def window_matrix_av(obs, audio, cfg: dict | None = None):
    ts, X = V.window_matrix(obs, cfg)
    if not len(ts):
        return ts, np.zeros((0, len(FEATURES)))
    A = audio_window_features(*audio, ts) if audio is not None else np.full((len(ts), len(AUDIO_FEATURES)), V.NAN_FILL)
    return ts, np.hstack([X, A])


@lru_cache(maxsize=1)
def load_model() -> TreeModel | None:
    try:
        m = TreeModel(json.loads(MODEL_PATH.read_text()))
        m.cols = None
        return m
    except (OSError, ValueError, KeyError):
        return None
