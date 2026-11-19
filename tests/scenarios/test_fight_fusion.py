"""Fused fight point: pose-model probability averaged with a CLIP zero-shot fight score (rules_violence.fused_probs). Off unless cfg fuse_clip."""
import numpy as np

from vitasense.scenarios import fight_clip as FC
from vitasense.scenarios import rules_violence as RV


class _Obs:
    video_path = "x.mp4"
    duration = 10.0


def test_fused_is_the_average_of_pose_and_clip(monkeypatch):
    ts = np.arange(0.0, 6.0, 0.5)
    monkeypatch.setattr(RV, "window_probs", lambda obs, cfg=None, model=None: (ts, np.full(len(ts), 0.4)))
    monkeypatch.setattr(FC, "series", lambda path, step=1.0, cache_dir=None: (np.arange(0.0, 7.0), np.full(7, 0.9)))
    t, f = RV.fused_probs(_Obs())
    assert np.allclose(f, 0.5 * 0.4 + 0.5 * 0.9)


def test_fused_decoder_fires_where_the_pose_only_point_does_not():
    ts = list(np.arange(0.0, 8.0, 0.5))
    p = np.full(len(ts), 0.6)                    # pose model alone: below the shipped fight point (hi 0.85)
    fused = 0.5 * p + 0.5 * 0.95                 # CLIP agrees
    assert not RV.decode(ts, list(p), {**RV.DEFAULTS["fight"], "hi": 0.85, "lo": 0.595})
    assert RV.decode(ts, list(fused), RV.fused_decode())


def test_fused_decoder_ignores_a_short_blip():
    ts = list(np.arange(0.0, 8.0, 0.5))
    f = np.full(len(ts), 0.2); f[6] = 0.9        # one window
    assert not RV.decode(ts, list(f), RV.fused_decode())


def test_clip_at_uses_the_max_nearby():
    ct, cs = np.arange(0.0, 5.0), np.array([0.1, 0.1, 0.9, 0.1, 0.1])
    assert FC.at([2.5], ct, cs, half=1.0)[0] == 0.9
    assert FC.at([0.0], ct, cs, half=0.4)[0] == 0.1
