"""Synthetic-clip tests for detectors/fire_cues: flames pass, brake lights / static lamps / sunsets are suppressed."""
import cv2
import numpy as np
import pytest

from vitasense.detectors import fire_cues as FC


def _write(path, frames, fps=10):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    return str(path)


_BASE = np.random.default_rng(42).normal(60, 25, (120, 160, 3))      # fixed textured scene, same shot every frame


def _bg(rng, h=120, w=160):
    return np.clip(_BASE + rng.normal(0, 1.5, _BASE.shape), 0, 255).astype(np.uint8)


def _flame(rng, t):
    f = _bg(rng)
    for k in range(40):                      # flickering orange blob: random pixels re-drawn every frame
        y, x = int(70 + rng.integers(-25, 15)), int(80 + rng.integers(-22, 22))
        f[max(0, y - 3):y + 3, max(0, x - 3):x + 3] = (30, 140 + int(rng.integers(0, 60)), 255)
    return f


def _lamp(rng, color):
    f = _bg(rng)
    f[80:96, 40:60] = color                  # static, saturated block (brake light / lamp)
    f[80:96, 100:120] = color
    return f


def _series(tmp_path, frames, name="c.mp4"):
    s, _ = FC.cue_series(_write(tmp_path / name, frames), sample_fps=5.0)
    return s


def _hits(series, conf=0.8):
    return [dict(t=w["t"], conf=conf, cls="fire") for w in series]


def test_flickering_flame_is_an_event(tmp_path):
    rng = np.random.default_rng(0)
    s = _series(tmp_path, [_flame(rng, i) for i in range(80)])
    ev = FC.fire_events(s, _hits(s))
    assert ev and ev[0]["end"] - ev[0]["start"] >= 2.0


def test_red_brake_lights_are_suppressed(tmp_path):
    rng = np.random.default_rng(1)
    s = _series(tmp_path, [_lamp(rng, (20, 20, 235)) for _ in range(80)])      # BGR pure red
    assert FC.fire_events(s, _hits(s)) == []


def test_static_orange_lamp_or_sunset_is_suppressed(tmp_path):
    rng = np.random.default_rng(2)
    s = _series(tmp_path, [_lamp(rng, (30, 150, 255)) for _ in range(80)])     # static orange
    assert FC.fire_events(s, _hits(s), dict(need_motion_colour=True)) == []
    assert FC.fire_events(s, _hits(s)) != []        # without the static-colour gate only the red-lamp rule applies


def test_hits_across_hard_cuts_do_not_persist(tmp_path):
    rng = np.random.default_rng(5)
    frames = []
    for blk in range(8):                              # 8 different 'shots' of 1.2 s, each with different content
        base = np.random.default_rng(100 + blk).integers(0, 255, (120, 160, 3)).astype(np.uint8)
        frames += [np.clip(base // 2 + rng.integers(0, 5, base.shape), 0, 255).astype(np.uint8) for _ in range(12)]
    s = _series(tmp_path, frames, "cuts.mp4")
    assert sum(w["corr"] < 0.5 for w in s) >= 6
    assert FC.fire_events(s, _hits(s), dict(min_dur=3.0, min_cue=0.0)) == []
    assert FC.fire_events(s, _hits(s), dict(min_dur=3.0, cut_corr=-2.0, min_cue=0.0)) != []   # same hits, cuts ignored


def test_short_or_sparse_hits_are_not_events(tmp_path):
    rng = np.random.default_rng(3)
    s = _series(tmp_path, [_flame(rng, i) for i in range(80)])
    assert FC.fire_events(s, _hits(s)[:2]) == []            # < min_hits
    assert FC.fire_events(s, _hits(s, conf=0.1)) == []      # below detector confidence


def test_explosion_needs_flash_then_fire_not_lamp_switch(tmp_path):
    rng = np.random.default_rng(4)
    dark = [np.clip(_bg(rng) // 3, 0, 255).astype(np.uint8) for _ in range(30)]
    blast = []
    for i in range(30):
        f = np.full((120, 160, 3), 252, np.uint8) if i < 3 else _flame(rng, i)
        blast.append(f)
    s = _series(tmp_path, dark + blast, "boom.mp4")
    assert FC.explosion_events(s), "flash followed by flames should be flagged"
    lamp_on = dark + [np.full((120, 160, 3), 252, np.uint8)] * 30             # lights switched on: no flames after
    s2 = _series(tmp_path, lamp_on, "lamp.mp4")
    assert FC.explosion_events(s2) == []


def test_runs_merge_gap():
    assert FC._runs([0, 1, 2, 10, 11], 2.5) == [(0, 2), (10, 11)]


def test_confirm_features_lamp_vs_flame(tmp_path):
    rng = np.random.default_rng(6)
    flame = _write(tmp_path / "f.mp4", [_flame(rng, i) for i in range(80)])
    lamp = _write(tmp_path / "l.mp4", [_lamp(rng, (20, 20, 235)) for _ in range(80)])
    calls = []
    f = FC.confirm_features(flame, 0.0, 7.0, cut_corr=0.3, second=lambda v, t: calls.append(t) or 0.9)
    assert f["shot_dur"] >= 6.0 and f["cue_red_ratio"] < 0.5 and f["agree_hits"] == 12 and len(calls) == 12
    g = FC.confirm_features(lamp, 0.0, 7.0)
    assert g["cue_red_ratio"] > 0.5 and "agree_hits" not in g
    from vitasense.scenarios.verifier import apply_gates
    cal = {"max": {"cue_red_ratio": 0.5}, "min": {"shot_dur": 5}}
    assert apply_gates(cal, f) is None and "cue_red_ratio" in apply_gates(cal, g)


def test_boot_recall_ci():
    import sys
    sys.path.insert(0, "scripts")
    import eval_fire
    lo, hi = eval_fire.boot_recall([(1, 1, 1)] * 10)
    assert lo == hi == 1.0
    lo, hi = eval_fire.boot_recall([(1, 1, 1)] * 5 + [(0, 0, 1)] * 5)
    assert 0.1 < lo < 0.5 < hi < 0.9
