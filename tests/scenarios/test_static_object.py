import numpy as np

from vitasense.detectors.static_object import find_static_objects


def frames(n, drop_at=None, moving=False, size=(90, 160)):
    out, ts = [], []
    rng = np.random.default_rng(0)
    for i in range(n):
        f = np.full(size, 100, np.uint8)
        f += rng.integers(0, 3, size, dtype=np.uint8)
        if drop_at is not None and i >= drop_at:
            f[60:70, 100:112] = 220                      # object dropped and left
        if moving:
            x = (i * 4) % 140
            f[20:30, x:x + 10] = 230
        out.append(f); ts.append(i * 0.5)
    return out, ts


def test_dropped_object_is_found_and_static_time_estimated():
    g, t = frames(100, drop_at=20)
    ev = find_static_objects(g, t, min_sec=6.0)
    assert len(ev) == 1
    e = ev[0]
    assert 8.0 <= e["t0"] <= 11.5 and e["t1"] >= 45 and 0.55 < e["box"][1] < 0.8


def test_empty_scene_and_moving_blob_give_nothing():
    g, t = frames(100)
    assert find_static_objects(g, t) == []
    g, t = frames(100, moving=True)
    assert find_static_objects(g, t) == []


def test_person_boxes_mask_the_object():
    g, t = frames(100, drop_at=20)
    box = (95 / 160, 55 / 90, 118 / 160, 75 / 90)
    assert find_static_objects(g, t, {x: [box] for x in t}) == []


def test_global_lighting_change_is_ignored():
    g, t = frames(100)
    g = [f if i < 30 else np.clip(f.astype(int) + 60, 0, 255).astype(np.uint8) for i, f in enumerate(g)]
    assert find_static_objects(g, t) == []


def test_too_short_input():
    assert find_static_objects([np.zeros((9, 9), np.uint8)] * 2, [0, 1]) == []
