import numpy as np

from vitasense.detectors import motion_gate as MG
from vitasense.lake.data_lake import SemanticVideoDataLake as L


def _frame(v=100, box=None):
    f = np.full((180, 320, 3), v, np.uint8)
    if box:
        x, y, w, h = box
        f[y:y + h, x:x + w] = 255
    return f


def test_static_frames_skipped_with_heartbeat():
    g = MG.MotionGate(thr=1.5, pix_frac=0.01, heartbeat_s=1.0)
    runs = [g.update(_frame(), t * 0.2) for t in range(11)]   # 5 fps, 2 s static
    assert runs[0] is True
    assert runs[1:5] == [False] * 4 and runs[5] is True        # heartbeat after 1.0 s
    assert runs[10] is True
    assert g.skip_rate > 0.5


def test_motion_triggers_and_force():
    g = MG.MotionGate(thr=1.5, pix_frac=0.01, heartbeat_s=10.0)
    assert g.update(_frame(), 0.0)
    assert not g.update(_frame(), 0.2)
    assert g.update(_frame(box=(50, 50, 80, 80)), 0.4)         # object appears
    assert not g.update(_frame(box=(50, 50, 80, 80)), 0.6)
    assert g.update(_frame(), 0.8, force=True)                 # force never skips


def test_slow_drift_accumulates_against_last_processed():
    g = MG.MotionGate(thr=100.0, pix_frac=0.01, heartbeat_s=10.0)
    g.update(_frame(), 0.0)
    ran = [g.update(_frame(box=(10 + 4 * i, 40, 40, 40)), 0.2 * (i + 1)) for i in range(20)]
    assert any(ran)                                            # slow mover eventually exceeds the reference diff


def test_env_switch(monkeypatch):
    monkeypatch.delenv("VITASENSE_MOTION_GATE", raising=False)
    off = MG.enabled()
    monkeypatch.setenv("VITASENSE_MOTION_GATE", "1")
    assert MG.enabled() is True and (off in (True, False))
    monkeypatch.setenv("VITASENSE_MOTION_GATE", "0")
    assert MG.enabled() is False


def test_crop_bank_top3_and_ema():
    b = MG.TrackCropBank(3)
    for i, a in enumerate([5, 1, 9, 7, 3]):
        b.add(1, i, area=a)
    assert b.top(1) == [2, 3, 0]
    e = MG.ema_update(None, np.array([1.0, 0.0]))
    e = MG.ema_update(e, np.array([0.0, 1.0]))
    assert abs(float(np.linalg.norm(e)) - 1.0) < 1e-5 and e[0] > 0 and e[1] > 0


def test_keep_tracklet_floor():
    big = dict(max_conf=0.3, max_area=0.2 * 100, frame_size=(10, 10), class_votes={"person": 5}, timeline=[0] * 5)
    small_low = dict(max_conf=0.3, max_area=0.5, frame_size=(100, 100), class_votes={"tv": 5}, timeline=[0] * 5)
    small_ok = dict(max_conf=0.6, max_area=0.5, frame_size=(100, 100), class_votes={"tv": 5}, timeline=[0] * 5)
    small_few = dict(max_conf=0.6, max_area=0.5, frame_size=(100, 100), class_votes={"tv": 2}, timeline=[0] * 2)
    no_conf = dict(max_conf=0.0, max_area=0.5, frame_size=(100, 100), class_votes={"person": 2}, timeline=[0])
    assert L._keep_tracklet(big) and L._keep_tracklet(small_ok) and L._keep_tracklet(no_conf)
    assert not L._keep_tracklet(small_low) and not L._keep_tracklet(small_few)
