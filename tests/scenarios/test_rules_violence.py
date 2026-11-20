"""Fight (30) / aggression (53) learned pose-interaction features, decoding, and the vandalism (54) person-at-parked-object rule."""
import numpy as np

from vitasense.scenarios import rules_vandal as VD
from vitasense.scenarios import rules_violence as V
from vitasense.scenarios.observations import Det, VideoObs


def _kp(cx, top, h, arm_up=False, phase=0.0):
    """17x3 COCO keypoints of a standing person; the wrists swing (fast articulated motion) when `phase` varies."""
    k = [[cx, top + 0.5 * h, 0.0] for _ in range(17)]
    k[0] = [cx, top + 0.08 * h, 0.9]
    k[5] = [cx - 0.04, top + 0.25 * h, 0.9]; k[6] = [cx + 0.04, top + 0.25 * h, 0.9]
    k[11] = [cx - 0.03, top + 0.55 * h, 0.9]; k[12] = [cx + 0.03, top + 0.55 * h, 0.9]
    k[9] = [cx - 0.04 + 0.12 * phase, top + (0.1 if arm_up else 0.5) * h, 0.9]
    k[10] = [cx + 0.04 - 0.12 * phase, top + 0.45 * h, 0.9]
    return k


def _obs(fight: bool, dur=8.0, fps=6.0):
    obs = VideoObs(video_path="/x/v.mp4", duration=dur, fps=30.0, size=(1280, 720), sample_fps=fps)
    pose, mo, times = [], [], []
    t, i = 0.0, 0
    while t <= dur:
        phase = (1.0 if i % 2 else -1.0) if fight else 0.0
        gap = 0.04 if fight else 0.4
        for cx, tid in ((0.40, 1), (0.40 + 0.1 + gap, 2)):
            box = (cx - 0.05, 0.2, cx + 0.05, 0.8)
            pose.append(Det(t, "person", 0.9, box, tid, _kp(cx, 0.2, 0.6, arm_up=fight, phase=phase)))
        times.append(t); mo.append(40.0 if fight else 2.0)
        t += 1 / fps; i += 1
    obs.dets = {"pose": pose, "coco": []}
    obs.times, obs.motion = times, mo
    return obs


def test_feature_vector_length_and_fight_signature():
    ts, Xf = V.window_matrix(_obs(True))
    _, Xn = V.window_matrix(_obs(False))
    assert Xf.shape[1] == len(V.FEATURES) and len(ts) == len(Xf) > 5
    f = {n: i for i, n in enumerate(V.FEATURES)}
    assert Xf[:, f["limb_max"]].mean() > 3 * max(Xn[:, f["limb_max"]].mean(), 0.1)      # swinging arms vs standing still
    assert Xf[:, f["close_frac"]].mean() > 0.9 and Xn[:, f["close_frac"]].mean() == 0.0
    assert Xf[:, f["m_mean"]].mean() > Xn[:, f["m_mean"]].mean()


def test_decode_extends_window_and_respects_min_len():
    ts = [i * 0.5 for i in range(20)]
    p = [0.1] * 6 + [0.9] * 6 + [0.1] * 8
    ev = V.decode(ts, p, dict(hi=0.5, lo=0.35, gap=1.0, smooth=1, min_len=2.0, max_len=20.0, pad=0.0), 30.0)
    assert len(ev) == 1 and ev[0][0] == 3.0 and ev[0][1] > 5.5 + 1.0 and ev[0][2] == 0.9
    assert V.decode(ts, p, dict(hi=0.5, lo=0.35, gap=1.0, smooth=1, min_len=20.0, max_len=30.0, pad=0.0), 30.0) == []


def test_rules_use_the_model_and_fire_only_on_the_fight(monkeypatch):
    class Fake:                      # separates by limb speed so the test needs no trained file
        d = {}

        def predict(self, X):
            return (X[:, V.FEATURES.index("limb_max")] > 2.0).astype(float)
    monkeypatch.setattr(V, "load_model", lambda: Fake())
    fight, calm = _obs(True), _obs(False)
    assert len(V.rule_fight(fight, {}, 30)) == 1 and V.rule_fight(calm, {}, 30) == []
    c = V.rule_aggression(fight, {}, 53)
    assert len(c) == 1 and c[0].scenario_id == 53 and c[0].meta["bbox_timeline"]


def test_missing_model_is_silent(monkeypatch):
    monkeypatch.setattr(V, "load_model", lambda: None)
    assert V.rule_fight(_obs(True), {}, 30) == [] and V.rule_aggression(_obs(True), {}, 53) == []


def _vobs(touch: bool, dur=10.0, fps=6.0):
    """A parked car and a person standing next to it; `touch` puts a wrist into the car box and swings the arms."""
    obs = VideoObs(video_path="/x/v.mp4", duration=dur, fps=30.0, size=(1280, 720), sample_fps=fps)
    coco, pose, times = [], [], []
    t, i = 0.0, 0
    while t <= dur:
        coco.append(Det(t, "car", 0.9, (0.45, 0.45, 0.9, 0.85), 5))
        k = _kp(0.38, 0.25, 0.6, phase=(1.0 if i % 2 else -1.0) if touch else 0.0)
        if touch:
            k[9] = [0.5, 0.6, 0.9]                                  # wrist inside the car box
        box = (0.33, 0.25, 0.43, 0.85)
        pose.append(Det(t, "person", 0.9, box, 1, k))
        times.append(t); t += 1 / fps; i += 1
    obs.dets, obs.times, obs.motion = {"coco": coco, "pose": pose}, times, [5.0] * len(times)
    return obs


def test_vandal_rule_needs_touch_and_activity():
    hit = VD.rule_vandal(_vobs(True), {}, 54)
    assert len(hit) == 1 and hit[0].end_ts - hit[0].start_ts >= 6.0 and hit[0].meta["bbox_timeline"]
    assert VD.rule_vandal(_vobs(False), {}, 54) == []                # standing next to a parked car: no limb activity, no touch
