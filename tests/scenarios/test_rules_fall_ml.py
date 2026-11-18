"""Learned pose-sequence fall rule (scenario 6 v3): window features, tree-model JSON round trip, event decoding."""
import json

import numpy as np

from vitasense.scenarios import rules_fall_ml as FM
from vitasense.scenarios.observations import Det, VideoObs


def _kpts(cx, top, h, lying=False):
    """17x3 COCO keypoints: standing (vertical torso) or lying (horizontal torso) around (cx, top..top+h)."""
    k = [[cx, top + 0.5 * h, 0.0] for _ in range(17)]
    if not lying:
        k[0] = [cx, top + 0.08 * h, 0.9]; k[5] = [cx - 0.05, top + 0.25 * h, 0.9]; k[6] = [cx + 0.05, top + 0.25 * h, 0.9]
        k[11] = [cx - 0.03, top + 0.55 * h, 0.9]; k[12] = [cx + 0.03, top + 0.55 * h, 0.9]
    else:
        k[0] = [cx - 0.4 * h, top + 0.5 * h, 0.9]; k[5] = [cx - 0.2 * h, top + 0.45 * h, 0.9]; k[6] = [cx - 0.2 * h, top + 0.55 * h, 0.9]
        k[11] = [cx + 0.1 * h, top + 0.45 * h, 0.9]; k[12] = [cx + 0.1 * h, top + 0.55 * h, 0.9]
    return k


def _obs(fall_at=4.0, dur=9.0, fps=6.0):
    obs = VideoObs(video_path="/x/v.mp4", duration=dur, fps=30.0, size=(1280, 720), sample_fps=fps)
    dets = []
    t = 0.0
    while t <= dur:
        if t < fall_at:
            box, k = (0.4, 0.2, 0.5, 0.8), _kpts(0.45, 0.2, 0.6)
        elif t < fall_at + 0.5:
            f = (t - fall_at) / 0.5
            box, k = (0.4, 0.2 + 0.4 * f, 0.5 + 0.1 * f, 0.8), _kpts(0.45, 0.2 + 0.4 * f, 0.6 - 0.3 * f)
        else:
            box, k = (0.35, 0.65, 0.7, 0.82), _kpts(0.5, 0.65, 0.17, lying=True)
        dets.append(Det(t, "person", 0.9, box, 1, k))
        t += 1 / fps
    obs.dets = {"pose": dets, "coco": []}
    obs.times = [d.t for d in dets]
    obs.motion = [2.0] * len(dets)
    return obs


def test_feature_vector_length_and_fall_signature():
    obs = _obs()
    rows = list(FM.track_windows(obs))
    assert rows and all(len(v) == len(FM.FEATURES) for _, _, v, _ in rows)
    f = {n: i for i, n in enumerate(FM.FEATURES)}
    at_fall = min(rows, key=lambda r: abs(r[1] - 4.5))[2]
    standing = min(rows, key=lambda r: abs(r[1] - 2.0))[2]
    assert at_fall[f["d_hn"]] < -0.3 and at_fall[f["d_r"]] > 1.0           # box collapsed and became wide
    assert at_fall[f["v_top"]] > 0.5                                        # fast downward motion of the top edge
    assert abs(standing[f["d_hn"]]) < 0.15 and standing[f["lie_frac_end"]] == 0.0


def test_tree_model_round_trip_matches_sklearn():
    from sklearn.ensemble import GradientBoostingClassifier
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6)); y = (X[:, 0] + 0.5 * X[:, 3] > 0.3).astype(int)
    gb = GradientBoostingClassifier(n_estimators=15, max_depth=3, random_state=0).fit(X, y)
    m = FM.TreeModel(json.loads(json.dumps(FM.TreeModel.export(gb, [f"f{i}" for i in range(6)]))))
    assert np.allclose(m.predict(X), gb.predict_proba(X)[:, 1], atol=1e-4)


def test_decode_hysteresis_merges_and_caps():
    ts = [i * 0.5 for i in range(30)]
    p = [0.0] * 30
    for i in (6, 7, 8):
        p[i] = 0.9
    p[9] = 0.4                                         # stays open through the low threshold
    p[20] = 0.2                                        # sub-threshold blip: nothing
    ev = FM.decode_events(ts, p, {"hi": 0.5, "lo": 0.35, "smooth": 1, "pad": 0.0})
    assert len(ev) == 1 and ev[0][0] == 3.0 and ev[0][1] == 4.5 and abs(ev[0][2] - 0.9) < 1e-9
    long = FM.decode_events(ts, [0.9] * 30, {"hi": 0.5, "lo": 0.35, "smooth": 1, "max_len": 4.0})
    assert len(long) == 1 and long[0][1] - long[0][0] <= 4.0 + 1e-9


def test_no_model_or_no_tracks_gives_no_candidates(monkeypatch):
    monkeypatch.setattr(FM, "load_model", lambda: None)
    assert FM.rule_fall_ml(_obs(), {}, 6) == []


def test_shipped_model_detects_synthetic_fall_and_ignores_standing():
    m = FM.load_model()
    assert m is not None and len(m.features) == 43 and not (set(m.features) & FM.CLIP_POSITION_FEATURES)
    cs = FM.rule_fall_ml(_obs(), {}, 6)
    assert len(cs) == 1 and 2.0 <= cs[0].start_ts <= 4.5 and cs[0].end_ts >= 4.5 and cs[0].score >= m.d["threshold"]
    assert cs[0].meta["bbox_timeline"] and cs[0].box
    assert FM.rule_fall_ml(_obs(fall_at=99.0), {}, 6) == []


def test_bend_gate_zeroes_bent_over_windows_but_not_lying_ones():
    m = FM.load_model()
    assert m.d.get("gate")
    n = len(FM.FEATURES)
    X = np.zeros((3, n))
    f = {k: i for i, k in enumerate(FM.FEATURES)}
    X[:, f["hn_end"]] = [0.7, 0.4, 0.7]
    X[:, f["hip_rel_end"]] = [0.4, 0.4, FM.NAN_FILL]     # bent over (tall, hips above ankles) / on the floor / no keypoints
    gated = m._bend_gate(X)
    assert gated.tolist() == [True, False, False]
    assert m.predict(X)[0] == 0.0


def test_geometry_features_separate_lying_from_standing():
    rows = list(FM.track_windows(_obs()))
    f = {n: i for i, n in enumerate(FM.FEATURES)}
    lying = min(rows, key=lambda r: abs(r[1] - 6.5))[2]
    standing = min(rows, key=lambda r: abs(r[1] - 2.0))[2]
    assert lying[f["hip_rel_end"]] < 0.2 < standing[f["hip_rel_end"]] or standing[f["hip_rel_end"]] == FM.NAN_FILL


def _state(obs, s, e, **cfg):
    from vitasense.scenarios import candidates as C
    from vitasense.scenarios.rules_person import _fused_persons
    tr = next(iter(C.relink(_fused_persons(obs, 0.08), 0.2, 6.0).values()))
    S = FM._series(tr, FM._pix_aspect(obs), FM._ref_heights(tr))
    return FM.event_state(tr, S, s, e, cfg)


def test_state_machine_accepts_upright_drop_lying_and_rejects_floor_start():
    ok = _state(_obs(), 3.0, 6.0)
    assert ok["ok"] and ok["drop_dt"] <= 1.0 and ok["still_frac"] >= 0.9
    # the person is lying from the first frame (no observed transition): never a fall
    floor = _state(_obs(fall_at=-5.0), 2.0, 5.0)
    assert not floor["has_up"] and not floor["ok"]
    # up again after the drop (sat/knelt/bent and got back up) is not "lying still"
    assert not _state(_obs(), 3.0, 6.0, still_q=1.01)["ok"]


def test_rule_applies_state_machine_only_when_asked():
    assert len(FM.rule_fall_ml(_obs(), {"sm": True}, 6)) == 1
    assert FM.rule_fall_ml(_obs(fall_at=-5.0), {"sm": True}, 6) == []
