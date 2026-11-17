"""Pure-function tests for lake/fight.py (limb motion, contact, fusion, ingest gate) and the pose fight rule."""
import numpy as np

from vitasense.lake import fight as F
from vitasense.scenarios import rules_fight as RFt
from vitasense.scenarios.observations import Det, VideoObs


def kpts(cx=0.5, cy=0.5, h=0.4, wrist=(0.0, 0.0)):
    """17x3 person: hips at (cx, cy), shoulders above, wrists offset by `wrist` (fraction of h) from rest."""
    k = [[cx, cy - h, 0.0] for _ in range(17)]
    for i in (5, 6):
        k[i] = [cx + (0.02 if i == 6 else -0.02), cy - 0.4 * h, 0.9]
    for i in (11, 12):
        k[i] = [cx + (0.02 if i == 12 else -0.02), cy, 0.9]
    k[9] = [cx - 0.05 + wrist[0] * h, cy - 0.2 * h + wrist[1] * h, 0.9]
    k[10] = [cx + 0.05, cy - 0.2 * h, 0.9]
    return k


def test_limb_speed_ignores_whole_body_translation():
    a, b = kpts(cx=0.3), kpts(cx=0.4)                      # walking: everything shifts together
    assert F.limb_speed(a, b, 0.2, 0.4) < 1e-6
    swing = F.limb_speed(kpts(), kpts(wrist=(0.5, -0.5)), 0.2, 0.4)   # arm thrown: wrist moves 0.5 body heights in 0.2 s
    assert swing > 1.0


def test_limb_speed_missing_keypoints_is_zero():
    assert F.limb_speed(None, kpts(), 0.2, 0.4) == 0.0
    k = kpts(); k[11][2] = k[12][2] = k[5][2] = k[6][2] = 0.0
    assert F.limb_speed(k, kpts(), 0.2, 0.4) == 0.0


def test_box_gap_and_reach_contact():
    a, b = (0.2, 0.2, 0.4, 0.8), (0.45, 0.2, 0.65, 0.8)
    assert F.box_gap(a, a) == 0.0 and 0 < F.box_gap(a, b) < 0.2
    assert F.box_gap(a, (0.9, 0.2, 1.0, 0.8)) > 0.8
    k = kpts(cx=0.3); k[9] = [0.5, 0.4, 0.9]                # wrist inside b's box
    assert F.reach_contact(k, b) and not F.reach_contact(kpts(cx=0.3), b)


def test_window_score_needs_both_activity_and_contact():
    assert F.window_score(0.0, 0.5, 2.0) == 0.0
    assert F.window_score(0.8, 0.5, 2.5) > F.window_score(0.8, 0.0, 2.5) > 0
    assert F.window_score(0.8, 0.5, 2.5) > F.window_score(0.2, 0.1, 1.0)


def test_merge_windows():
    assert F.merge_windows([(0, 2, .6), (2.5, 4, .8), (9, 10, .7)]) == [(0, 4, .8), (9, 10, .7)]


def test_fight_gate_requires_sustained_motion_and_contact_time():
    g = F.FightGate(energy_thr=6.0, min_contact=1.0, window=2.0, min_hits=2)
    rng = np.random.default_rng(0)
    still = np.full((32, 32), 100, np.uint8)
    for i in range(6):
        g.update("p", i * 0.5, still)
        assert not g.ready("p", i * 0.5)                      # static pair never passes
    g2 = F.FightGate(energy_thr=6.0, min_contact=1.0, window=2.0, min_hits=2)
    res = []
    for i in range(6):
        g2.update("q", i * 0.5, rng.integers(0, 255, (32, 32)).astype(np.uint8))
        res.append(g2.ready("q", i * 0.5))
    assert not res[0] and not res[1] and res[-1]              # needs >= min_contact seconds of contact first
    g2.reset("q")
    assert not g2.ready("q", 5.0)


def _pose(t, tid, cx, kp):
    return Det(t=t, cls="person", conf=0.9, box=(cx - 0.06, 0.3, cx + 0.06, 0.7), tid=tid, kpts=kp)


def _obs(fight: bool, burst: bool = None):
    burst = fight if burst is None else burst
    o = VideoObs(video_path="x.mp4", duration=6.0, fps=25, size=(1280, 720), sample_fps=6.0)
    o.times = [i / 6.0 for i in range(36)]
    o.motion = [40.0 if (burst and 2.0 <= t < 4.5) else 3.0 for t in o.times]     # frame-difference energy: burst in the middle
    dets = []
    for i in range(36):
        t = i / 6.0
        wa = (0.6 * (-1) ** i, 0.3) if fight else (0.0, 0.0)
        ka = kpts(cx=0.45, wrist=wa)
        if fight:
            ka[9] = [0.52 + 0.01 * (-1) ** i, 0.45, 0.9]     # striking arm enters the other box
        kb = kpts(cx=0.56, wrist=((0.5 * (-1) ** (i + 1), 0.2) if fight else (0.0, 0.0)))
        dets += [_pose(t, 1, 0.45, ka), _pose(t, 2, 0.56, kb)]
    o.dets = {"pose": dets}
    return o


def test_fight_rule_fires_on_motion_burst_with_close_pair_not_on_standing_pair():
    assert RFt.rule_fight(_obs(False), {}, 30) == []
    c = RFt.rule_fight(_obs(True), {}, 30)
    assert len(c) == 1 and "fight" in c[0].reason and c[0].meta["bbox_timeline"]
    assert 1.5 <= c[0].start_ts <= 3.0 and c[0].end_ts >= 4.0
    assert c[0].meta["pose_interaction"] > 0          # pose cue boosts the score


def test_pose_activity_without_motion_burst_is_not_enough():
    assert RFt.rule_fight(_obs(True, burst=False), {}, 30) == []


def test_motion_burst_with_people_far_apart_is_not_a_fight():
    o = _obs(True)
    for d in o.dets["pose"]:
        if d.tid == 2:
            d.box = (0.8, 0.3, 0.92, 0.7)
    assert RFt.rule_fight(o, {}, 30) == []


def test_motion_burst_score_needs_absolute_and_relative_burst():
    assert F.motion_burst_score([40, 40], 3.0) > 0
    assert F.motion_burst_score([5, 5], 1.0) == 0.0          # too weak in absolute terms
    assert F.motion_burst_score([40, 40], 40.0) == 0.0       # busy scene all along: not a burst
    assert F.motion_burst_score([], 3.0) == 0.0


def test_pair_series_pose_cue_detects_strike_geometry():
    o = _obs(True)
    a = [d for d in o.dets["pose"] if d.tid == 1]
    b = [d for d in o.dets["pose"] if d.tid == 2]
    rows = RFt.pair_series(a, b, 1280 / 720, 1 / 6.0, {})
    assert sum(r[3] for r in rows) > 3 and max(r[4] for r in rows) > 1.0
