"""Pure-logic tests for the small-object weapon pipeline (scenarios/weapon_hr.py): pillarbox crop, person crop geometry,
IoU tracks, static-object suppression, per-track temporal voting and the rule_weapon integration. No models are loaded."""
import numpy as np

from vitasense.scenarios import weapon_hr as W
from vitasense.scenarios.observations import VideoObs
from vitasense.scenarios.specs import SPECS


# ---- pillar/letter-box crop ------------------------------------------------------------------------------------------
def _frame_stats(w, h, left=0, right=0, top=0, bottom=0, content_max=200, dark_content_max=None):
    col = np.full(w, content_max, np.float32)
    row = np.full(h, content_max, np.float32)
    col[:left] = 2
    if right:
        col[w - right:] = 2
    row[:top] = 2
    if bottom:
        row[h - bottom:] = 2
    return col, row


def test_content_rect_pillarbox():
    col, row = _frame_stats(1280, 720, left=147, right=159)
    assert W.content_rect(col, row) == (147, 0, 1121, 720)


def test_content_rect_letterbox():
    col, row = _frame_stats(1920, 1080, top=140, bottom=140)
    assert W.content_rect(col, row) == (0, 140, 1920, 940)


def test_content_rect_no_bars_and_thin_edges_kept():
    col, row = _frame_stats(1280, 720)
    assert W.content_rect(col, row) == (0, 0, 1280, 720)
    col, row = _frame_stats(1280, 720, left=4, right=3)          # < 2 % of the width: codec edge, not a bar
    assert W.content_rect(col, row) == (0, 0, 1280, 720)


def test_content_rect_dark_scene_never_collapses():
    # a (nearly) black frame must not be cropped to nothing: at least half of each axis is kept
    col, row = np.full(1280, 5, np.float32), np.full(720, 5, np.float32)
    assert W.content_rect(col, row) == (0, 0, 1280, 720)
    # bright content in the middle only: bars would eat > 50 % -> keep the full frame
    col = np.full(1280, 3, np.float32)
    col[600:700] = 120
    assert W.content_rect(col, np.full(720, 200, np.float32))[::2] == (0, 1280)


# ---- person crop geometry --------------------------------------------------------------------------------------------
def test_person_crop_stays_inside_rect_and_expands():
    rect = (147, 0, 1121, 720)
    x1, y1, x2, y2 = W.person_crop((620, 90, 690, 230), rect, 1.8)
    assert x1 >= 147 and y1 >= 0 and x2 <= 1121 and y2 <= 720
    assert x2 - x1 == y2 - y1 >= 1.8 * 140 - 2                       # square, scaled from the larger side
    assert x1 < 620 and x2 > 690 and y1 <= 90 and y2 >= 230          # whole person + arm reach inside


def test_person_crop_clamps_at_the_edge_and_never_exceeds_the_rect():
    rect = (0, 0, 640, 360)
    x1, y1, x2, y2 = W.person_crop((0, 0, 60, 120), rect, 1.8)
    assert (x1, y1) == (0, 0) and x2 - x1 == y2 - y1
    x1, y1, x2, y2 = W.person_crop((10, 10, 630, 350), rect, 1.8)    # a huge person: crop = whole short side
    assert x2 - x1 <= 640 and y2 - y1 <= 360


def test_arm_zone():
    p = (0.49, 0.12, 0.55, 0.32)                                      # person box
    assert W.in_arm_zone((0.54, 0.06, 0.56, 0.10), p)                 # gun above the raised hand: inside the padded zone
    assert not W.in_arm_zone((0.60, 0.30, 0.62, 0.37), p)             # far to the right (a car wheel)
    assert not W.in_arm_zone((0.40, 0.10, 0.70, 0.40), p)             # as big as the person: not a hand-held object


# ---- tracking --------------------------------------------------------------------------------------------------------
def test_iou_tracker_keeps_ids_and_expires():
    tr = W.IoUTracker(iou_thr=0.25, max_age=1.0)
    a = tr.update(0.0, [(0.1, 0.1, 0.2, 0.4), (0.6, 0.1, 0.7, 0.4)])
    b = tr.update(0.25, [(0.61, 0.1, 0.71, 0.4), (0.11, 0.1, 0.21, 0.4)])
    assert b == [a[1], a[0]]
    c = tr.update(5.0, [(0.1, 0.1, 0.2, 0.4)])                      # old tracks expired -> new id
    assert c[0] not in a


# ---- static suppression ----------------------------------------------------------------------------------------------
def H(t, box, conf=0.4, tid=1, mot=10.0):
    return [t, tid, conf, *box, mot]


def test_static_hits_are_rejected_moving_ones_kept():
    lamp = (0.60, 0.20, 0.63, 0.25)
    hits = [H(t, lamp, 0.5) for t in (1.0, 1.25, 1.5, 2.0, 2.75)]                       # same place for 1.75 s
    moving = [H(1.0 + 0.25 * i, (0.50 + 0.01 * i, 0.10, 0.52 + 0.01 * i, 0.14)) for i in range(5)]   # drifts a box width per step
    st = W.static_hit_flags(hits + moving, iou_thr=0.5, span=1.5)
    assert all(st[:5]) and not any(st[5:])


def test_static_needs_the_span_and_does_not_chain():
    box = (0.60, 0.20, 0.63, 0.25)
    assert not any(W.static_hit_flags([H(1.0, box), H(1.5, box), H(2.0, box)], span=1.5))          # 1.0 s < 1.5 s
    assert all(W.static_hit_flags([H(1.0, box), H(2.6, box)], span=1.5))
    # a slow drift (each step overlaps the next, ends are far apart) is a moving object, not a fixture
    chain = [H(0.25 * i, (0.30 + 0.02 * i, 0.2, 0.33 + 0.02 * i, 0.25)) for i in range(12)]
    assert not any(W.static_hit_flags(chain, iou_thr=0.5, span=1.5))


# ---- temporal voting -------------------------------------------------------------------------------------------------
PBOX = (0.49, 0.12, 0.55, 0.32)


def P(t, tid=1, box=PBOX):
    return [t, tid, 0.6, *box]


def _moving_gun(ts, conf=0.3, tid=1):
    return [H(t, (0.53 + 0.008 * i, 0.06 + 0.003 * i, 0.555 + 0.008 * i, 0.10 + 0.003 * i), conf, tid) for i, t in enumerate(ts)]


CFG = dict(hr_vote_conf=0.1, hr_window=2.5, hr_min_possible_votes=3, hr_min_probable_votes=5, hr_possible_conf=0.2, hr_probable_conf=0.35)


def test_voting_possible_then_probable():
    ts = [1.0, 1.25, 1.5]
    fl = W.hr_flags(_moving_gun(ts), [P(t) for t in ts], CFG)
    assert [f["tier"] for f in fl] == ["possible"] and fl[0]["votes"] == 3
    ts = [1.0 + 0.25 * i for i in range(6)]
    fl = W.hr_flags(_moving_gun(ts, 0.5), [P(t) for t in ts], CFG)
    assert [f["tier"] for f in fl] == ["probable"] and fl[0]["tid"] == 1 and fl[0]["start"] == 1.0


def test_voting_one_vote_per_sample_time_and_min_votes():
    ts = [1.0, 1.25]
    assert W.hr_flags(_moving_gun(ts), [P(t) for t in ts], CFG) == []                     # 2 votes < 3
    doubled = _moving_gun([1.0, 1.0, 1.0, 1.25])                                            # 3 boxes at one time = 1 vote
    assert W.hr_flags(doubled, [P(1.0), P(1.25)], CFG) == []


def test_voting_needs_confidence_and_arm_zone_and_a_person_track():
    ts = [1.0, 1.25, 1.5, 1.75]
    assert W.hr_flags(_moving_gun(ts, 0.15), [P(t) for t in ts], CFG) == []               # best conf < hr_possible_conf
    far = [H(t, (0.80 + 0.01 * i, 0.30, 0.82 + 0.01 * i, 0.34), 0.5) for i, t in enumerate(ts)]
    assert W.hr_flags(far, [P(t) for t in ts], CFG) == []                                  # not in the person's arm zone
    assert W.hr_flags(_moving_gun(ts, 0.5), [], CFG) == []                                 # no person -> no flag
    assert W.hr_flags(_moving_gun(ts, 0.5, tid=7), [P(t, tid=1) for t in ts], CFG) == []   # votes must come from ONE person track


def test_voting_only_anchors_small_people():
    ts = [1.0, 1.25, 1.5, 1.75]
    big = (0.30, 0.02, 0.60, 0.98)                                   # a person filling the frame: the legacy 640-px path covers it
    gun = [H(t, (0.55 + 0.008 * i, 0.30 + 0.003 * i, 0.575 + 0.008 * i, 0.34 + 0.003 * i), 0.5) for i, t in enumerate(ts)]
    assert W.hr_flags(gun, [P(t, box=big) for t in ts], CFG) == []
    assert len(W.hr_flags(gun, [P(t, box=big) for t in ts], {**CFG, "hr_max_person_h": 1.0})) == 1


def test_voting_drops_static_fixture_even_inside_the_arm_zone():
    ts = [1.0 + 0.25 * i for i in range(8)]                                                 # 1.75 s at the same spot
    fixed = [H(t, (0.53, 0.20, 0.555, 0.24), 0.6) for t in ts]
    assert W.hr_flags(fixed, [P(t) for t in ts], CFG) == []
    # the fixture's low-confidence repeats prove it is static even when each strong hit is isolated
    iso = [H(1.0, (0.53, 0.20, 0.555, 0.24), 0.6), H(1.25, (0.53, 0.20, 0.555, 0.24), 0.6), H(1.5, (0.53, 0.20, 0.555, 0.24), 0.6),
           H(0.0, (0.53, 0.20, 0.555, 0.24), 0.09), H(3.0, (0.53, 0.20, 0.555, 0.24), 0.09)]
    assert W.hr_flags(iso, [P(t) for t in (1.0, 1.25, 1.5)], CFG) == []


def test_voting_motion_floor_and_clusters():
    ts = [1.0, 1.25, 1.5]
    still = [h[:7] + [0.5] for h in _moving_gun(ts, 0.5)]
    assert len(W.hr_flags(still, [P(t) for t in ts], CFG)) == 1                             # floor off by default
    assert W.hr_flags(still, [P(t) for t in ts], {**CFG, "hr_min_motion": 3.0}) == []
    ts2 = [1.0, 1.25, 1.5, 8.0, 8.25, 8.5]                                                  # two separate events
    second = [[h[0], h[1], h[2], h[3] - 0.02, h[4] + 0.05, h[5] - 0.02, h[6] + 0.05, h[7]] for h in _moving_gun(ts2[3:])]   # elsewhere on the person
    fl = W.hr_flags(_moving_gun(ts2[:3]) + second, [P(t) for t in ts2], CFG)
    assert [round(f["start"]) for f in fl] == [1, 8]
    assert W.hr_flags(_moving_gun(ts2[:3]) + _moving_gun(ts2[3:]), [P(t) for t in ts2], CFG) == []      # same spot 7 s apart = fixture


# ---- rule_weapon integration (no models: observations injected) ---------------------------------------------------------
def _obs(hr, done=True):
    o = VideoObs(video_path="/nonexistent/x.mp4", duration=10, fps=25, size=(1280, 720), sample_fps=2.0)
    o.times = [i * 0.5 for i in range(20)]
    o.luma = [100.0] * 20
    o.motion = [1.0] * 20
    o.done |= {"basic", "coco", "weapon"}
    if done:
        o.done.add("weapon_hr")
        o.extras["weapon_hr"] = hr
    return o


def _hr_payload():
    ts = [1.0 + 0.25 * i for i in range(6)]
    return dict(rect=[0, 0, 1280, 720], persons=[P(t) for t in ts], hits=_moving_gun(ts, 0.5), objs=[], stats={})


def test_rule_weapon_uses_hr_observations_and_boxes_cover_person_and_gun():
    c = SPECS[27].rule(_obs(_hr_payload()), {"hr_min_possible_votes": 3, "hr_possible_conf": 0.2}, 27)
    assert len(c) == 1 and c[0].meta["flag_only"] and c[0].meta["detector"] == "weapon_hr" and c[0].meta["tier"] in ("possible", "probable")
    x1, y1, x2, y2 = c[0].box
    assert x1 <= PBOX[0] and y1 <= 0.06 and x2 >= PBOX[2] and y2 >= PBOX[3]                    # evidence crop shows the person AND the gun


def test_rule_weapon_hr_switch_off_and_missing_pass_fall_back_to_legacy():
    assert SPECS[27].rule(_obs(_hr_payload()), {"weapon_hr": False}, 27) == []
    assert SPECS[27].rule(_obs(_hr_payload()), {"weapon_hr_mode": "off"}, 27) == []
    assert SPECS[27].rule(_obs(None, done=False), {}, 27) == []                                 # no pass, no video: legacy path, no dets
