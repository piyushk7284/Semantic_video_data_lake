"""Synthetic tests for the multi-cue fall rule (rules_fall) and its pure fusion function. No models."""
from vitasense.scenarios import rules_fall as RF
from vitasense.scenarios.observations import Det, VideoObs


def D(t, cx, cy, w, h, tid=1, cls="person"):
    return Det(t=t, cls=cls, conf=0.9, box=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), tid=tid)


def mkobs(dets, dur=14.0, fps=6.0, motion=None):
    o = VideoObs(video_path="x.mp4", duration=dur, fps=25, size=(1280, 720), sample_fps=fps)
    o.times = [i / fps for i in range(int(dur * fps))]
    o.motion = motion if motion is not None else [2.0] * len(o.times)
    o.dets = {"coco": list(dets)}
    return o


def scene(drop_s=0.5, down=4.0, up_s=2.0, fps=6.0, furniture=False, lying_h=0.2):
    seq = [D(i / fps, 0.5, 0.55, 0.12, 0.4) for i in range(int(up_s * fps))]
    t = up_s
    n = max(1, int(drop_s * fps))
    for k in range(n):                                          # collapsing: height 0.4 -> lying_h, width grows
        f = (k + 1) / n
        seq.append(D(t + (k + 1) / fps, 0.5, 0.55 + 0.2 * f * 0.5, 0.12 + 0.28 * f, 0.4 - (0.4 - lying_h) * f))
    t0 = t + n / fps
    seq += [D(t0 + (k + 1) / fps, 0.5, 0.65, 0.4, lying_h) for k in range(int(down * fps))]
    if furniture:
        seq.append(D(t0, 0.5, 0.65, 0.7, 0.3, tid=9, cls="bed"))
        seq.append(D(t0 + 1.0, 0.5, 0.65, 0.7, 0.3, tid=9, cls="bed"))
    return seq


def test_fast_fall_is_detected_with_event_interval_not_whole_stillness():
    c = RF.rule_fall_v2(mkobs(scene()), {}, 6)
    assert len(c) == 1 and c[0].meta["drop_bh_per_s"] >= 0.25 and c[0].meta["down_s"] >= 1.5
    assert c[0].end_ts - c[0].start_ts <= 5.0            # fall event, not the 4 s of lying plus lead-in
    assert c[0].meta["bbox_timeline"] and c[0].box


def test_slow_lie_down_is_rejected():
    assert RF.rule_fall_v2(mkobs(scene(drop_s=6.0)), {}, 6) == []


def test_slow_lie_down_on_furniture_is_rejected_but_fast_fall_onto_it_scores_lower():
    assert RF.fall_score(0.6, 3.0, 0.1, True, 1.0) == 0.0
    fast_on = RF.fall_score(1.5, 3.0, 0.1, True, 0.5)
    fast_off = RF.fall_score(1.5, 3.0, 0.1, False, 0.5)
    assert 0 < fast_on < fast_off


def test_brief_lying_below_min_duration_is_not_a_fall():
    assert RF.rule_fall_v2(mkobs(scene(down=0.5), dur=12.0), {"min_lying": 1.5}, 6) == []


def test_person_who_gets_up_immediately_is_not_a_fall():
    s = scene(down=0.8, up_s=2.0)
    t_end = s[-1].t
    s += [D(t_end + (k + 1) / 6.0, 0.5, 0.55, 0.12, 0.4) for k in range(40)]
    assert RF.rule_fall_v2(mkobs(s), {}, 6) == []


def test_standing_person_and_walking_away_no_alert():
    stand = [D(i / 6.0, 0.5, 0.55, 0.12, 0.4) for i in range(80)]
    assert RF.rule_fall_v2(mkobs(stand), {}, 6) == []
    away = [D(i / 6.0, 0.5, 0.6 - 0.004 * i, 0.12, 0.45 - 0.003 * i) for i in range(80)]   # shrinking, feet receding
    assert RF.rule_fall_v2(mkobs(away), {}, 6) == []


def test_height_collapse_without_wide_box_counts_as_lying():
    """Falling towards the camera: torso stays vertical, box stays narrow, but the height collapses and the top drops."""
    ref = (0.0, 0.4, 0.75, 0.35)
    d = D(3.0, 0.5, 0.68, 0.14, 0.15)      # h ratio 0.375, top dropped by 0.3*ref_h+, bottom kept
    assert RF.person_state(d, ref) == "lying"
    assert RF.person_state(D(3.0, 0.5, 0.55, 0.12, 0.4), ref) == "upright"
    walking_away = D(3.0, 0.5, 0.5, 0.05, 0.2)  # shrunk, but top did NOT drop (feet receded)
    assert RF.person_state(walking_away, ref) != "lying"


def test_scene_cut_is_not_a_fall():
    s = scene()
    o = mkobs(s)
    o.motion = [2.0] * len(o.times)
    t_cut = 2.0
    for i, t in enumerate(o.times):
        if abs(t - t_cut) < 0.09:
            o.motion[i] = 90.0
    assert RF.rule_fall_v2(o, {}, 6) == []


def test_edge_clipped_box_not_trusted_unless_tall_and_narrow():
    wide = D(0, 0.5, 0.1, 0.5, 0.2)
    wide.box = (0.25, 0.0, 0.75, 0.2)
    assert RF.person_state(wide, None) is None
    tall = D(0, 0.5, 0.4, 0.15, 0.8)
    tall.box = (0.425, 0.0, 0.575, 0.8)
    assert RF.person_state(tall, None) == "upright"
