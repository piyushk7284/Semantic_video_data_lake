"""Synthetic-observation tests for rules_person (fall 6, collapse 10, PPE 41, forklift 43). No models."""
from vitasense.scenarios import rules_person as RP
from vitasense.scenarios.observations import Det, VideoObs


def D(t, cls, cx, cy, w, h, tid=1, conf=0.9):
    return Det(t=t, cls=cls, conf=conf, box=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), tid=tid)


def mkobs(dur=20, **dets):
    o = VideoObs(video_path="x.mp4", duration=dur, fps=25, size=(1920, 1080), sample_fps=2.0)
    o.times = [i * 0.5 for i in range(int(dur * 2))]
    o.dets = dict(dets)
    return o


def fall(drop_s=1.0, down=6.0, recover=False):
    up = [D(i * 0.5, "person", 0.5, 0.5, 0.1, 0.4) for i in range(4)]
    mid = [D(1.5 + drop_s, "person", 0.5, 0.78, 0.35, 0.12)]
    lie = [D(1.5 + drop_s + 0.5 * (k + 1), "person", 0.5, 0.78, 0.35, 0.12) for k in range(int(down * 2))]
    rec = [D(1.5 + drop_s + down + 0.5 * (k + 1), "person", 0.5, 0.55, 0.1, 0.4) for k in range(4)] if recover else []
    return up + mid + lie + rec


def test_fast_fall_detected_with_box_timeline_and_reason():
    c = RP.rule_fall(mkobs(coco=fall()), {}, 6)
    assert len(c) == 1 and "fall" in c[0].reason and c[0].box and c[0].meta["bbox_timeline"]
    assert c[0].meta["bbox_timeline"][0]["label"] == "person"


def test_speed_gate_rejects_slow_descent():
    # real deliberate lie-downs are covered by the ADL negatives in scripts/eval_person_scenarios.py
    assert RP.rule_fall(mkobs(coco=fall()), {"min_drop": 50.0}, 6) == []


def test_standing_person_no_alert():
    o = mkobs(coco=[D(i * 0.5, "person", 0.5, 0.5, 0.1, 0.4) for i in range(30)])
    assert RP.rule_fall(o, {}, 6) == [] and RP.rule_fall(o, {}, 10) == []


def test_collapse_needs_long_stay_and_no_recovery():
    assert len(RP.rule_fall(mkobs(coco=fall(down=6)), {}, 10)) == 1
    assert RP.rule_fall(mkobs(coco=fall(down=2)), {}, 10) == []
    assert RP.rule_fall(mkobs(coco=fall(down=5, recover=True)), {}, 10) == []   # got up again: fall, not collapse


def test_frame_edge_clipped_box_is_not_lying():
    # left / right / top clipped boxes: aspect/pose are meaningless -> unreadable
    for box in [(0.0, 0.5, 0.5, 0.7), (0.5, 0.5, 1.0, 0.7), (0.25, 0.0, 0.75, 0.2)]:
        d = D(0, "person", 0.5, 0.9, 0.5, 0.2)
        d.box = box
        assert RP.posture(d) is None
    # bottom-touching (person lying/standing close to the camera): still readable
    d = D(0, "person", 0.5, 0.9, 0.5, 0.2)
    d.box = (0.25, 0.8, 0.75, 1.0)
    assert RP.posture(d) == "lying"


def ppe_scene(person_helmet):
    people = [D(i * 0.5, "person", 0.5, 0.5, 0.15, 0.5, tid=1) for i in range(12)]
    people += [D(i * 0.5, "person", 0.2, 0.5, 0.15, 0.5, tid=2) for i in range(12)]
    ppe = [D(i * 0.5, "helmet", 0.2, 0.28, 0.04, 0.05, conf=0.8) for i in range(12)]          # worn by person 2
    ppe += [D(i * 0.5, "Vest", 0.2, 0.5, 0.1, 0.2, conf=0.8) for i in range(12)]
    ppe += [D(i * 0.5, "Vest", 0.5, 0.5, 0.1, 0.2, conf=0.8) for i in range(12)]              # person 1 wears vest only
    if person_helmet:
        ppe += [D(i * 0.5, "helmet", 0.5, 0.28, 0.04, 0.05, conf=0.8) for i in range(12)]
    return mkobs(coco=people, ppe=ppe)


def test_ppe_flags_missing_helmet_only_where_context_exists():
    c = RP.rule_ppe(ppe_scene(False), {}, 41)
    assert len(c) == 1 and c[0].track_ids == [1] and c[0].meta["missing"] == ["helmet"] and "no helmet" in c[0].reason
    assert RP.rule_ppe(ppe_scene(True), {}, 41) == []
    nopeople = mkobs(coco=[D(i * 0.5, "person", 0.5, 0.5, 0.15, 0.5) for i in range(12)], ppe=[])
    assert RP.rule_ppe(nopeople, {}, 41) == []                       # no PPE context: never alert
    assert len(RP.rule_ppe(nopeople, {"ppe_required": ["helmet"]}, 41)) == 1   # configured PPE zone


def fk_scene(person_x, fk_speed=0.03):
    fk = [D(i * 0.5, "forklift", 0.3 + fk_speed * i, 0.6, 0.2, 0.25, tid=7) for i in range(12)]
    pe = [D(i * 0.5, "person", person_x, 0.6, 0.04, 0.18, tid=2) for i in range(12)]
    return mkobs(coco=pe, forklift=fk)


def test_forklift_moving_toward_nearby_person_flags_and_scales():
    c = RP.rule_forklift(fk_scene(0.62), {}, 43)
    assert len(c) == 1 and "forklift-lengths" in c[0].reason
    assert {e["label"] for e in c[0].meta["bbox_timeline"]} == {"person at risk", "forklift"}


def test_forklift_parked_or_person_far_no_alert():
    assert RP.rule_forklift(fk_scene(0.62, fk_speed=0.0), {}, 43) == []
    assert RP.rule_forklift(fk_scene(0.95), {}, 43) == []
