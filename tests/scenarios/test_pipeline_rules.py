"""Rule + verifier tests on synthetic observations (CLIP stubbed: no models, no GPU)."""
import cv2
import numpy as np
import pytest

from vitasense.scenarios import (SCENARIOS, Candidate, detect, list_scenarios, verify)
from vitasense.scenarios import verifier as VF
from vitasense.scenarios.observations import Det, VideoObs
from vitasense.scenarios.specs import SPECS


def D(t, cls, cx, cy, w=0.1, h=0.3, tid=1, conf=0.9):
    return Det(t=t, cls=cls, conf=conf, box=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), tid=tid)


def mkobs(dets, model="coco", dur=60, luma=120.0, video="x.mp4"):
    o = VideoObs(video_path=video, duration=dur, fps=25, size=(1920, 1080), sample_fps=2.0)
    o.times = [i * 0.5 for i in range(int(dur * 2))]
    o.luma = [luma] * len(o.times)
    o.motion = [1.0] * len(o.times)
    o.dets[model] = dets
    o.done |= {"basic", model}
    return o


def run(sid, obs, cfg=None):
    return SPECS[sid].rule(obs, cfg or {}, sid)


def test_registry_entries_have_status_and_needs():
    assert len(list_scenarios()) == 54
    for s in list_scenarios():
        assert s["status"] in ("implemented", "proxy", "unsupported", "disabled") and s["note"]
        assert set(s["needs"]) <= {"tracks", "audio", "ocr", "pose", "no_detector", "roi_config", "gallery"}
    assert SCENARIOS[6]["status"] == "implemented"          # additive registry fields
    assert SCENARIOS[12]["status"] == "proxy"


def fall_track(abrupt=True, recover=False):
    dets = [D(i * 0.5, "person", 0.5, 0.5, 0.1, 0.35) for i in range(6)]            # upright 0-2.5s
    lie_start = 3.0
    dets += [D(lie_start + i * 0.5, "person", 0.5, 0.7, 0.35, 0.1) for i in range(12)]  # lying 6s
    if recover:
        dets += [D(9.5 + i * 0.5, "person", 0.5, 0.5, 0.1, 0.35) for i in range(4)]
    return dets


def test_fall_and_collapse_detected_and_standing_person_not(monkeypatch):
    # these synthetic 2 fps box-only tracks exercise the hand-set v2 rule; scenario 6's default is the learned 6 fps model (test_rules_fall_ml.py)
    from vitasense.scenarios.rules_fall import rule_fall_v2
    monkeypatch.setattr(SPECS[6], "rule", rule_fall_v2)
    o = mkobs(fall_track())
    assert len(run(6, o)) == 1 and len(run(10, o)) == 1
    standing = mkobs([D(i * 0.5, "person", 0.5, 0.5, 0.1, 0.35) for i in range(30)])
    assert run(6, standing) == [] and run(10, standing) == []


def test_fall_requires_staying_down():
    brief = [D(i * 0.5, "person", 0.5, 0.5, 0.1, 0.35) for i in range(6)] + [D(3.0, "person", 0.5, 0.7, 0.35, 0.1)] + \
            [D(3.5 + i * 0.5, "person", 0.5, 0.5, 0.1, 0.35) for i in range(8)]
    assert run(6, mkobs(brief)) == []


def test_sleep_needs_long_still_lying():
    lying = [D(i * 0.5, "person", 0.5, 0.7, 0.35, 0.1) for i in range(80)]  # 40s
    assert len(run(8, mkobs(lying, dur=60))) == 1
    assert run(8, mkobs(lying[:10])) == []


def test_loitering_vs_passerby():
    stay = [D(i * 0.5, "person", 0.5 + 0.001 * i, 0.5) for i in range(80)]   # 40s
    assert len(run(28, mkobs(stay))) == 1
    walk = [D(i * 0.5, "person", 0.1 + 0.02 * i, 0.5) for i in range(40)]
    assert run(28, mkobs(walk)) == []


def test_abandoned_object_needs_no_owner_nearby():
    bag = [D(i * 0.5, "backpack", 0.7, 0.8, 0.04, 0.05, tid=5) for i in range(60)]
    owner = [D(i * 0.5, "person", 0.72, 0.7, tid=1) for i in range(60)]
    assert run(29, mkobs(bag + owner)) == []
    left = [D(i * 0.5, "person", 0.72, 0.7, tid=1) for i in range(6)]
    assert len(run(29, mkobs(bag + left))) == 1


def test_wrong_way_inferred_and_configured():
    right = [D(i * 0.5, "car", 0.1 + 0.05 * i, 0.5, 0.1, 0.1, tid=k) for k in range(5) for i in range(10)]
    wrong = [D(i * 0.5, "car", 0.9 - 0.05 * i, 0.6, 0.1, 0.1, tid=50) for i in range(10)]
    o = mkobs(right + wrong)
    assert run(33, o) == []        # no lane config: UNAVAILABLE (flow inference removed, false alarms on two-way roads)
    c2 = run(33, o, {"lane_direction": [-1, 0]})
    assert len(c2) == 5


def test_speeding_calibrated_threshold():
    fast = [D(i * 0.5, "car", 0.05 + 0.1 * i, 0.5, 0.1, 0.1, tid=1) for i in range(9)]   # 0.2 w/s
    o = mkobs(fast)
    assert not run(32, o, {"px_per_meter": 40, "speed_limit_kmh": 50})    # 0.2*1920/40*3.6 = 34.6 km/h
    assert run(32, o, {"px_per_meter": 40, "speed_limit_kmh": 20})


def test_crowd_density_and_occupancy():
    people = []
    for i in range(10):
        people += [D(i * 0.5, "person", 0.04 + 0.08 * k, 0.5, tid=k) for k in range(12)]
    o = mkobs(people)
    c = run(39, o)
    assert c and c[0].meta["peak"] == 12
    assert run(39, mkobs(people[:24])) == []        # 2 frames only


def test_perimeter_roi_entry():
    roi = [[0.4, 0], [1, 0], [1, 1], [0.4, 1]]
    tr = [D(i * 0.5, "person", 0.1 + 0.07 * i, 0.5) for i in range(12)]
    c = run(26, mkobs(tr), {"roi": roi})
    assert len(c) == 1 and not c[0].meta["default_roi"]
    assert run(26, mkobs([D(i * 0.5, "person", 0.1, 0.5) for i in range(12)]), {"roi": roi}) == []


def test_night_intrusion_requires_dark():
    tr = [D(i * 0.5, "person", 0.3, 0.5) for i in range(10)]
    assert run(19, mkobs(tr, luma=140)) == []
    assert run(19, mkobs(tr, luma=30))


def test_fire_rule_and_ppe_context_gate():
    f = [D(i * 0.5, "Fire", 0.5, 0.5, 0.2, 0.2, conf=0.8) for i in range(6)]
    assert len(run(11, mkobs(f, "fire"))) == 1
    assert run(11, mkobs(f[:1], "fire")) == []
    persons = [D(i * 0.5, "person", 0.5, 0.5, 0.1, 0.4) for i in range(8)]
    o = mkobs(persons)
    o.dets["ppe"] = []
    assert run(41, o) == []                       # no PPE context -> never flag generic scenes
    o.dets["ppe"] = [D(0, "Vest", 0.9, 0.9, 0.05, 0.05)]   # PPE exists elsewhere in the scene
    assert run(41, o) == []                       # one stray vest is not a PPE context (needs >=3 samples)
    o.dets["ppe"] = [D(i * 0.5, "Vest", 0.9, 0.9, 0.05, 0.05) for i in range(8)]
    assert run(41, o)[0].meta["missing"] == ["vest"]   # vests are evidently mandatory; nobody wears one


def test_proximity_forklift_proxy():
    p = [D(i * 0.5, "person", 0.7, 0.5, 0.05, 0.2, tid=1) for i in range(8)]
    v = [D(i * 0.5, "truck", 0.4 + 0.03 * i, 0.5, 0.2, 0.2, tid=2) for i in range(8)]   # COCO truck proxy, moving towards person
    assert run(43, mkobs(p + v))


def test_no_detector_scenarios_never_produce_candidates():
    o2 = mkobs([D(1, "person", .5, .5), D(5, "person", .5, .5), D(9, "person", .5, .5)])
    for sid in (12, 24, 46, 47, 49, 50):
        assert run(sid, o2) == []


def test_weapon_rule_persistence_and_flag_any_mode():
    w = lambda t, c=0.6: Det(t=t, cls="weapon", conf=c, box=(.4, .4, .5, .5), tid=-1)
    o = mkobs([w(1.0), w(1.5), w(2.0)], "weapon")
    S = {"weapon_mode": "strict"}              # legacy rules; the default is now the tiered flag (tests/scenarios/test_flags.py)
    c = run(27, o, S)
    assert len(c) == 1 and c[0].meta["hits"] == 3 and c[0].meta["span"] >= 1.0
    assert run(27, mkobs([w(1.0), w(1.5)], "weapon"), S) == []                      # < 3 hits
    assert run(27, mkobs([w(1.0), w(1.2), w(1.4)], "weapon"), S) == []              # < 1 s
    assert run(27, mkobs([w(1.0, 0.45)] * 1, "weapon"), S) == []                    # conf < 0.5
    assert len(run(27, mkobs([w(1.0)], "weapon"), {"weapon_mode": "flag_any"})) == 1


# ───────── lightweight verifier (CLIP stubbed) ─────────

@pytest.fixture
def clip(tmp_path):
    p = str(tmp_path / "c.mp4")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(60):
        w.write(np.full((240, 320, 3), i * 4 % 255, np.uint8))
    w.release()
    return p


@pytest.fixture
def fake_clip(monkeypatch):
    """Stub the CLIP calls: texts are one-hot on their index, every image embeds onto `target` ('pos' or 'neg' prompts)."""
    state = {"target": "pos"}

    def texts(ts):
        return np.eye(len(ts), 16, dtype=np.float32)

    def images(paths):
        pr = VF.PROMPTS[state["sid"]]
        v = np.zeros(16, np.float32)
        v[0 if state["target"] == "pos" else len(pr["pos"])] = 1.0
        return np.tile(v, (len(paths), 1))

    monkeypatch.setattr(VF, "embed_texts", texts)
    monkeypatch.setattr(VF, "_embed_images", images)
    monkeypatch.setattr(VF, "load_cal", lambda reload=False: {})
    return state


def test_verifier_evidence_and_zero_shot_margin(clip, tmp_path, fake_clip):
    fake_clip["sid"] = 6
    c = Candidate(6, clip, 1.0, 4.0, evidence_ts=[1.0, 2.5, 4.0], box=[0.2, 0.2, 0.6, 0.8], reason="test")
    v = verify(c, str(tmp_path / "ev"))
    assert v.verdict == "yes" and v.method == "zeroshot" and v.confidence > 0.99 and len(v.evidence_paths) == 3
    assert all(cv2.imread(p) is not None for p in v.evidence_paths) and "margin" in v.reason
    fake_clip["target"] = "neg"
    v2 = verify(c, str(tmp_path / "ev2"))
    assert v2.verdict == "no" and v2.confidence < 0.01 and "<" in v2.reason


def test_verifier_persistence_and_specialist_gates(clip, tmp_path, fake_clip, monkeypatch):
    fake_clip["sid"] = 27
    monkeypatch.setattr(VF, "load_cal", lambda reload=False: {27: dict(threshold=0.5, min_hits=3, min_duration=1.0, specialist_min=0.5)})
    mk = lambda **m: Candidate(27, clip, 1.0, 3.0, evidence_ts=[1.0, 2.0], box=[.2, .2, .6, .8], score=m.pop("score", 0.8), meta=m)
    assert verify(mk(hits=2), str(tmp_path)).method == "persistence"
    assert verify(mk(hits=3, score=0.4), str(tmp_path)).method == "specialist"
    assert verify(mk(hits=3), str(tmp_path)).verdict == "yes"


def test_verifier_failure_is_never_an_alert(tmp_path, fake_clip):
    fake_clip["sid"] = 11
    c = Candidate(11, "/nonexistent.mp4", 1.0, 2.0, evidence_ts=[1.0])
    v = verify(c, str(tmp_path))
    assert v.verdict == "uncertain" and v.method == "no_evidence"


def test_verifier_no_prompts_means_no_alert(tmp_path, fake_clip):
    v = verify(Candidate(20, "x.mp4", 1.0, 2.0), str(tmp_path))
    assert v.verdict == "no" and v.method == "no_verifier"


def test_verifier_probe_overrides_zero_shot(clip, tmp_path, fake_clip, monkeypatch):
    fake_clip["sid"] = 6
    monkeypatch.setattr(VF, "load_cal", lambda reload=False: {6: dict(threshold=0.5, mode="probe")})
    monkeypatch.setattr(VF, "probe_score", lambda sid, e: 0.2)
    c = Candidate(6, clip, 1.0, 4.0, evidence_ts=[1.0, 2.0], box=[.2, .2, .6, .8])
    v = verify(c, str(tmp_path))
    assert v.method == "probe" and v.verdict == "no" and abs(v.confidence - 0.2) < 1e-3


def test_model_name_env(monkeypatch):
    monkeypatch.delenv("VITASENSE_CLIP_MODEL", raising=False)
    monkeypatch.delenv("VERIFIER_MODEL", raising=False)
    assert VF.model_name()[0] == "ViT-B-32"
    monkeypatch.setenv("VERIFIER_MODEL", "ViT-B-16")
    assert VF.model_name()[0] == "ViT-B-16"
    monkeypatch.setenv("VITASENSE_CLIP_MODEL", "x")
    assert VF.model_name()[0] == "x"


def test_prompts_have_hard_negatives_and_cal_file_is_valid():
    for sid, pr in VF.PROMPTS.items():
        assert pr["pos"] and len(pr["neg"]) >= 2, sid
    for sid, e in VF.load_cal(True).items():
        assert 0.0 < e["threshold"] <= 1.0, sid


def test_detect_public_api_with_injected_obs(monkeypatch):
    from vitasense.scenarios.rules_fall import rule_fall_v2
    monkeypatch.setattr(SPECS[6], "rule", rule_fall_v2)
    o = mkobs(fall_track(), "pose")
    o.dets["coco"] = []; o.done.add("coco")      # fall rule fuses pose + coco persons
    c = detect(6, "x.mp4", [], {"obs": o}, include_candidates=True)
    assert len(c) == 1 and c[0].scenario_id == 6 and c[0].meta["status"] == "implemented"


# ───────── scenario 17 (pet distress) ─────────
NOFB = {"motion_fallback": False}


def test_pet_interaction_detected_regardless_of_camera_distance():
    for scale in (1.0, 0.3):      # same behaviour, animals 3x smaller (far camera)
        w = 0.12 * scale
        a = [D(i * 0.5, "dog", 0.5 + 0.01 * i * scale, 0.5, w, w, tid=1) for i in range(8)]
        b = [D(i * 0.5, "cat", 0.5 + 0.6 * w + 0.012 * i * scale, 0.5, w * .6, w * .6, tid=2) for i in range(8)]
        c = run(17, mkobs(a + b), NOFB)
        assert len(c) == 1 and "interaction" in c[0].meta["kinds"] and c[0].meta["frames_plus_crop"], scale
        assert c[0].meta["boxes_t"]


def test_pet_far_apart_animals_no_candidate():
    a = [D(i * 0.5, "dog", 0.1, 0.5, 0.1, 0.1, tid=1) for i in range(10)]
    b = [D(i * 0.5, "dog", 0.8, 0.5, 0.1, 0.1, tid=2) for i in range(10)]
    assert run(17, mkobs(a + b), NOFB) == []


def test_pet_sudden_burst_in_body_lengths():
    x, dets = 0.2, []
    for i in range(12):
        x += 0.12 if i in (8, 9, 10) else 0.002   # idle then short sprint
        dets.append(D(i * 0.5, "dog", x, 0.5, 0.08, 0.08, tid=1))
    c = run(17, mkobs(dets), NOFB)
    assert c and "burst" in c[0].meta["kinds"]


def test_pet_prolonged_stillness_needs_flat_posture():
    flat = [D(i * 0.5, "cat", 0.5, 0.5, 0.12, 0.06, tid=1) for i in range(60)]
    assert "stillness" in run(17, mkobs(flat), NOFB)[0].meta["kinds"]
    upright = [D(i * 0.5, "cat", 0.5, 0.5, 0.06, 0.12, tid=1) for i in range(60)]
    assert run(17, mkobs(upright), NOFB) == []


def test_pet_normal_walk_not_flagged():
    walk = [D(i * 0.5, "dog", 0.1 + 0.01 * i, 0.5, 0.1, 0.1, tid=1) for i in range(30)]
    assert run(17, mkobs(walk), NOFB) == []
