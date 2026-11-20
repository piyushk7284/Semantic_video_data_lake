"""Weapon flag tiers (temporal voting + hand-zone context) and body-height dwell rule: pure-logic tests, no models."""
import pytest

from vitasense.scenarios import enabled, flags as F
from vitasense.scenarios.observations import Det, VideoObs
from vitasense.scenarios.schema import Candidate


def W(t, conf=0.6, box=(0.48, 0.45, 0.52, 0.5)):
    return Det(t=t, cls="weapon", conf=conf, box=box)


def P(t, box=(0.4, 0.2, 0.6, 0.9), tid=1):
    return Det(t=t, cls="person", conf=0.9, box=box, tid=tid)


def test_no_hits_no_flag():
    assert F.weapon_flags([], [P(0)]) == []


def test_single_low_conf_hit_is_dropped():
    assert F.weapon_flags([W(0, 0.5)], [P(0)]) == []


def test_single_strong_hit_in_hand_zone_is_possible_only():
    fl = F.weapon_flags([W(0, 0.7)], [P(0)])
    assert [f["tier"] for f in fl] == ["possible"]


def test_floating_detection_without_person_is_dropped():
    assert F.weapon_flags([W(0, 0.9), W(0.5, 0.9), W(1.0, 0.9)], []) == []


def test_temporal_voting_gives_probable():
    ws = [W(t, 0.6) for t in (0, 0.5, 1.0, 1.5)]
    fl = F.weapon_flags(ws, [P(t) for t in (0, 0.5, 1.0, 1.5)])
    assert len(fl) == 1 and fl[0]["tier"] == "probable" and fl[0]["votes"] == 4


def test_two_boxes_one_time_is_one_vote():
    ws = [W(0, 0.6), W(0, 0.6, (0.5, 0.5, 0.53, 0.55))]
    assert F.weapon_flags(ws, [P(0)]) == []        # 1 vote, conf < single_conf


def test_huge_weapon_box_is_not_hand_held():
    big = W(0, 0.9, (0.3, 0.1, 0.7, 0.95))
    assert F.weapon_flags([big], [P(0)]) == []


def test_probable_needs_context_two_votes_with_context_is_possible():
    ws = [W(0, 0.6), W(0.5, 0.6), W(1.0, 0.6)]
    far = (0.05, 0.4, 0.1, 0.5)
    fl = F.weapon_flags([W(0, 0.6, far), W(0.5, 0.6, far), W(1.0, 0.6)], [P(0), P(0.5), P(1.0)])
    assert fl and fl[0]["tier"] == "possible"


def test_clusters_split_on_gap():
    ws = [W(0), W(0.5), W(10), W(10.5)]
    fl = F.weapon_flags(ws, [P(t) for t in (0, 0.5, 10, 10.5)])
    assert len(fl) == 2


def test_tiers_are_labelled_flags():
    assert "unverified" in F.WEAPON_FLAG_LABEL["possible"] and "not a validated alert" in F.WEAPON_FLAG_LABEL["probable"]


def test_rule_weapon_emits_flag_only_candidates():
    from vitasense.scenarios.candidates import rule_weapon
    obs = VideoObs(video_path="v.mp4", duration=5)
    obs.dets["weapon"] = [W(t, 0.6) for t in (0, 0.5, 1.0)]
    obs.dets["coco"] = [P(t) for t in (0, 0.5, 1.0)]
    cs = rule_weapon(obs, {}, 27)
    assert len(cs) == 1 and cs[0].meta["flag_only"] and cs[0].meta["tier"] == "probable"
    assert "not a validated alert" in cs[0].meta["flag_label"]


def test_weapon_is_flag_tier_not_validated():
    assert enabled.is_flag_tier(27) and not enabled.is_enabled(27) and not enabled.is_enabled(27, include_candidates=False)
    assert not enabled.is_flag_tier(6)


def test_27_is_unvalidated_alert_and_flag_tier():
    """Weapon (27) alerts only from the fine-tuned detector's probable tier and is always labelled Unvalidated; it is never a validated alert."""
    assert enabled.is_alert_unvalidated(27) and enabled.is_flag_tier(27) and not enabled.is_enabled(27)


def test_ft_weapon_flags_need_five_votes_and_confidence():
    from vitasense.scenarios import candidates as C, flags as F
    from vitasense.scenarios.observations import Det
    persons = [Det(t=t / 2, cls="person", conf=0.9, box=(0.3, 0.2, 0.6, 0.9), tid=1) for t in range(8)]
    fc = {**C.ft_flag_cfg()}
    gun = lambda t, c: Det(t=t, cls="gun", conf=c, box=(0.45, 0.4, 0.5, 0.45), tid=-1)
    assert [f["tier"] for f in F.weapon_flags([gun(t / 2, 0.8) for t in range(6)], persons, fc)] == ["probable"]
    assert F.weapon_flags([gun(t / 2, 0.8) for t in range(4)], persons, fc) == []          # 4 votes: no flag (possible tier is off)
    assert F.weapon_flags([gun(t / 2, 0.6) for t in range(6)], persons, fc) == []          # 6 votes but max conf < 0.75
    assert F.weapon_flags([gun(0.5, 0.95)], persons, fc) == []                             # a lone hit never flags


def test_verifier_flag_verdict(monkeypatch, tmp_path):
    from vitasense.scenarios import verifier as V
    import numpy as np
    c = Candidate(27, "v.mp4", 0, 1, 0.5, "r", meta=dict(flag_only=True, tier="possible", flag_label="L", hits=1))
    monkeypatch.setattr(V, "extract_evidence", lambda *a, **k: ["a.jpg"])
    monkeypatch.setattr(V, "zeroshot_scores", lambda sid, emb: (np.array([0.9]), "x"))
    class Cache:
        def get(self, p): return np.zeros((1, 4))
    v = V.verify_candidate(c, str(tmp_path), Cache())
    assert v.verdict == "flag" and v.threshold == V.load_cal()[27]["flag_threshold"]
    monkeypatch.setattr(V, "zeroshot_scores", lambda sid, emb: (np.array([0.5]), "x"))
    assert V.verify_candidate(c, str(tmp_path), Cache()).verdict == "no"      # below the dev-fit flag threshold (0.80)
    monkeypatch.setattr(V, "zeroshot_scores", lambda sid, emb: (np.array([0.9]), "x"))
    monkeypatch.setattr(V, "zeroshot_scores", lambda sid, emb: (np.array([0.05]), "x"))
    assert V.verify_candidate(c, str(tmp_path), Cache()).verdict == "no"


# ---- dwell
def _obs(tracks, luma=150.0, dur=60):
    obs = VideoObs(video_path="v.mp4", duration=dur)
    obs.times = [i * 0.5 for i in range(int(dur / 0.5))]
    obs.luma = [luma] * len(obs.times)
    for tid, f in tracks.items():
        for t in obs.times:
            x, y = f(t)
            obs.dets.setdefault("coco", []).append(Det(t=t, cls="person", conf=0.9, box=(x - 0.03, y - 0.2, x + 0.03, y), tid=tid))
    return obs


def test_dwell_flags_person_hanging_around():
    import math
    obs = _obs({1: lambda t: (0.5 + 0.1 * math.sin(t / 3), 0.8)})
    cs = F.rule_dwell(obs, {}, 28)
    assert len(cs) == 1 and cs[0].meta["extent_bh"] <= 2.5


def test_dwell_ignores_walker_and_frozen():
    walker = _obs({1: lambda t: (0.05 + t * 0.015, 0.8)})
    assert F.rule_dwell(walker, {}, 28) == []
    frozen = _obs({1: lambda t: (0.5, 0.8)})
    assert F.rule_dwell(frozen, {}, 28) == []


def test_dwell_night_shorter_requirement():
    import math
    f = lambda t: (0.5 + 0.1 * math.sin(t / 3), 0.8)
    assert F.rule_dwell(_obs({1: f}, luma=150, dur=20), {}, 28) == []
    assert len(F.rule_dwell(_obs({1: f}, luma=40, dur=20), {}, 28)) == 1


# ---- intrusion (26 / 19)
def _walk(tid, xs, y=0.8, h=0.3, conf=0.8):
    return [Det(t=i * 0.5, cls="person", conf=conf, box=(x - 0.04, y - h, x + 0.04, y), tid=tid) for i, x in enumerate(xs)]


def _o(dets, luma=150.0, dur=30):
    obs = VideoObs(video_path="v.mp4", duration=dur)
    obs.times = [i * 0.5 for i in range(int(dur / 0.5))]
    obs.luma = [luma] * len(obs.times)
    obs.dets["coco"] = dets
    return obs


ZONE = [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]]


def test_26_without_zone_returns_nothing():
    obs = _o(_walk(1, [0.1 + 0.03 * i for i in range(20)]))
    assert F.rule_intrusion(obs, {}, 26) == []


def test_26_zone_entry_and_stay():
    obs = _o(_walk(1, [0.3 + 0.03 * i for i in range(20)]))
    cs = F.rule_intrusion(obs, {"roi": ZONE}, 26)
    assert len(cs) == 1 and "entered" in cs[0].reason


def test_26_zone_brief_touch_is_ignored():
    obs = _o(_walk(1, [0.4, 0.42, 0.45, 0.48, 0.52, 0.48, 0.45]))
    assert F.rule_intrusion(obs, {"roi": ZONE}, 26) == []


def test_26_line_crossing():
    obs = _o(_walk(1, [0.3 + 0.03 * i for i in range(10)]))
    assert len(F.rule_intrusion(obs, {"line": [[0.45, 0.0], [0.45, 1.0]]}, 26)) == 1


def test_19_only_at_night_and_needs_a_real_track():
    day = _o(_walk(1, [0.3 + 0.01 * i for i in range(10)]), luma=150)
    assert F.rule_intrusion(day, {}, 19) == []
    night = _o(_walk(1, [0.3 + 0.01 * i for i in range(10)]), luma=40)
    assert len(F.rule_intrusion(night, {}, 19)) == 1
    blip = _o(_walk(1, [0.3, 0.31]), luma=40)
    assert F.rule_intrusion(blip, {}, 19) == []
    weak = _o(_walk(1, [0.3 + 0.01 * i for i in range(10)], conf=0.3), luma=40)
    assert F.rule_intrusion(weak, {}, 19) == []


# ---- abandoned object, owner leaves
def _bag(n, x=0.7, y=0.8):
    return [Det(t=i * 0.5, cls="backpack", conf=0.6, box=(x - 0.02, y - 0.05, x + 0.02, y), tid=5) for i in range(n)]


def test_abandoned_owner_leaves_flagged():
    owner = [Det(t=i * 0.5, cls="person", conf=0.9, box=(0.68, 0.5, 0.74, 0.8), tid=1) for i in range(8)]
    obs = _o(_bag(100) + owner, dur=50)
    obs.extras["camera_static"] = (True, 0.0)
    cs = F.rule_abandoned_owner(obs, {}, 29)
    assert len(cs) == 1 and cs[0].meta["owner_seen"] and cs[0].meta["unattended_sec"] >= 30


def test_abandoned_not_flagged_while_owner_stays():
    owner = [Det(t=i * 0.5, cls="person", conf=0.9, box=(0.68, 0.5, 0.74, 0.8), tid=1) for i in range(100)]
    obs = _o(_bag(100) + owner, dur=50)
    obs.extras["camera_static"] = (True, 0.0)
    assert F.rule_abandoned_owner(obs, {}, 29) == []


def test_abandoned_refused_on_moving_camera():
    obs = _o(_bag(100), dur=50)
    obs.extras["camera_static"] = (False, 0.9)
    assert F.rule_abandoned_owner(obs, {}, 29) == []


def test_abandoned_short_dwell_not_flagged():
    obs = _o(_bag(30), dur=15)
    obs.extras["camera_static"] = (True, 0.0)
    assert F.rule_abandoned_owner(obs, {}, 29) == []
