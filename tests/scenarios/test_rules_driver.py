"""Driver phone rule (51): pure candidate grouping + dashcam pack label allow-list."""
from vitasense.lake import labels
from vitasense.scenarios import packs
from vitasense.scenarios import rules_driver as R
from vitasense.scenarios.observations import Det, VideoObs


def _obs():
    return VideoObs(video_path="/x/v.mp4")


def _samples(n):
    return [(float(i), Det(float(i), "person", 0.9, (0.3, 0.1, 0.6, 0.9))) for i in range(n)]


def test_runs_need_duration_hits_and_merge_gaps():
    s = _samples(30)
    sc = [0.0] * 30
    for i in list(range(5, 9)) + list(range(12, 15)):      # 4 s + 3 s hits with a 3 s gap -> one merged candidate
        sc[i] = 0.6
    sc[25] = 0.9                                           # a lone sample is not a candidate
    cs = R.candidates_from_scores(_obs(), 51, s, sc, {})
    assert [(c.start_ts, c.end_ts) for c in cs] == [(5.0, 14.0)]
    assert cs[0].meta["hits"] == 7 and cs[0].box[3] < 0.9   # box is the upper body only


def test_edge_clipped_passenger_is_not_the_driver():
    assert R._is_driver(Det(0, "person", 0.9, (0.3, 0.1, 0.6, 0.9)), {})
    assert not R._is_driver(Det(0, "person", 0.9, (0.0, 0.1, 0.3, 0.9)), {})


def test_dashcam_pack_only_scenario_51_and_hides_cars_and_specialists():
    assert packs.scenarios_for_pack("dashcam") == [51]
    assert labels.label_allowed("person", "dashcam") and labels.label_allowed("cell phone", "dashcam")
    assert not labels.label_allowed("car", "dashcam")
    assert not labels.label_allowed("weapon", "dashcam") and not labels.label_allowed("fire", "dashcam")
    assert labels.label_allowed("weapon", "outdoor")          # other packs unchanged
