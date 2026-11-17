import math
from vitasense.evals import metrics as M


def test_iou():
    assert M.temporal_iou((0, 10), (5, 15)) == 5 / 15
    assert M.temporal_iou((0, 1), (2, 3)) == 0.0


def test_matching_greedy_and_prf():
    m = M.match_events([(0, 10), (20, 30), (50, 51)], [(1, 9), (21, 40)])
    assert len(m["pairs"]) == 2 and m["fp"] == [2] and m["fn"] == []
    r = M.event_prf([([(0, 10)], [(0, 10)]), ([(5, 6)], [])])
    assert r["tp"] == 1 and r["fp"] == 1 and r["fn"] == 0 and r["precision"] == 0.5 and r["recall"] == 1.0


def test_fa_per_hour():
    assert M.false_alarms_per_hour(3, 1800) == 6.0


def test_fragmentation():
    f = M.fragmentation([(0, 1), (2, 3), (4, 5), (100, 101)], [(0, 6), (50, 60)])
    assert f["per_event"] == [3, 0] and f["mean"] == 3 and f["missed"] == 1


def test_duration_stats():
    s = M.duration_stats([0, 0, 1, 3, 5])
    assert s["p50"] == 1 and s["share_lt_short"] == 0.6 and s["share_zero"] == 0.4
    assert M.duration_stats([])["n"] == 0


def test_precision_recall_k():
    gts = [(10, 20)]
    ranked = [(11, 15), (50, 55), (16, 19)]
    assert M.precision_at_k(ranked, gts, 1) == 1.0
    assert abs(M.precision_at_k(ranked, gts, 3) - 2 / 3) < 1e-9
    assert M.event_recall(ranked, gts) == 1.0
    assert math.isnan(M.event_recall(ranked, []))


def test_wrong_label_rate():
    r = M.wrong_label_rate([{"pred": "car", "truth": "car"}, {"pred": "car", "truth": "truck"}, {"pred": "dog", "truth": None}])
    assert r["n"] == 2 and r["rate"] == 0.5 and r["per_class"]["car"]["wrong"] == 1


def test_percentile():
    assert M.percentile([1, 2, 3, 4], 50) == 2.5
