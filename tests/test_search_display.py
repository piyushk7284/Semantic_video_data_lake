"""Union-span merging, score hysteresis, display window, and min_dur for search."""
from vitasense.lake.data_lake import merge_and_deduplicate_temporal_windows as merge
from vitasense.lake.service import display_window


def _ev(s, e, score, tid, cls="person"):
    return {"video_path": "v.mp4", "start_ts": s, "end_ts": e, "duration_sec": e - s, "relevance_score": score,
            "track_id": tid, "class_name": cls, "bbox": [0.1, 0.1, 0.4, 0.4]}


def test_union_span_across_tracks():
    out = merge([_ev(10, 12, 90, 1), _ev(14, 20, 80, 2), _ev(22, 25, 85, 3)], max_gap_sec=4.0)
    assert len(out) == 1
    m = out[0]
    assert (m["start_ts"], m["end_ts"]) == (10.0, 25.0)  # not just the best track's 10-12
    assert m["relevance_score"] == 90 and m["track_id"] == 1  # best member keeps score/identity


def test_gap_beyond_limit_stays_separate():
    out = merge([_ev(0, 2, 90, 1), _ev(20, 22, 90, 2)], max_gap_sec=4.0)
    assert len(out) == 2


def test_hysteresis_low_score_does_not_extend():
    # the weak neighbour never widens the strong event; it stays a separate (low-relevance) result, not overlapping it
    out = merge([_ev(10, 14, 90, 1), _ev(15, 30, 30, 2)], max_gap_sec=4.0)
    strong = max(out, key=lambda e: e["relevance_score"])
    assert (strong["start_ts"], strong["end_ts"]) == (10.0, 14.0)
    assert len(out) == 2 and all(o["start_ts"] >= 14.0 or o["end_ts"] <= 10.0 for o in out if o is not strong)


def test_vehicle_family_merges():
    out = merge([_ev(0, 3, 90, 1, "car"), _ev(4, 8, 85, 2, "truck")], max_gap_sec=4.0)
    assert len(out) == 1 and out[0]["end_ts"] == 8.0


def test_display_window_min_length_and_padding():
    s, e = display_window(10.0, 10.0, 60.0)
    assert e - s >= 3.0 and s <= 10.0 <= e
    s, e = display_window(10.0, 20.0, 60.0)
    assert (s, e) == (8.75, 21.25)


def test_display_window_clamped():
    s, e = display_window(0.2, 0.4, 60.0)
    assert s == 0.0 and e - s >= 3.0
    s, e = display_window(59.0, 59.5, 60.0)
    assert e == 60.0 and e - s >= 3.0 and s >= 0.0
    s, e = display_window(0.0, 0.5, 2.0)  # video shorter than min length
    assert (s, e) == (0.0, 2.0)


def test_min_dur_filters_merged_but_keeps_top(monkeypatch):
    from vitasense.lake import service

    rows = [dict(_ev(1, 1.2, 95, 1), video_id="a"), dict(_ev(30, 30.3, 70, 2), video_id="a"),
            dict(_ev(60, 66, 60, 3), video_id="a")]

    class FakeLake:
        def search_lake(self, query, limit, video_id, min_relevance, min_dur, label_pack=None):
            out = merge(rows, max_gap_sec=4.0)
            if min_dur > 0:
                out = out[:1] + [m for m in out[1:] if m["duration_sec"] >= min_dur]
            return out

    monkeypatch.setattr(service, "get_lake", lambda: FakeLake())
    monkeypatch.setattr(service, "_video_dur", lambda p: 100.0)
    res = service.search("x", min_dur=1.0)
    assert [e["start"] for e in res] == [1.0, 60.0]
    assert all(e["play_end"] - e["play_start"] >= 3.0 for e in res)
    assert len(service.search("x", min_dur=0.0)) == 3


def test_night_intrusion_drops_static_ghost_and_non_person():
    from vitasense.lake import service
    box = lambda dy=0.0: [0.4, 0.4 + dy, 0.56, 0.72 + dy]
    still = {"scenario_id": 19, "class_name": "person", "start": 91.5, "end": 94.5,
             "bbox_timeline": [{"bbox": box()}, {"bbox": box(0.02)}, {"bbox": box()}]}
    walking = {"scenario_id": 19, "class_name": "person", "start": 3.4, "end": 23.0,
               "bbox_timeline": [{"bbox": [0.1 + 0.05 * i, 0.3, 0.2 + 0.05 * i, 0.7]} for i in range(12)]}
    short_walk = {**walking, "start": 3.0, "end": 6.0, "bbox_timeline": walking["bbox_timeline"][:3]}
    assert service.drop_scenario_ghost(still)
    assert not service.drop_scenario_ghost(walking)
    assert not service.drop_scenario_ghost(short_walk)
    assert service.drop_scenario_ghost({**walking, "class_name": "smoke"})
    assert not service.drop_scenario_ghost({**still, "scenario_id": 6})     # only the night-intrusion scenario is filtered
