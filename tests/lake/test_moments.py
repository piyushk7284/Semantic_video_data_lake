"""Search results are moments: no two windows of one video overlap, whatever their class."""
import itertools

from vitasense.lake.data_lake import merge_and_deduplicate_temporal_windows as merge
from vitasense.lake.service import clamp_play_windows


def row(vp, s, e, score, cls, tid=1):
    return {"video_path": vp, "start_ts": s, "end_ts": e, "duration_sec": e - s, "relevance_score": score, "class_name": cls,
            "raw_similarity": 0.3, "track_id": tid, "bbox": [0.1, 0.1, 0.5, 0.5],
            "bbox_timeline": [{"start_ts": s, "end_ts": e, "bbox": [0.1, 0.1, 0.5, 0.5], "label": cls, "track_id": tid}]}


def overlaps(out):
    sp = lambda r: (r["start_ts"], r["end_ts"])
    return [(a, b) for a, b in itertools.combinations(out, 2)
            if str(a["video_path"]) == str(b["video_path"]) and min(sp(a)[1], sp(b)[1]) > max(sp(a)[0], sp(b)[0])]


def test_other_classes_over_the_same_footage_fold_into_one_moment():
    rs = [row("/v/d.mp4", 0, 15, 40, "weapon"), row("/v/d.mp4", 0, 20, 5, "bicycle"), row("/v/d.mp4", 3, 11.6, 98, "dog"),
          row("/v/d.mp4", 60, 70, 20, "gloves")]
    out = merge(rs, 4.0)
    assert not overlaps(out)
    top = max(out, key=lambda r: r["relevance_score"])
    assert top["class_name"] == "dog" and set(top["also"]) == {"weapon", "bicycle"}


def test_weak_rows_never_bridge_strong_ones_and_leftover_footage_survives():
    rs = [row("/v/d.mp4", 9.5, 30, 98, "dog"), row("/v/d.mp4", 40, 60, 98, "dog"), row("/v/d.mp4", 0, 130, 4, "bowl", tid=9)]
    out = merge(rs, 4.0)
    assert not overlaps(out)
    spans = sorted((round(o["start_ts"]), round(o["end_ts"]), o["class_name"]) for o in out)
    assert (10, 30, "dog") in spans and (40, 60, "dog") in spans          # the two strong moments stay two
    assert any(c == "bowl" and e - s >= 1 for s, e, c in spans)          # the bowl's non-overlapping remainder is its own result


def test_comparable_neighbours_widen_one_event_and_the_invariant_holds_on_random_input():
    out = merge([row("/v/d.mp4", 57.6, 70, 98, "dog"), row("/v/d.mp4", 68, 80, 95, "dog", 2), row("/v/d.mp4", 79, 90, 90, "dog", 3)], 4.0)
    assert len(out) == 1 and out[0]["start_ts"] == 57.6 and out[0]["end_ts"] == 77.6      # one event, shown as one <= 20 s clip
    import random
    rnd = random.Random(7)
    for _ in range(200):
        rs = []
        for i in range(rnd.randint(1, 14)):
            s = rnd.uniform(0, 120)
            rs.append(row(rnd.choice(["/v/a.mp4", "/v/b.mp4"]), s, s + rnd.uniform(0.5, 40), rnd.choice([0, 3, 20, 49, 98, rnd.uniform(0, 100)]),
                          rnd.choice(["dog", "person", "fire", "bowl", "weapon"]), rnd.randint(1, 5)))
        assert not overlaps(merge(rs, 4.0)), rs


def test_played_windows_of_neighbouring_results_do_not_overlap():
    evs = [{"video_id": "v", "start": 0.0, "end": 10.0, "play_start": 0.0, "play_end": 11.25},
           {"video_id": "v", "start": 12.0, "end": 20.0, "play_start": 10.75, "play_end": 21.25}]
    a, b = clamp_play_windows(evs)
    assert a["play_end"] <= b["play_start"] and a["play_end"] >= a["end"] and b["play_start"] <= b["start"]
