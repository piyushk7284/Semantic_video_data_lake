from vitasense.ui import data


def _r(vid, s, e, score, cls):
    return {"video_id": vid, "start": s, "end": e, "score": score, "class_name": cls}


def test_overlapping_classes_become_one_moment():
    res = [_r("a.mp4", 0, 15, 0, "fire"), _r("a.mp4", 0, 20, 0, "bicycle"), _r("a.mp4", 3, 11.6, 40, "dog"), _r("a.mp4", 60, 70, 20, "gloves"),
           _r("b.mp4", 0, 15, 0, "fire")]
    out = data.merge_moments(res)
    assert len(out) == 3 and [(o["video_id"], o["class_name"]) for o in out] == [("a.mp4", "dog"), ("a.mp4", "gloves"), ("b.mp4", "fire")]
    dog = out[0]
    assert dog["also"] == ["fire", "bicycle"] and (dog["start"], dog["end"]) == (0, 20)      # widened to the union, nothing lost


def test_touching_windows_stay_separate_but_partial_overlap_merges():
    out = data.merge_moments([_r("a.mp4", 0, 10, 50, "dog"), _r("a.mp4", 10, 20, 40, "dog")])
    assert len(out) == 2
    out = data.merge_moments([_r("a.mp4", 57.6, 76, 98, "dog"), _r("a.mp4", 71, 85.4, 98, "dog"), _r("a.mp4", 74.8, 94.8, 98, "dog")])
    assert len(out) == 1 and (out[0]["start"], out[0]["end"]) == (57.6, 94.8)


def test_long_chains_are_not_merged_into_one_huge_clip():
    out = data.merge_moments([_r("a.mp4", 0, 30, 90, "dog"), _r("a.mp4", 25, 60, 80, "dog")], max_span=45)
    assert len(out) == 2
