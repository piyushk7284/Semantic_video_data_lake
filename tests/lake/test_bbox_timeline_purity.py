from vitasense.lake.data_lake import merge_and_deduplicate_temporal_windows as merge
from vitasense.lake.service import row_to_event


def _tl(box, tid, t0, t1, step=0.5, label=None):
    out, t = [], t0
    while t < t1:
        d = (t - t0) * 0.01
        out.append({"start_ts": t, "end_ts": min(t + step, t1),
                    "bbox": [box[0] + d, box[1], box[2] + d, box[3]], **({"label": label} if label else {})})
        t += step
    return out


def _row(cls, tid, score, box, t0=0.0, t1=6.0):
    return {"video_path": "/x/v.mp4", "video_id": "v.mp4", "class_name": cls, "track_id": tid,
            "start_ts": t0, "end_ts": t1, "duration_sec": t1 - t0, "relevance_score": score,
            "raw_similarity": score / 100, "bbox": box, "bbox_timeline": _tl(box, tid, t0, t1)}


PERSON = [0.1, 0.2, 0.2, 0.6]
CAR = [0.4, 0.3, 0.9, 0.8]


def _rows():
    return [_row("person", 1, 90, PERSON), _row("car", 2, 80, CAR, 1.0, 7.0), _row("person", 3, 60, [0.6, 0.1, 0.7, 0.5], 2.0, 5.0)]


def _boxes(ev):
    return {tuple(round(v, 1) for v in e["bbox"]) for e in ev["bbox_timeline"]}


def test_person_query_person_only():
    # a person-query returns person rows only; car rows must never leak into them
    merged = merge([r for r in _rows() if r["class_name"] == "person"])
    assert len(merged) == 1
    ev = merged[0]
    assert ev["class_name"] == "person"
    assert {e["track_id"] for e in ev["bbox_timeline"]} == {1}
    assert all(e["bbox"][2] < 0.4 for e in ev["bbox_timeline"])


def test_mixed_rows_become_one_moment_whose_boxes_are_the_primary_class_only():
    # person and car over the same footage are ONE moment (no overlapping results); the car is a label, never a box in the person's timeline
    merged = merge(_rows())
    assert len(merged) == 1
    ev = merged[0]
    assert ev["class_name"] == "person" and ev["also"] == ["car"]
    tl = ev["bbox_timeline"]
    assert tl and {e["track_id"] for e in tl} <= {1, 3} and all(e["bbox"][2] < 0.8 for e in tl)
    assert not any(tuple(round(v, 1) for v in e["bbox"]) == tuple(round(v, 1) for v in CAR) for e in tl)


def test_row_to_event_adds_track_label_and_placeholder():
    r = _row("car", 2, 80, CAR)
    r["bbox_timeline"][0]["bbox"] = [0.2, 0.2, 0.8, 0.8]
    ev = row_to_event(r)
    assert all(e["track_id"] == 2 and e["label"] == "car" for e in ev["bbox_timeline"])
    assert ev["bbox_timeline"][0].get("placeholder") is True
    assert not ev["bbox_timeline"][1].get("placeholder")


def test_explicit_query_classes():
    from vitasense.lake.data_lake import explicit_query_classes as q
    assert q("person") == {"person"}
    assert q("the cars") == {"car", "truck", "bus", "motorcycle"}
    assert q("dog") == {"dog"}
    assert q("fire") is None and q("person falling") is None and q("red car") is None
    assert q("person", is_scenario=True) is None


def test_implausible_specialist():
    from vitasense.lake.data_lake import is_implausible_specialist as f
    assert f({"class_name": "weapon", "bbox": [0.42, 0.67, 0.99, 0.97]})
    assert f({"class_name": "weapon", "bbox": [0.0, 0.0, 0.9, 0.9]})
    assert not f({"class_name": "weapon", "bbox": [0.5, 0.57, 0.61, 0.65]})
    assert not f({"class_name": "fire", "bbox": [0.0, 0.0, 0.9, 0.9]})
    assert not f({"class_name": "person", "bbox": [0.0, 0.0, 0.9, 0.9]})
