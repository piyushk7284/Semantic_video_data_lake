import json

from vitasense.lake import stitch


def _row(tid, cls, t0, t1, box, vec=(1.0, 0.0, 0.0), n=None, **kw):
    n = n or max(1, int((t1 - t0) / 0.2) + 1)
    step = (t1 - t0) / max(1, n - 1) if n > 1 else 0.0
    tl = [{"start_ts": round(t0 + i * step, 2), "end_ts": round(t0 + i * step + 0.2, 2), "bbox": box, "track_id": tid} for i in range(n)]
    r = {"track_id": tid, "class_name": cls, "start_ts": t0, "end_ts": t1, "duration_sec": t1 - t0, "video_id": "v.mp4",
         "video_path": "/x/v.mp4", "bbox": box, "bbox_timeline": json.dumps(tl), "vector": list(vec), "crop_path": "c%d" % tid,
         "thumb_path": "", "event_tag": "", "threat_tag": "", "pose_tag": "", "ppe_tag": "", "gunshot_tag": "", "gunshot_conf": 0.0,
         "intrusion_tag": "", "intrusion_score": 0.0}
    r.update(kw)
    return r


BOX = [0.4, 0.4, 0.5, 0.7]


def test_chunk_edge_same_id_merged():
    rows = [_row(7, "person", 0.0, 19.8, BOX), _row(7, "person", 20.0, 31.0, BOX)]
    out, st = stitch.stitch_rows(rows)
    assert len(out) == 1 and out[0]["start_ts"] == 0.0 and out[0]["end_ts"] == 31.0 and out[0]["duration_sec"] == 31.0
    assert st["continuation"] == 1
    again, st2 = stitch.stitch_rows(out)
    assert len(again) == 1 and not st2["continuation"] and not st2["relinked"]


def test_relink_different_id_close_and_similar():
    a = _row(10, "car", 0.0, 5.0, [0.1, 0.4, 0.2, 0.5])
    b = _row(11, "car", 6.0, 12.0, [0.12, 0.4, 0.22, 0.5])
    out, st = stitch.stitch_rows([a, b])
    assert len(out) == 1 and st["relinked"] == 1 and out[0]["track_id"] == 10


def test_no_relink_far_apart_or_other_vector_or_overlap():
    a = _row(10, "car", 0.0, 5.0, [0.1, 0.4, 0.2, 0.5])
    far = _row(11, "car", 6.0, 12.0, [0.8, 0.4, 0.9, 0.5])
    other = _row(12, "car", 6.0, 12.0, [0.12, 0.4, 0.22, 0.5], vec=(0.0, 1.0, 0.0))
    late = _row(13, "car", 9.5, 15.0, [0.12, 0.4, 0.22, 0.5])
    over = _row(14, "car", 2.0, 8.0, [0.12, 0.4, 0.22, 0.5])
    for b in (far, other, late, over):
        out, _ = stitch.stitch_rows([a, b])
        assert len(out) == 2


def test_ambiguous_candidates_not_merged():
    a = _row(10, "person", 0.0, 5.0, BOX)
    b = _row(11, "person", 6.0, 12.0, BOX)
    c = _row(12, "person", 6.0, 12.0, BOX)
    out, _ = stitch.stitch_rows([a, b, c], evidence=False)
    assert len(out) == 3


def test_min_evidence_and_exemptions():
    weak = _row(20, "person", 5.0, 5.0, BOX, n=1)
    conf = _row(21, "person", 18.0, 18.0, [0.1, 0.1, 0.2, 0.3], n=1)
    tl = json.loads(conf["bbox_timeline"]); tl[0]["max_conf"] = 0.8; conf["bbox_timeline"] = json.dumps(tl)
    spec = _row(50001, "fire", 12.0, 12.0, BOX, n=1)
    ok = _row(22, "car", 1.0, 3.0, BOX)
    out, st = stitch.stitch_rows([weak, conf, spec, ok])
    ids = {r["track_id"] for r in out}
    assert ids == {21, 50001, 22} and st["dropped_min_evidence"] == 1


def test_specialist_grouping_and_gap():
    rows = [_row(50001, "fire", 10.0, 10.0, BOX, n=1), _row(50002, "fire", 11.2, 11.2, BOX, n=1),
            _row(50003, "fire", 12.5, 13.5, BOX, n=2), _row(50004, "fire", 20.0, 20.0, BOX, n=1)]
    out, st = stitch.stitch_rows(rows)
    out.sort(key=lambda r: r["start_ts"])
    assert len(out) == 2 and (out[0]["start_ts"], out[0]["end_ts"]) == (10.0, 13.5) and st["spec_grouped"] == 2
    assert out[0]["track_id"] == 50001 and {e["track_id"] for e in stitch.timeline(out[0])} == {50001}


def test_merge_ema_vector_and_tags():
    a = _row(30, "person", 0.0, 4.0, BOX, vec=(1, 0, 0))
    b = _row(30, "person", 4.2, 8.0, BOX, vec=(0.6, 0.8, 0), pose_tag="fall_detected", gunshot_conf=0.7)
    m = stitch.merge_pair(a, b)
    assert m["pose_tag"] == "fall_detected" and m["gunshot_conf"] == 0.7
    assert abs(sum(x * x for x in m["vector"]) - 1.0) < 1e-5 and m["vector"][1] > 0


def test_hysteresis():
    assert not stitch.hysteresis_ok(0.2, 0.25, False)   # below open (0.3)
    assert stitch.hysteresis_ok(0.2, 0.25, True)        # open event is kept above 0.7*open (0.21)
    assert stitch.hysteresis_ok(0.2, 0.31, False)
    assert not stitch.hysteresis_ok(0.2, 0.19, True)
