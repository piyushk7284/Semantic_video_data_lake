import json

from vitasense.alerts import load_alerts, merge_alerts, summarize


import pytest


@pytest.fixture(autouse=True)
def _six_enabled(enable_6_19):
    pass


def A(sid, s, e, c=0.9, vid="v.mp4"):
    return dict(alert_id=f"{sid}-{s}", scenario_id=sid, scenario_name=f"n{sid}", category="c", status="implemented",
                video_id=vid, start=s, end=e, confidence=c, vlm_reason="r", bbox=None,
                evidence_paths=[f"{s}.jpg"], sheet_path=f"{s}s.jpg")


def test_load_and_summarize(tmp_path, monkeypatch):
    (tmp_path / "alerts.json").write_text(json.dumps([A(19, 0, 2), A(19, 10, 12), A(6, 1, 2)]))
    monkeypatch.setenv("VITASENSE_LAKE_DB", str(tmp_path))
    al = load_alerts()
    assert len(al) == 3
    s = summarize()
    assert s["total"] == 3 and s["by_scenario"][19]["count"] == 2


def test_missing_and_corrupt(tmp_path):
    assert load_alerts(str(tmp_path)) == []
    (tmp_path / "alerts.json").write_text("{bad")
    assert load_alerts(str(tmp_path)) == []


def test_merge_within_3s():
    m = merge_alerts([A(19, 0, 2, 0.7), A(19, 4, 6, 0.95), A(19, 20, 22), A(6, 0, 1)])
    assert len(m) == 3
    first = [a for a in m if a["scenario_id"] == 19 and a["start"] == 0][0]
    assert first["end"] == 6 and first["confidence"] == 0.95 and len(first["evidence_paths"]) == 2


def test_null_bbox_never_ships(tmp_path):
    (tmp_path / "alerts.json").write_text(json.dumps([A(19, 0, 2), dict(A(6, 0, 1), bbox=[.1, .1, .5, .5])]))
    al = load_alerts(str(tmp_path))
    assert al[0]["bbox"] == [0.0, 0.0, 1.0, 1.0] and al[0]["bbox_source"] == "fallback_full_frame"
    assert al[1]["bbox_source"] == "rule"


def test_suppressed_scenario_44_dropped(tmp_path):
    (tmp_path / "alerts.json").write_text(json.dumps([A(44, 0, 2), A(19, 0, 2)]))
    assert [a["scenario_id"] for a in load_alerts(str(tmp_path))] == [19]
    assert [a["scenario_id"] for a in merge_alerts([A(44, 0, 2), A(19, 0, 2)])] == [19]


def _obs():
    import numpy as np
    from vitasense.scenarios.observations import Det, VideoObs
    o = VideoObs(video_path="x.mp4", duration=10)
    o.times = [float(t) / 2 for t in range(20)]
    o.dets["coco"] = [Det(t, "person", .9, (.1 * k, .2, .1 * k + .1, .6), tid=k) for t in o.times if 2 <= t <= 4 for k in (1, 2)]
    o.gray_t = o.times
    o.gray = [np.zeros((90, 160), np.uint8) for _ in o.times]
    for i, t in enumerate(o.times):
        if t >= 6:
            o.gray[i][20:50, 100:140] = 255
    return o


def test_derive_box_sources():
    from vitasense.alerts.boxes import derive_box
    o = _obs()
    r = derive_box(o, 20, 2.0, 4.0)
    assert r["bbox_source"] == "detector" and len(r["bbox_timeline"]) >= 2 * 5
    r = derive_box(o, 4, 5.5, 9.0)
    assert r["bbox_source"] == "roi_diff" and r["bbox"][0] > 0.5
    r = derive_box(o, 36, 8.5, 9.5)   # audio-only, nothing person/flash; region motion absent
    assert r["bbox"] is not None
    o.dets["coco"] = []
    o.gray = [g * 0 for g in o.gray]
    r = derive_box(o, 36, 8.5, 9.5)
    assert r["bbox_source"] == "fallback_full_frame" and r["bbox"] == [0.0, 0.0, 1.0, 1.0]


def test_scenario_44_disabled():
    from vitasense.scenarios import list_scenarios
    from vitasense.scenarios.specs import SPECS
    assert [s for s in list_scenarios() if s["id"] == 44][0]["status"] == "disabled"
    assert SPECS[44].rule(None, {}, 44) == []
