import json
from pathlib import Path

import pytest

from vitasense.alerts import load_alerts, merge_alerts
from vitasense.scenarios import detect, enabled, list_scenarios

JSON = Path(enabled._PATH)
CANDIDATES = [3, 5, 9, 10, 13, 16, 29, 31, 32, 33, 34, 35, 37, 39, 40, 41, 43]
WITHDRAWN = [1, 2, 7, 8, 12, 15, 18, 20, 36, 44]
VALIDATED = [11, 19, 52]
UNVALIDATED_ALERTING = [6, 27, 30, 45, 53, 54]   # enabled.json "alert_unvalidated": alerts are shown, labelled Unvalidated
ALERTING = sorted(VALIDATED + UNVALIDATED_ALERTING)
NEEDS_REVALIDATION = [4, 6, 14, 17, 26, 28, 38, 42, 45]   # VLM removed: re-gated with the CLIP verifier, bar not met / no footage


def A(sid, s=0, vid="v.mp4"):
    return dict(alert_id=f"{sid}-{s}", scenario_id=sid, scenario_name=f"n{sid}", category="c", status="implemented",
                video_id=vid, start=s, end=s + 2, confidence=0.9, vlm_reason="r", bbox=None,
                evidence_paths=[f"{s}.jpg"], sheet_path="s.jpg")


def test_json_schema_sanity():
    d = json.loads(JSON.read_text())
    assert d["version"] == 1
    for k, e in d["scenarios"].items():
        assert 1 <= int(k) <= 54
        assert e["status"] in enabled.STATUSES
        assert e.get("reason")
    assert enabled.enabled_ids() == VALIDATED
    assert all(enabled.status(i) == "needs_revalidation" for i in NEEDS_REVALIDATION)
    for lst, st in ((CANDIDATES, "candidate"), (WITHDRAWN, "withdrawn")):
        assert all(enabled.status(i) == st for i in lst)


def test_unknown_id_disabled():
    assert not enabled.is_enabled(999) and enabled.status(999) == "withdrawn"


@pytest.mark.parametrize("sid", CANDIDATES + WITHDRAWN)
def test_detect_gated_before_any_model(sid):
    # returns [] without touching the (nonexistent) video, i.e. no observation/model pass runs
    assert detect(sid, "/nonexistent.mp4", None, {}) == []


def test_detect_candidates_flag_passes_gate(monkeypatch):
    from vitasense import scenarios as S
    called = []
    monkeypatch.setattr(S, "get_observations", lambda *a, **k: called.append(1) or (_ for _ in ()).throw(RuntimeError("reached")))
    with pytest.raises(RuntimeError):
        detect(6, "/x.mp4", None, {}, include_candidates=True)
    assert called
    assert detect(1, "/x.mp4", None, {}, include_candidates=True) == []   # withdrawn never passes


def test_list_scenarios_status():
    rows = {s["id"]: s for s in list_scenarios()}
    assert rows[19]["enabled"] and rows[19]["registry_status"] == "validated"
    assert not rows[10]["enabled"] and rows[10]["registry_status"] == "candidate"
    assert rows[44]["registry_status"] == "withdrawn"
    assert {s["id"] for s in list_scenarios(include_hidden=False)} == set(ALERTING)
    assert all(rows[i]["unvalidated"] for i in UNVALIDATED_ALERTING) and not any(rows[i]["unvalidated"] for i in VALIDATED)


def test_alerts_loader_filters(tmp_path):
    al = [A(i) for i in sorted(set(CANDIDATES + WITHDRAWN + VALIDATED + NEEDS_REVALIDATION + UNVALIDATED_ALERTING))]
    (tmp_path / "alerts.json").write_text(json.dumps(al))
    assert sorted(a["scenario_id"] for a in load_alerts(str(tmp_path))) == ALERTING
    assert sorted(a["scenario_id"] for a in merge_alerts(al)) == ALERTING


def test_per_video_suppression_kept(tmp_path, monkeypatch):
    import vitasense.alerts as AL
    monkeypatch.setitem(AL.SUPPRESSED_PAIRS, ("factory_press_line_camA_compilation.mp4", 19), "test")
    al = [A(19, vid="factory_press_line_camA_compilation.mp4"), A(19, vid="other.mp4")]
    (tmp_path / "alerts.json").write_text(json.dumps(al))
    assert [a["video_id"] for a in load_alerts(str(tmp_path))] == ["other.mp4"]
