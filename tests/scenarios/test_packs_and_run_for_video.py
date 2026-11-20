"""Scenario packs + scenarios.run_for_video orchestration (detectors/verifier stubbed: no models, no GPU)."""
import json

import pytest

from vitasense import scenarios as S
from vitasense.scenarios import Candidate, packs
from vitasense.scenarios.schema import Verification


def test_packs_only_reference_real_scenarios_and_name_loitering():
    assert set(packs.PACKS) == {"indoor_residential", "outdoor", "parking", "industrial", "office", "dashcam", "fall_care", "public_safety"}
    for name in packs.PACKS:
        ids = packs.scenarios_for_pack(name)
        assert ids and set(ids) <= set(S.SPECS)
    assert S.SCENARIOS[28]["name"] == "Loitering" and "uspicious" not in json.dumps(S.SCENARIOS[28])
    with pytest.raises(KeyError):
        packs.scenarios_for_pack("nope")


def test_passes_and_detectors():
    assert packs.passes_for([27]) == {"weapon", "coco", "weapon_hr"}   # tiered weapon flags need person boxes (hand zone); weapon_hr = small-object pass
    assert packs.passes_for([43]) == {"coco", "forklift"}
    assert packs.passes_for([3]) == {"coco", "gallery"}
    assert packs.passes_for([9]) == {"audio"}
    assert packs.passes_for([]) == set()
    assert packs.detectors_for([27, 6]) == {"weapon", "pose", "objects"}
    assert packs.detectors_for([41]) == {"ppe", "objects"}
    assert packs.detectors_for([11]) == {"hazard"}
    assert packs.detectors_for([19]) >= {"intrusion", "objects"}
    for n in packs.PACKS:
        assert packs.detectors_for(packs.PACKS[n]) <= {"objects", "hazard", "weapon", "pose", "ppe", "pets", "gunshot", "intrusion"}


@pytest.fixture
def stub(monkeypatch, tmp_path):
    import vitasense.alerts as A
    monkeypatch.setattr(S._enabled, "is_enabled", lambda sid, inc=False: True)
    monkeypatch.setattr(A._enabled, "is_enabled", lambda sid, inc=False: True)     # alerts loads its own copy of enabled.py
    calls = {}
    monkeypatch.setattr(S, "prepare_observations", lambda path, cfg=None, cache_dir=None, passes=None, **k: calls.setdefault("passes", set()).update(passes))   # one call per sample_fps group: union
    mk = lambda sid, t: Candidate(sid, "/v/a.mp4", t, t + 4, score=0.8, evidence_ts=[t], box=[.1, .1, .5, .5], reason="r")
    monkeypatch.setattr(S, "detect", lambda sid, *a, **k: [mk(sid, 1.0)] if sid != 6 else [mk(sid, 1.0), mk(sid, 30.0)])

    def vc(c, evid, cache=None, emb_paths=None):
        ok = c.start_ts < 20 and c.scenario_id != 27
        return Verification(c.scenario_id, "yes" if ok else "no", 0.9 if ok else 0.1, "margin 0.90 >= 0.50" if ok else "margin 0.10 < 0.50",
                            ["e.jpg"], "", "zeroshot", 0.5, {})
    monkeypatch.setattr(S._verifier, "verify_candidate", vc)
    monkeypatch.setattr(S._verifier, "unload", lambda: None)
    return calls


def test_run_for_video_merges_per_video_and_carries_verifier_fields(stub, tmp_path):
    db = tmp_path / "db"
    db.mkdir()
    (db / "alerts.json").write_text(json.dumps([dict(video_id="other.mp4", scenario_id=6, start=0, end=1)]))
    (db / "audit_rejected.json").write_text(json.dumps([dict(video_id="a.mp4", scenario_id=99, start=0, end=1)]))   # stale entry of THIS video
    prog = []
    out = S.run_for_video("/v/a.mp4", [6, 27, 11], progress_cb=lambda *a: prog.append(a), db_dir=str(db))
    assert stub["passes"] == {"pose", "coco", "weapon", "weapon_hr", "fire"}
    assert sorted(a["scenario_id"] for a in out) == [6, 11]
    a6 = next(a for a in out if a["scenario_id"] == 6)
    assert a6["verifier_score"] == 0.9 and "margin" in a6["verifier_reason"] and a6["verifier_method"] == "zeroshot" and a6["bbox"]
    alerts = json.loads((db / "alerts.json").read_text())
    assert {a["video_id"] for a in alerts} == {"other.mp4", "a.mp4"} and len(alerts) == 3
    rej = json.loads((db / "audit_rejected.json").read_text())
    assert sorted((r["scenario_id"]) for r in rej) == [6, 27] and all("verifier_reason" in r and r["verdict"] == "no" for r in rej)
    assert prog[-1][0] == "done" and not list(db.glob("*.tmp"))


def test_run_for_video_no_enabled_scenarios_clears_video_only(monkeypatch, tmp_path):
    monkeypatch.setattr(S._enabled, "is_enabled", lambda sid, inc=False: False)
    monkeypatch.setattr(S._enabled, "is_alert_unvalidated", lambda sid: False)
    db = tmp_path
    (db / "alerts.json").write_text(json.dumps([dict(video_id="a.mp4", scenario_id=6), dict(video_id="b.mp4", scenario_id=6)]))
    assert S.run_for_video("/v/a.mp4", [6], db_dir=str(db)) == []
    assert [a["video_id"] for a in json.loads((db / "alerts.json").read_text())] == ["b.mp4"]
