"""High-resolution cat/dog pass: evidence floor, on-demand trigger from the registry, and the pet scenario's detector mapping."""
from vitasense.lake import labels
from vitasense.scenarios import packs
from vitasense.ui import data


def test_pet_orphan_needs_hits_and_one_confident_detection():
    assert not labels.pet_orphan_ok(2, 0.9)          # two samples: noise
    assert not labels.pet_orphan_ok(5, 0.25)         # never confident
    assert labels.pet_orphan_ok(3, 0.30)


def test_pet_scenario_maps_to_pets_pass():
    assert "pets" in packs.detectors_for([17])
    assert "pets" not in packs.detectors_for([27])


def test_query_names_pet_scan_from_registry_not_a_word_list():
    assert data.lake_scan_scenario("cat") == 17
    assert data.lake_scan_scenario("dog running") == 17
    assert data.lake_scan_scenario("person") is None
    assert data.lake_scan_scenario("") is None


def test_pet_query_queues_a_lake_only_scan(monkeypatch):
    calls = []
    monkeypatch.setattr(data, "sources", lambda probe=False: [{"name": "y.mp4", "path": __file__}])
    monkeypatch.setattr(data, "hidden_names", lambda: set())
    monkeypatch.setattr(data, "_pets_done", lambda p: False)
    monkeypatch.setattr(data, "start_secondary", lambda path, ids, alerts=True: calls.append((ids, alerts)) or True)
    data.JOBS.pop("scan:y.mp4", None)
    assert data.ensure_scans("cat", None) == ["y.mp4"]
    assert calls == [([17], False)]                   # search rows only: no alerts are generated for a pet query
    calls.clear()
    monkeypatch.setattr(data, "_pets_done", lambda p: True)
    assert data.ensure_scans("cat", None) == [] and not calls   # already scanned: nothing queued
