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


def test_pet_queries_route_to_the_pets_scan():
    from vitasense.scenarios import router
    for q in ("cat", "dog running", "puppy"):
        r = router.lexical(q)
        assert r is not None and r.sid == 17 and r.spec["scan"] == "pets" and r.spec["scan_alerts"] is False
    assert router.lexical("person") is None and router.lexical("") is None


def test_pet_query_queues_a_lake_only_scan(monkeypatch):
    calls = []
    monkeypatch.setattr(data, "sources", lambda probe=False: [{"name": "y.mp4", "path": __file__}])
    monkeypatch.setattr(data, "hidden_names", lambda: set())
    monkeypatch.setattr(data, "_scan_done", lambda path, vid, route: False)
    monkeypatch.setattr(data, "start_secondary", lambda path, ids, alerts=True: calls.append((ids, alerts)) or True)
    data.JOBS.pop("scan:y.mp4", None)
    assert data.ensure_scans("cat", None) == ["y.mp4"]
    assert calls == [([17], False)]                   # search rows only: no alerts are generated for a pet query
    calls.clear()
    monkeypatch.setattr(data, "_scan_done", lambda path, vid, route: True)
    assert data.ensure_scans("cat", None) == [] and not calls   # already scanned: nothing queued
