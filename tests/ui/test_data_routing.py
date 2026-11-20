"""ui/data.py answers a routed query from the route's own result source (scenarios/answers.json), not from per-scenario branches."""
import time
import types

import pytest

from vitasense.scenarios import router
from vitasense.ui import data


class _Svc:
    def __init__(self):
        self.searched = []
        self.ingested = None

    def display_window(self, s, e, dur=None):
        return max(0.0, s - 1), e + 1

    def search(self, q, **kw):
        self.searched.append(q)
        return [{"video_id": "v.mp4", "start": 0.0, "end": 1.0, "score": 50, "class_name": "lake"}]

    def list_videos(self):
        return [{"video_id": "v.mp4", "video_path": "/x/v.mp4", "duration": 30.0}]

    def ingest_secondary(self, path, scenarios=None, enabled_detectors=None, progress_cb=None):
        self.ingested = (path, tuple(scenarios), dict(enabled_detectors or {}))


@pytest.fixture
def env(monkeypatch):
    svc = _Svc()
    monkeypatch.setattr(data, "svc", lambda: svc)
    monkeypatch.setattr(data, "videos", lambda: svc.list_videos())
    monkeypatch.setattr(data, "alerts", lambda: [])
    data.JOBS.clear()
    return svc


def _route(rid):
    return router.Route(rid, router.specs()[rid].get("sid"), router.specs()[rid], "lexical", 1.0)


def test_events_route_is_answered_by_its_provider(env, monkeypatch):
    got = {}
    monkeypatch.setattr(data, "provider_events", lambda name, vid, kind=None: got.update(args=(name, vid, kind)) or
                        [{"start": 2.0, "end": 8.0, "score": 91.0, "bbox": [0, 0, 1, 1], "bbox_timeline": []}])
    r = data._events_results("v.mp4", _route("30"))
    assert got["args"] == ("violence_events", "v.mp4", "fight")
    assert len(r) == 1 and r[0]["class_name"] == "fight" and r[0]["scenario_id"] == 30
    assert r[0]["badges"] == ["Fight (unvalidated candidate)"] and r[0]["event_id"] == "fight_0" and r[0]["play_start"] == 1.0


def test_each_provider_route_uses_its_own_kind_and_label(env, monkeypatch):
    seen = []
    monkeypatch.setattr(data, "provider_events", lambda name, vid, kind=None: seen.append((name, kind)) or [{"start": 0, "end": 3, "score": 80}])
    for rid, label in (("6", "person falling"), ("51", "driver on phone"), ("53", "aggression"), ("54", "vandalism")):
        assert data._events_results("v.mp4", _route(rid))[0]["class_name"] == label
    assert seen == [("fall_events", None), ("driver_events", None), ("violence_events", "aggression"), ("violence_events", "vandalism")]


def test_not_computed_falls_back_to_lake_search_unless_a_scan_runs(env, monkeypatch):
    monkeypatch.setattr(data, "provider_events", lambda *a, **k: None)
    monkeypatch.setattr(data, "_route", lambda q: _route("30"))
    assert data._events_results("v.mp4", _route("30")) is None
    assert data.search_cached("fight", "v.mp4", 0)[0]["class_name"] == "lake"      # nothing stored, no scan: ordinary search
    data.JOBS["scan:v.mp4"] = {"status": "running"}
    assert data._events_results("v.mp4", _route("30")) == []                         # scan running: empty, not junk lake rows
    assert data.search_cached("fight", "v.mp4", 0) == []


def test_alert_route_returns_stored_alerts_only(env, monkeypatch):
    al = [{"alert_id": "a1", "scenario_id": 27, "video_id": "v.mp4", "start": 1.0, "end": 4.0, "confidence": 0.9, "label": "Probable weapon (unvalidated alert)",
           "scenario_name": "Weapon", "unvalidated": True, "bbox": [0, 0, 1, 1], "bbox_timeline": []},
          {"alert_id": "a2", "scenario_id": 6, "video_id": "v.mp4", "start": 1.0, "end": 4.0, "confidence": 0.9}]
    monkeypatch.setattr(data, "alerts", lambda: al)
    monkeypatch.setattr(data, "_route", lambda q: _route("27"))
    r = data.search_cached("gun", "v.mp4", 0)
    assert [x["event_id"] for x in r] == ["a1"] and r[0]["score_label"] == "Detector confidence"
    assert env.searched == []                                                         # the lake search is never consulted for a gun


def test_unrouted_query_is_the_ordinary_lake_search(env, monkeypatch):
    monkeypatch.setattr(data, "_route", lambda q: None)
    assert data.search_cached("black car", None, 0)[0]["class_name"] == "lake" and env.searched == ["black car"]


def test_identity_route_hands_the_route_to_face_events(env, monkeypatch):
    from vitasense.scenarios import face_events
    seen = {}
    monkeypatch.setattr(face_events, "events", lambda vid, path, q, db_dir=None, route=None: seen.update(route=route) or
                        [{"start": 1.0, "end": 2.0, "bucket": "stranger"}])
    monkeypatch.setattr(data, "_route", lambda q: _route("3"))
    r = data.search_cached("strangers", "v.mp4", 0)
    assert seen["route"].id == "3" and r[0]["bucket"] == "stranger" and "play_start" in r[0]


def test_face_intent_comes_from_the_route_not_a_word_list():
    from vitasense.scenarios import face_events
    assert face_events.intent("anything", [], _route("3")) == {"kind": "stranger", "person": None}
    assert face_events.intent("anything", [], _route("52"))["kind"] == "known"
    assert face_events.intent("anything", [], _route("identity_all"))["kind"] == "all"
    assert face_events.intent("where is Alice Smith", ["Alice Smith"], None) == {"kind": "person", "person": "Alice Smith"}
    assert face_events.intent("black car", ["Alice Smith"], None) is None
    assert face_events.intent("fight", [], _route("30")) is None


def test_ensure_scans_queues_only_sources_without_the_answer(env, monkeypatch, tmp_path):
    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    calls = []
    monkeypatch.setattr(data, "sources", lambda probe=False: [{"name": "v.mp4", "path": str(f)}])
    monkeypatch.setattr(data, "hidden_names", lambda: set())
    monkeypatch.setattr(data, "start_secondary", lambda path, ids, alerts=True: calls.append((tuple(ids), alerts)) or True)
    monkeypatch.setattr(data, "_scan_done", lambda path, vid, route: False)
    for q, expect in (("fight", ((30,), True)), ("a man with a gun", ((27,), True)), ("cat", ((17,), False)), ("vandalism", ((54,), True))):
        calls.clear()
        assert data.ensure_scans(q, None) == ["v.mp4"] and calls == [expect], q
    for q in ("black car", "who is in the video", "strangers"):          # no scan: not routed / identity answers from the gallery
        calls.clear()
        assert data.ensure_scans(q, None) == [] and not calls, q
    monkeypatch.setattr(data, "_scan_done", lambda path, vid, route: True)
    calls.clear()
    assert data.ensure_scans("fight", None) == [] and not calls


def test_start_secondary_runs_what_the_route_table_says(env, monkeypatch):
    ran = []
    import vitasense.scenarios as S
    from vitasense.scenarios import fall_events, violence_events
    monkeypatch.setattr(S, "run_for_video", lambda path, ids, progress_cb=None: ran.append(("alerts", tuple(ids))))
    monkeypatch.setattr(violence_events, "compute", lambda path, *a, **k: ran.append(("violence", path)))
    monkeypatch.setattr(fall_events, "compute", lambda path, *a, **k: ran.append(("fall", path)))
    monkeypatch.setattr(data, "scanned", lambda *a: False)
    monkeypatch.setattr(data.store, "load", lambda k, d=None: {} if d is None else d)
    monkeypatch.setattr(data.store, "save", lambda k, v: None)
    assert data.start_secondary("/x/v.mp4", [30, 53, 54]) is True
    for _ in range(100):
        if data.JOBS["scan:v.mp4"]["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert data.JOBS["scan:v.mp4"]["status"] == "done", data.JOBS["scan:v.mp4"]["error"]
    assert ("alerts", (30, 53, 54)) in ran and ran.count(("violence", "/x/v.mp4")) == 1       # one provider run for three scenarios
    assert not any(r[0] == "fall" for r in ran)


def test_weapon_route_does_not_also_run_the_legacy_lake_specialist(env, monkeypatch):
    import vitasense.scenarios as S
    monkeypatch.setattr(S, "run_for_video", lambda *a, **k: None)
    monkeypatch.setattr(data.store, "load", lambda k, d=None: {} if d is None else d)
    monkeypatch.setattr(data.store, "save", lambda k, v: None)
    data.start_secondary("/x/w.mp4", [27])
    for _ in range(100):
        if data.JOBS["scan:w.mp4"]["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert data.JOBS["scan:w.mp4"]["status"] == "done"
    assert env.ingested is None or "weapon" not in env.ingested[2]


def test_scenario_filters_come_from_answers_json(monkeypatch):
    monkeypatch.setattr(data, "scenarios", lambda include_hidden=False: [{"id": 30, "name": "Fight"}, {"id": 27, "name": "Weapon detection"}, {"id": 99, "name": "Zebra"}])
    f = data.scenario_filters()
    assert f == {"Fight": {30}, "Weapon": {27}}


def test_events_ver_changes_with_a_provider_store(monkeypatch, tmp_path):
    from vitasense.scenarios import violence_events
    monkeypatch.setenv("VITASENSE_LAKE_DB", str(tmp_path))
    a = data.events_ver()
    (tmp_path / violence_events.NAME).write_text("{}")
    time.sleep(0.01)
    assert data.events_ver() != a
