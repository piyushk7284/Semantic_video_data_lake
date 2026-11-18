import json
import threading
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

MAIN = str(Path(__file__).resolve().parents[2] / "src/vitasense/ui/main.py")


def _ev(i, score):
    return {"event_id": f"e{i}", "video_id": "demo_clip.mp4", "video_path": "a.mp4", "start": 1.0 + 10 * i, "end": 3.0 + 10 * i, "score": score,
            "class_name": "person", "badges": [], "bbox": [0.1, 0.1, 0.5, 0.5], "bbox_timeline": [],
            "crop_path": "", "thumb_path": "", "verification": None, "scenario_id": None}


@pytest.fixture
def app(tmp_path, monkeypatch, enable_6_19):
    import streamlit as st
    from vitasense.lake import service
    from vitasense.ui import data
    alerts = [{"alert_id": "x1", "scenario_id": 19, "scenario_name": "Fire", "category": "Safety", "env": "site",
               "status": "proxy", "video_id": "demo_clip.mp4", "video_path": "a.mp4", "start": 1, "end": 3, "confidence": 0.9,
               "vlm_reason": "flames visible", "vlm_model": "m", "bbox": [0.1, 0.1, 0.5, 0.5], "evidence_paths": [], "sheet_path": ""},
              {"alert_id": "x2", "scenario_id": 6, "scenario_name": "Fall", "category": "Safety", "env": "site",
               "status": "implemented", "video_id": "missing.mp4", "video_path": "a.mp4", "start": 5, "end": 6, "confidence": 0.3,
               "vlm_reason": "", "vlm_model": "m", "bbox": None, "evidence_paths": [], "sheet_path": ""}]
    (tmp_path / "alerts.json").write_text(json.dumps(alerts))
    demo, up = tmp_path / "demo", tmp_path / "up"
    demo.mkdir()
    (demo / "demo_clip.mp4").write_bytes(b"not a real video")
    (demo / "videos.txt").write_text("demo_sources/demo_clip.mp4\t11,14\ndemo_sources/missing.mp4\t11\n")
    (demo / "sources.json").write_text(json.dumps({"sources": [{"file": "demo_clip.mp4", "title": "Nice Clip Title"}]}))
    monkeypatch.setenv("VITASENSE_LAKE_DB", str(tmp_path))
    monkeypatch.setenv("VITASENSE_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(data, "DEMO_DIR", demo)
    monkeypatch.setattr(data, "UPLOAD_DIR", up)
    data.JOBS.clear()
    calls = []
    monkeypatch.setattr(service, "list_videos", lambda: [{"video_id": "a.mp4", "video_path": "a.mp4", "duration": 10.0,
                                                          "n_events": 3, "classes": ["person"], "thumb_path": ""},
                                                         {"video_id": "demo_clip.mp4", "video_path": str(demo / "demo_clip.mp4"),
                                                          "duration": 5.0, "n_events": 2, "classes": [], "thumb_path": ""}])
    monkeypatch.setattr(service, "search", lambda q, video_id=None, min_rel=0, limit=12, min_dur=1.0, label_pack=None:
                        calls.append(q) or [_ev(1, 90.0), _ev(2, 40.0)])
    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(MAIN, default_timeout=20)
    at.calls = calls
    at.tmp = tmp_path
    return at


def _text(at):
    return " ".join(m.value for m in at.markdown)


def test_home_renders(app):
    at = app.run()
    assert not at.exception
    t = _text(at)
    assert "VitaSense" in t and "What are you looking for?" in t and "Overview" in t
    assert any("Connect new source" in b.label for b in at.button)


def test_alerts_filter_and_source_scenarios(app):
    at = app.run()
    at.session_state["view"] = "Alerts"
    at.run()
    t = _text(at)
    assert "Fire" in t and "indirect cue" in t and "Fall" not in t  # 30% < default 50
    at.slider(key="conf_alerts").set_value(20).run()  # the Filters slider
    assert "Fall" in _text(at)
    (app.tmp / "state").mkdir(exist_ok=True)
    (app.tmp / "state" / "sources.json").write_text(json.dumps(  # per-source selection: only scenario 6 monitored
        {"demo_clip.mp4": {"pack": "Custom", "scenarios": [6]}, "missing.mp4": {"pack": "Custom", "scenarios": [6]}}))
    at.run()
    t = _text(at)
    assert "Fall" in t and "Fire" not in t


def test_sources_curated_only(app):
    from vitasense.ui import data
    data.UPLOAD_DIR.mkdir(exist_ok=True)
    (data.UPLOAD_DIR / "mine.mp4").write_bytes(b"x")
    at = app.run()
    at.session_state["view"] = "Sources"
    at.run()
    assert not at.exception
    t = _text(at)
    assert "Nice Clip Title" in t and "Indexed" in t          # curated, titled from sources.json
    assert "missing" in t and "Unavailable" in t              # listed in videos.txt but not in the lake
    assert "mine" in t and "Uploaded" in t                # user upload tagged
    labels = [b.label for b in at.button]
    assert labels.count("Ingest") == 1 and "Re-ingest" not in labels  # only the un-indexed upload offers Ingest
    names = [s["name"] for s in data.sources(probe=False)]
    assert names == ["demo_clip.mp4", "missing.mp4", "mine.mp4"]
    assert [s["status"] for s in data.sources(probe=False)][:2] == ["indexed", "unavailable"]


def test_chat_one_search_slider_and_investigation(app):
    from vitasense.ui import store
    at = app.run()
    at.session_state["pending"] = "person walking"
    at.session_state["view"] = "Chat"
    at.run()
    assert not at.exception and at.calls.count("person walking") == 1
    cards = lambda: sum("CLIP relevance" in m.value for m in at.markdown)
    assert not any("VLM" in b.label for b in at.button)
    assert cards() == 1  # only the 90% result at default 50
    at.slider(key="conf_chat").set_value(10).run()
    assert cards() == 2 and at.calls.count("person walking") == 1  # slider re-filters without searching
    inv = json.loads((app.tmp / "state" / "investigations.json").read_text())
    assert len(inv) == 1 and inv[0]["title"] == "person walking" and inv[0]["n_results"] == 2
    at.session_state["view"] = "Investigations"
    at.run()
    assert "person walking" in _text(at)
    assert store.load("investigations", [])[0]["id"] == inv[0]["id"]


def test_ingest_queue_and_duplicates(app, monkeypatch):
    from vitasense.lake import service
    from vitasense.ui import data
    app.run()
    monkeypatch.setattr(service, "indexed_stages", lambda p: {"primary": False, "secondary": set()}, raising=False)
    gate, started = threading.Event(), []
    monkeypatch.setattr(service, "ingest_primary", raising=False, value=lambda p, progress_cb=None: (started.append(p), gate.wait(5), None)[2])
    monkeypatch.setattr(data, "_SEM", threading.Semaphore(1))
    for n in ("one.mp4", "two.mp4"):
        (data.UPLOAD_DIR).mkdir(exist_ok=True)
        (data.UPLOAD_DIR / n).write_bytes(b"x")
        assert data.start_ingest(str(data.UPLOAD_DIR / n))
    time.sleep(0.3)
    assert [j["status"] for j in data.JOBS.values()] == ["running", "queued"]  # max 1 concurrent, rest queued
    assert not data.start_ingest(str(data.UPLOAD_DIR / "one.mp4"))  # no duplicate job
    gate.set()
    time.sleep(0.5)
    assert all(j["status"] == "done" for j in data.JOBS.values())

    class UF:  # same name, different size -> suffixed copy
        name, size = "one.mp4", 3
        def getbuffer(self): return b"abc"
    assert Path(data.save_upload(UF())).name == "one_1.mp4"


def test_store_sources_roundtrip(app):
    from vitasense.ui import store
    assert store.get_source("a.mp4") is None and store.load_sources() == {}
    store.save_source("a.mp4", "parking", [3, 1, 3])
    assert store.get_source("a.mp4")["scenarios"] == [1, 3] and store.get_source("a.mp4")["pack"] == "parking"


def test_autostart_primary_silent(app, monkeypatch):
    from vitasense.lake import service
    from vitasense.ui import data
    app.run()
    data.UPLOAD_DIR.mkdir(exist_ok=True)
    (data.UPLOAD_DIR / "new.mp4").write_bytes(b"x")
    (data.UPLOAD_DIR / "done.mp4").write_bytes(b"x")
    started = []
    monkeypatch.setattr(service, "indexed_stages", lambda p: {"primary": Path(p).name == "done.mp4", "secondary": set()}, raising=False)
    monkeypatch.setattr(service, "ingest_primary", lambda p, progress_cb=None: started.append(Path(p).name), raising=False)
    monkeypatch.setitem(data._AUTO, "done", False)
    assert data.autostart_primary() == 1
    time.sleep(0.3)
    assert started == ["new.mp4"] and data.autostart_primary() == 0  # once only


def test_secondary_job_and_scenarios_dialog(app, monkeypatch):
    import sys
    import types
    import vitasense
    from vitasense.lake import service
    from vitasense.ui import data, store
    calls = []
    packs = types.ModuleType("vitasense.scenarios.packs")
    packs.PACKS = {"parking": [4, 11], "office": [4]}
    packs.scenarios_for_pack = lambda n: packs.PACKS[n]
    packs.detectors_for = lambda ids: {"fire"} if 11 in ids else set()
    S = types.ModuleType("vitasense.scenarios")  # stub: the real package is being refactored concurrently
    S.packs = packs
    monkeypatch.setitem(sys.modules, "vitasense.scenarios", S)
    monkeypatch.setitem(sys.modules, "vitasense.scenarios.packs", packs)
    monkeypatch.setattr(vitasense, "scenarios", S, raising=False)
    monkeypatch.setattr(service, "ingest_secondary", lambda p, scenarios=None, enabled_detectors=None, progress_cb=None:
                        calls.append(("sec", scenarios, enabled_detectors)) or progress_cb({"done_sec": 5, "total_sec": 10}),
                        raising=False)
    monkeypatch.setattr(S, "run_for_video", lambda p, ids, progress_cb=None: calls.append(("run", ids)) or [], raising=False)
    monkeypatch.setattr(data, "validated_scenarios", lambda: [{"id": 4, "name": "Fall", "category": "Safety", "status": "implemented"},
                                                              {"id": 11, "name": "Suspicious loitering", "category": "Site", "status": "implemented"}])
    app.run()
    assert data.packs() == packs.PACKS and data.label("Suspicious loitering") == "Loitering"
    page = ("import streamlit as st\nfrom vitasense.ui import dialogs\n"
            "dialogs.scenarios_dialog({'name': 'demo_clip.mp4', 'title': 'T', 'path': 'x/demo_clip.mp4', 'status': 'indexed'})\n")
    f = app.tmp / "dlg.py"
    f.write_text(page)
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(f), default_timeout=20).run()
    assert not at.exception
    labels = [c.label for c in at.checkbox]
    assert labels == ["Fall", "Loitering"]
    at.selectbox(key="sc_pack_demo_clip.mp4").select("parking").run()
    assert all(c.value for c in at.checkbox)
    at.selectbox(key="sc_pack_demo_clip.mp4").select("office").run()
    assert [c.value for c in at.checkbox] == [True, False]
    [b for b in at.button if b.label == "Save and analyse"][0].click().run()
    time.sleep(0.5)
    assert store.get_source("demo_clip.mp4")["scenarios"] == [4]
    assert calls == [("run", [4])]      # scenario 4 needs no lake specialist, so no secondary ingest (enabled_detectors is a {name: True} dict, never a set)
    assert data.scan_job("demo_clip.mp4")["status"] == "done"


def test_register_upload_replaces_attached_and_resets_chat(monkeypatch):
    import streamlit as st
    from vitasense.ui import actions, data
    monkeypatch.setattr(st, "session_state", {"sel_list": ["old.mp4"], "msgs": [{"role": "user"}], "inv_id": "i1", "viewing": "old.mp4"})
    monkeypatch.setattr(data, "save_upload", lambda uf: f"/up/{uf}")
    monkeypatch.setattr(data, "start_ingest", lambda p: True)
    assert actions.register_upload(["new.mp4"]) == ["new.mp4"]
    ss = st.session_state
    assert ss["sel_list"] == ["new.mp4"]                       # replaced, not appended
    assert "msgs" not in ss and "inv_id" not in ss and "viewing" not in ss   # fresh thread


def test_use_in_chat_resets_thread_and_attaches_only_given(monkeypatch):
    import streamlit as st
    from vitasense.ui import actions
    monkeypatch.setattr(st, "session_state", {"sel_list": ["old.mp4"], "msgs": [{"role": "user"}], "inv_id": "i1", "viewing": "old.mp4"})
    actions.use_in_chat(["existing.mp4"])
    ss = st.session_state
    assert ss["sel_list"] == ["existing.mp4"]
    assert "msgs" not in ss and "inv_id" not in ss and "viewing" not in ss


def test_scenario_filters_are_scenarios_not_status(monkeypatch):
    from vitasense.ui import data
    reg = [{"id": 19, "name": "Night intrusion"}, {"id": 52, "name": "Known person recognised"}, {"id": 3, "name": "Stranger alert"},
           {"id": 6, "name": "Fall detection"}, {"id": 11, "name": "Smoke/fire detection"}]
    monkeypatch.setattr(data, "scenarios", lambda include_hidden=False: reg)
    f = data.scenario_filters()
    assert {"Night intrusion", "Known person", "Stranger", "Person falling", "Fire", "Smoke"} <= set(f)
    assert data.filter_ids([]) is None and data.filter_ids(["Night intrusion"]) == {19}


def test_unvalidated_alert_is_labelled_and_pickable(monkeypatch):
    from vitasense.ui import data, views_alerts
    assert "Unvalidated" in views_alerts._status_chip({"unvalidated": True, "status": "implemented"})
    assert "Unvalidated" not in views_alerts._status_chip({"status": "implemented"})
    from vitasense.scenarios import enabled
    monkeypatch.setattr(enabled, "is_alerting", lambda sid: sid in (19, 6))
    monkeypatch.setattr(enabled, "is_enabled", lambda sid, include_candidates=False: sid == 19)
    monkeypatch.setattr(data, "scenarios", lambda include_hidden=False: [{"id": 19, "name": "Night intrusion"}, {"id": 6, "name": "Fall"}, {"id": 4, "name": "Door"}])
    got = {s["id"]: s["unvalidated"] for s in data.validated_scenarios()}
    assert got == {19: False, 6: True}


def test_identity_results_are_bucketed_and_strangers_toggle(app, monkeypatch):
    from vitasense.ui import data

    def ev(i, bucket, label, start):
        return {**_ev(i, 90.0), "start": start, "end": start + 4, "bucket": bucket, "identity_label": label,
                "class_name": label, "scenario_id": 52 if bucket == "known" else 3}
    res = [ev(1, "known", "Ada Lovelace", 0.0), ev(2, "stranger", "Stranger", 10.0), ev(3, "stranger", "Stranger", 20.0)]
    monkeypatch.setattr(data, "search_cached", lambda *a, **k: [dict(r) for r in res])
    at = app.run()
    at.session_state["pending"] = "who is in the video"
    at.session_state["view"] = "Chat"
    at.run()
    t = _text(at)
    assert not at.exception and "Known people" in t and "Strangers" in t and "Ada Lovelace" in t and "Stranger" in t
    assert "CLIP relevance" not in t                         # identity cards: just the name / "Stranger"
    at.toggle(key="strg_chat").set_value(False).run()
    t = _text(at)
    assert "Ada Lovelace" in t and "Strangers" not in t


def test_removed_sources_take_no_part_in_alerts(app):
    from vitasense.ui import store, views_alerts
    at = app.run()
    before = {a["video_id"] for a in views_alerts.visible_alerts()}
    assert "demo_clip.mp4" in before
    store.save("settings", {"hidden": ["demo_clip.mp4"]})
    assert "demo_clip.mp4" not in {a["video_id"] for a in views_alerts.visible_alerts()}
