import json
import threading
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

MAIN = str(Path(__file__).resolve().parents[2] / "src/blue_lakehouse/ui/main.py")


def _ev(i, score):
    return {"event_id": f"e{i}", "video_id": "demo_clip.mp4", "video_path": "a.mp4", "start": 1.0, "end": 3.0, "score": score,
            "class_name": "person", "badges": [], "bbox": [0.1, 0.1, 0.5, 0.5], "bbox_timeline": [],
            "crop_path": "", "thumb_path": "", "verification": None, "scenario_id": None}


@pytest.fixture
def app(tmp_path, monkeypatch):
    import streamlit as st
    from blue_lakehouse.lake import service
    from blue_lakehouse.ui import data
    alerts = [{"alert_id": "x1", "scenario_id": 11, "scenario_name": "Fire", "category": "Safety", "env": "site",
               "status": "proxy", "video_id": "demo_clip.mp4", "video_path": "a.mp4", "start": 1, "end": 3, "confidence": 0.9,
               "vlm_reason": "flames visible", "vlm_model": "m", "bbox": [0.1, 0.1, 0.5, 0.5], "evidence_paths": [], "sheet_path": ""},
              {"alert_id": "x2", "scenario_id": 4, "scenario_name": "Fall", "category": "Safety", "env": "site",
               "status": "implemented", "video_id": "missing.mp4", "video_path": "a.mp4", "start": 5, "end": 6, "confidence": 0.3,
               "vlm_reason": "", "vlm_model": "m", "bbox": None, "evidence_paths": [], "sheet_path": ""}]
    (tmp_path / "alerts.json").write_text(json.dumps(alerts))
    demo, up = tmp_path / "demo", tmp_path / "up"
    demo.mkdir()
    (demo / "demo_clip.mp4").write_bytes(b"not a real video")
    (demo / "videos.txt").write_text("demo_sources/demo_clip.mp4\t11,14\ndemo_sources/missing.mp4\t11\n")
    (demo / "sources.json").write_text(json.dumps({"sources": [{"file": "demo_clip.mp4", "title": "Nice Clip Title"}]}))
    monkeypatch.setenv("BLUE_LAKE_DB", str(tmp_path))
    monkeypatch.setenv("BLUE_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(data, "DEMO_DIR", demo)
    monkeypatch.setattr(data, "UPLOAD_DIR", up)
    data.JOBS.clear()
    calls = []
    monkeypatch.setattr(service, "list_videos", lambda: [{"video_id": "a.mp4", "video_path": "a.mp4", "duration": 10.0,
                                                          "n_events": 3, "classes": ["person"], "thumb_path": ""},
                                                         {"video_id": "demo_clip.mp4", "video_path": str(demo / "demo_clip.mp4"),
                                                          "duration": 5.0, "n_events": 2, "classes": [], "thumb_path": ""}])
    monkeypatch.setattr(service, "search", lambda q, video_id=None, min_rel=0, limit=12, verify=False:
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


def test_alerts_filter_and_rules(app):
    at = app.run()
    at.session_state["view"] = "Alerts"
    at.run()
    t = _text(at)
    assert "Fire" in t and "indirect cue" in t and "Fall" not in t  # 30% < default 50
    at.slider(key="conf_alerts").set_value(20).run()  # the Filters slider
    assert "Fall" in _text(at)
    (app.tmp / "state").mkdir(exist_ok=True)
    (app.tmp / "state" / "rules.json").write_text(json.dumps({"enabled": [4]}))  # only scenario 4 monitored
    at.run()
    t = _text(at)
    assert "Fall" in t and "Fire" not in t


def test_sources_curated_only(app):
    from blue_lakehouse.ui import data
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
    from blue_lakehouse.ui import store
    at = app.run()
    at.session_state["pending"] = "person walking"
    at.session_state["view"] = "Chat"
    at.run()
    assert not at.exception and at.calls.count("person walking") == 1
    cards = lambda: sum(b.label == "Verify with VLM" for b in at.button)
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
    from blue_lakehouse.lake import service
    from blue_lakehouse.ui import data
    app.run()
    gate, started = threading.Event(), []
    monkeypatch.setattr(service, "ingest", lambda p, progress_cb=None: (started.append(p), gate.wait(5), None)[2])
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
