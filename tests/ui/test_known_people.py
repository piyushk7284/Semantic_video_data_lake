import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

MAIN = str(Path(__file__).resolve().parents[2] / "src/blue_lakehouse/ui/main.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    import streamlit as st
    from blue_lakehouse.lake import service
    from blue_lakehouse.ui import data
    demo = tmp_path / "demo"
    demo.mkdir()
    (demo / "demo_clip.mp4").write_bytes(b"x")
    (demo / "videos.txt").write_text("demo_sources/demo_clip.mp4\t11\n")
    monkeypatch.setenv("BLUE_LAKE_DB", str(tmp_path))
    monkeypatch.setenv("BLUE_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("BLUE_GALLERY_DIR", str(tmp_path / "galleries"))
    monkeypatch.setattr(data, "DEMO_DIR", demo)
    monkeypatch.setattr(data, "UPLOAD_DIR", tmp_path / "up")
    data.JOBS.clear()
    monkeypatch.setattr(service, "list_videos", lambda: [{"video_id": "demo_clip.mp4", "video_path": str(demo / "demo_clip.mp4"),
                                                          "duration": 5.0, "n_events": 2, "classes": [], "thumb_path": ""}])
    monkeypatch.setattr(service, "search", lambda *a, **k: [])
    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(MAIN, default_timeout=20)
    at.tmp = tmp_path
    return at


def _ready():
    import time
    from blue_lakehouse.ui import data
    for _ in range(100):
        if data.warm()["ready"]:
            return
        time.sleep(0.05)


def _text(at):
    return " ".join(m.value for m in at.markdown)


def test_sources_menu_has_known_people_and_no_badge_without_gallery(app):
    at = app.run()
    at.session_state["view"] = "Sources"
    at.run()
    assert not at.exception
    assert "Known people:" not in _text(at)


def test_badge_when_gallery_linked_and_stranger_results_panel(app, monkeypatch):
    from blue_lakehouse.lake import gallery as G
    from blue_lakehouse.scenarios import stranger_check as SC
    img = np.full((96, 96, 3), 120, np.uint8)

    class Eng:
        name = "fake"
        def detect(self, i, max_side=960): return []
    G.create_gallery("Household")
    G.add_photo("Household", "Alex", img, engine=Eng())          # no face: stored, flagged
    G.link_source("demo_clip.mp4", "Household")
    SC._atomic(SC.runs_path("demo_clip.mp4"), {"video_id": "demo_clip.mp4", "gallery": "Household", "n_tracks": 2, "n_stranger": 1,
                                               "n_known": 0, "n_unresolved": 1, "registry_status": "candidate", "tracks": [
        {"track_id": 1, "label": "stranger"}], "alerts": [{"alert_id": "a", "start": 3.0, "end": 5.0, "confidence": 0.8, "bbox": [0, 0, 1, 1],
        "evidence_paths": [], "identity": {"best_face": 0.04, "n_good": 3, "n_frames": 5}, "vlm_reason": "stranger: 3 quality faces"}]})
    at = app.run()
    _ready()
    at.session_state["view"] = "Sources"
    at.run()
    assert not at.exception and "Known people: 1" in _text(at)
    at.session_state["view"] = "Alerts"
    at.run()
    assert not at.exception
    assert any("Stranger check results (1 stranger tracks)" in e.label for e in at.expander)


def _dialog_app(tmp_path, body):
    p = tmp_path / "dlg.py"
    p.write_text("from blue_lakehouse.ui import dialogs\n" + body)
    return AppTest.from_file(str(p), default_timeout=20)


def test_dialog_without_gallery_prompts_and_with_gallery_lists_people(app):
    from blue_lakehouse.lake import gallery as G
    body = 'dialogs.known_people_dialog({"name": "cam.mp4", "path": "/nonexistent/cam.mp4"})\n'
    at = _dialog_app(app.tmp, body).run()
    assert not at.exception
    assert "Add known people to enable stranger alerts" in _text(at)
    G.create_gallery("Warehouse staff")
    G.link_source("cam.mp4", "Warehouse staff")
    G.add_photo("Warehouse staff", "Sam", np.full((96, 96, 3), 90, np.uint8), engine=type("E", (), {"name": "f", "detect": lambda s, i, max_side=960: []})())
    at = _dialog_app(app.tmp, body).run()
    assert not at.exception
    t = _text(at)
    assert "Warehouse staff" in t and "Sam" in t and "no face detected" in t
    labels = [b.label for b in at.button]
    assert "Run stranger check" in labels and "Enrol photos" in labels
    assert [b for b in at.button if b.label == "Run stranger check"][0].disabled is False


def test_rules_dialog_offers_stranger_option_only_with_people(app):
    from blue_lakehouse.lake import gallery as G
    at = _dialog_app(app.tmp, "dialogs.rules_dialog()\n").run()
    cb = [c for c in at.checkbox if c.key == "rule_3"][0]
    assert cb.disabled and "add known people" in cb.label.lower()
    G.create_gallery("H")
    G.add_photo("H", "A", np.full((96, 96, 3), 90, np.uint8), engine=type("E", (), {"name": "f", "detect": lambda s, i, max_side=960: []})())
    at = _dialog_app(app.tmp, "dialogs.rules_dialog()\n").run()
    assert not [c for c in at.checkbox if c.key == "rule_3"][0].disabled
