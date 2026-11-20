"""A result plays its own cut file (clock starts at 0). The overlay must show the SOURCE window, or same-length results all read '0.0s - 22.5s'."""
import json
import re

import streamlit as st

from vitasense.ui import player


def _params(monkeypatch, **kw):
    seen = {}
    monkeypatch.setattr(st, "iframe", lambda html, height=0: seen.setdefault("html", html), raising=False)
    player.render("clip.mp4", 0.0, 22.5, **kw)
    return json.loads(re.search(r"const P=(\{.*?\});", seen["html"], re.S).group(1)) if "const P=" in seen["html"] else seen["html"]


def test_overlay_window_is_source_time(monkeypatch):
    a = _params(monkeypatch, win=(30.4, 52.9))
    b = _params(monkeypatch, win=(73.6, 96.0))
    assert a["win"] == [30.4, 52.9] and b["win"] == [73.6, 96.0]
    assert a["start"] == b["start"] == 0.0            # the clip clock is untouched: only the label changes


def test_no_win_keeps_old_behaviour(monkeypatch):
    assert _params(monkeypatch)["win"] is None
