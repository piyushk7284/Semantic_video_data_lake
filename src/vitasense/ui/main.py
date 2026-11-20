"""Streamlit entry: VitaSense top bar (Home / Alerts / Investigations / Sources / Settings) + the active view only."""
from __future__ import annotations

import os

import streamlit as st

st.set_page_config(page_title="VitaSense", page_icon="●", layout="wide", initial_sidebar_state="collapsed")

from vitasense.ui import (actions, data, theme, views_alerts, views_chat, views_home,  # noqa: E402
                               views_invest, views_settings, views_sources)

NAV = {"Home": ":material/home: Home", "Alerts": ":material/notifications: Alerts",
       "Investigations": ":material/manage_search: Investigations", "Sources": ":material/videocam: Sources",
       "Settings": ":material/settings: Settings"}
VIEWS = {"Home": views_home.render, "Alerts": views_alerts.render, "Investigations": views_invest.render,
         "Sources": views_sources.render, "Settings": views_settings.render, "Chat": views_chat.render}


def _on_nav(key: str) -> None:
    st.session_state["view"] = st.session_state.get(key) or st.session_state.get("view", "Home")


def _warming() -> None:
    if data.warm()["ready"]:
        st.rerun()
    st.markdown('<span class="bl-pill">Warming up… loading lake and search model (first query is faster once this clears)</span>',
                unsafe_allow_html=True)


def main() -> None:
    if os.environ.get("VITASENSE_UI_DEBUG"):
        print("UI_RUN", flush=True)
    theme.inject()
    data.warm()  # background lake load; non-blocking
    data.autostart_primary()  # silently index not-yet-indexed videos in the sources dir (once the lake is ready)
    st.session_state.setdefault("view", "Home")
    brand, nav, av = st.columns([2.3, 7, 0.7], vertical_alignment="center")
    brand.markdown('<div class="bl-brand"><i></i>VitaSense</div>', unsafe_allow_html=True)
    with nav:
        view = st.session_state["view"]
        with st.container(key="navwrap"):  # per-view key so "Chat" (not in the nav) can show no selection
            st.segmented_control("Navigate", list(NAV), format_func=NAV.get, key=f"nav_{view}", label_visibility="collapsed",
                                 default=view if view in NAV else None, required=view in NAV, on_change=_on_nav,
                                 args=(f"nav_{view}",))
    av.markdown('<div class="bl-avatar">U</div>', unsafe_allow_html=True)
    if not data.warm()["ready"]:
        st.fragment(_warming, run_every=1)()
    VIEWS.get(st.session_state["view"], views_home.render)()


main()
