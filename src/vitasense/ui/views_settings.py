"""Settings: defaults, caches, about."""
from __future__ import annotations

import streamlit as st

from . import actions, data, store


def render() -> None:
    c = actions.cfg()
    mid = st.columns([1, 3, 1])[1]
    with mid:
        st.markdown('<div class="bl-h">Settings</div>', unsafe_allow_html=True)
        c["min_conf"] = st.slider("Default confidence (%)", 0, 100, int(c["min_conf"]), 1, key="set_conf")
        c["min_dur"] = st.slider("Minimum clip length in search (s)", 0.0, 5.0, float(c.get("min_dur", 1.0)), 0.5, key="set_mindur")
        st.caption("Accuracy mode: not available in this build (the lake service exposes no accuracy parameter).")
        if st.button("Save defaults", type="primary", key="set_save"):
            actions.save_cfg()
            st.toast("Saved")
        if st.button("Clear caches", key="set_clear"):
            st.cache_data.clear()
            st.toast("Search and alert caches cleared")
        st.markdown('<div class="bl-h">About</div>', unsafe_allow_html=True)
        st.markdown(f"**VitaSense** v{data.VERSION} · state in `{store.state_dir()}`")
