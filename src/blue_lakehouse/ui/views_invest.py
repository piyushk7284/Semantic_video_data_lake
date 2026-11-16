"""Investigations: saved query threads (persisted)."""
from __future__ import annotations

import time

import streamlit as st

from . import store, views_chat


def render() -> None:
    items = store.load("investigations", [])
    st.markdown(f'<div class="bl-h">Investigations<b>{len(items)}</b></div>', unsafe_allow_html=True)
    if not items:
        st.markdown('<div class="bl-empty">No investigations yet. Ask something on Home and it will be saved here.</div>',
                    unsafe_allow_html=True)
        return
    for inv in items:
        a, b, c, d = st.columns([5, 3, 1, 1], vertical_alignment="center")
        a.markdown(f'**{inv["title"]}**  \n<span class="bl-sub">{time.strftime("%d/%m/%Y %H:%M", time.localtime(inv["updated"]))}'
                   f' · {inv.get("n_results", 0)} results</span>', unsafe_allow_html=True)
        b.markdown(f'<span class="bl-sub">{", ".join(inv.get("sources") or ["all sources"])}</span>', unsafe_allow_html=True)
        if c.button("Open", key=f"io_{inv['id']}"):
            views_chat.open_investigation(inv)
            st.rerun()
        if d.button(":material/delete:", key=f"id_{inv['id']}", help="Delete"):
            store.save("investigations", [x for x in items if x["id"] != inv["id"]])
            st.rerun()
        st.divider()
