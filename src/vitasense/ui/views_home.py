"""Home: overview strip, search box (+, saved prompts, sources, filters), suggestions, shortcuts."""
from __future__ import annotations

import streamlit as st

from . import actions, data, dialogs, store, views_alerts

CURATED = ["person entering through door at night", "fire or smoke", "person falling", "vehicle in parking lot",
           "forklift near a worker"]


def filters_popover(key: str) -> None:
    c = actions.cfg()
    with st.popover(":material/tune: Filters"):
        c["min_conf"] = st.slider("Minimum confidence (%)", 0, 100, int(c["min_conf"]), 1, key=f"conf_{key}")
        c["min_dur"] = st.slider("Minimum clip length (s)", 0.0, 5.0, float(c.get("min_dur", 1.0)), 0.5, key=f"dur_{key}")
        c["env"] = st.segmented_control("Environment", ["Any", "Indoor", "Outdoor"], default=c["env"],
                                        key=f"env_{key}") or "Any"
        cats = list(data.scenario_filters())
        c["cats"] = st.pills("Scenario", cats, selection_mode="multi", default=[x for x in c["cats"] if x in cats],
                             key=f"cats_{key}") or []
        c["show_strangers"] = st.toggle("Show strangers", value=bool(c.get("show_strangers", True)), key=f"strg_{key}",
                                        help="Include people who match nobody in the known-people gallery (search results and alerts).")


def suggestions() -> list:
    names = [s["name"] for s in data.scenarios() if s["status"] == "implemented"][:2]
    return CURATED + [n.lower() for n in names]


def _stats() -> None:
    w, busy = data.warm(), data.busy_jobs()
    srcs = data.sources(probe=False)
    vids = [v for v in data.videos() if v["video_id"] in {s["name"] for s in srcs}]
    a, b, c = st.columns(3)
    ready = w["ready"]
    a.markdown(f'<div class="bl-stat"><small>Sources indexed</small><b>{sum(s["status"] == "indexed" for s in srcs) if ready else "…"}</b>'
               f'<span>{len(busy)} sources ingesting</span></div>', unsafe_allow_html=True)
    b.markdown(f'<div class="bl-stat"><small>Events indexed</small><b>{sum(v["n_events"] for v in vids) if ready else "…"}</b>'
               f'<span>tracklets in the lake</span></div>', unsafe_allow_html=True)
    c.markdown(f'<div class="bl-stat"><small>Active alerts</small><b>{len(views_alerts.visible_alerts())}</b>'
               f'<span>verified, enabled rules</span></div>', unsafe_allow_html=True)
    if st.session_state.get("_stats_busy") and not busy and ready:
        st.session_state["_stats_busy"] = False
        st.rerun()
    st.session_state["_stats_busy"] = bool(busy) or not ready


def render() -> None:
    mid = st.columns([1, 4, 1])[1]
    with mid:
        w = data.warm()
        vids = data.videos()
        busy = data.busy_jobs()
        st.markdown('<div class="bl-ov">Overview</div>', unsafe_allow_html=True)
        st.fragment(_stats, run_every=None if data.warm()["ready"] and not data.busy_jobs() else 1.5)()
        st.markdown('<div class="bl-hero">What are you looking for?</div>', unsafe_allow_html=True)
        with st.container(key="searchbox"):
            q = st.chat_input("Search across your video sources…", key="home_q")
            c1, c2, c3, c4, _ = st.columns([0.5, 2.0, 1.5, 1.4, 2])
            if c1.button(":material/add:", help="Upload a video from your computer", key="home_plus"):
                dialogs.upload_dialog()
            with c2.popover(":material/bookmark: Saved prompts"):
                prompts = store.load("prompts", [])
                for i, p in enumerate(prompts):
                    r1, r2 = st.columns([6, 1])
                    if r1.button(p, key=f"sp_{i}", use_container_width=True):
                        actions.ask(p)
                    if r2.button(":material/close:", key=f"spd_{i}"):
                        store.save("prompts", [x for j, x in enumerate(prompts) if j != i])
                        st.rerun()
                if not prompts:
                    st.caption("No saved prompts yet.")
                new = st.text_input("Save a prompt", value=st.session_state.get("last_q", ""), key="sp_new")
                if st.button("Save", key="sp_save") and new.strip() and new.strip() not in prompts:
                    store.save("prompts", prompts + [new.strip()])
                    st.rerun()
            with c3.popover(":material/videocam: Sources"):
                opts = [s["name"] for s in data.sources(probe=False) if s["status"] in ("indexed", "ingesting", "queued")]
                cur = [x for x in actions.attached() if x in opts]
                # key derived from the selection so programmatic attaches (uploads) are not shadowed by stale widget state
                actions.attached()[:] = st.multiselect("Run on", opts, default=cur, placeholder="All sources",
                                                       key="hs_" + "|".join(cur))
            with c4:
                filters_popover("home")
        st.markdown('<div class="bl-ov" style="font-size:13px;color:#94a3b8">Suggested queries</div>', unsafe_allow_html=True)
        sg = suggestions()
        for r, chunk in enumerate((sg[:3], sg[3:])):
            pick = st.pills(f"Suggested {r}", chunk, selection_mode="single", label_visibility="collapsed", key=f"sg_{r}")
            if pick:
                actions.ask(pick)
        st.write("")
        s1, s2, s3 = st.columns(3)
        if s1.button(":material/add: Connect new source", use_container_width=True, key="sc1"):
            dialogs.upload_dialog()
        if s2.button(":material/tune: Choose scenarios", use_container_width=True, key="sc2"):
            actions.go("Sources")
            st.rerun()
        if s3.button(":material/search_insights: Open investigations", use_container_width=True, key="sc3"):
            actions.go("Investigations")
            st.rerun()
    if q:
        actions.ask(q)
