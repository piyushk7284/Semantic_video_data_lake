"""Sources: toolbar (filters / sort / group / grid-list / multi-select / + New source) and source cards."""
from __future__ import annotations

import time

import streamlit as st

from . import actions, data, dialogs, media_server as ms, theme

BADGE = {"indexed": ("Indexed", "ok"), "ingesting": ("Ingesting", "brand"), "queued": ("Queued", "brand"),
         "failed": ("Failed", "warn"), "not_indexed": ("Not indexed", ""), "unavailable": ("Unavailable", "warn")}
PAGE = 12


def _dur(sec: float) -> str:
    sec = int(sec or 0)
    return f"{sec // 3600}h {sec % 3600 // 60}m" if sec >= 3600 else f"{sec // 60}m {sec % 60:02d}s"


def _menu(s: dict) -> None:
    up = s["origin"] == "upload"
    with st.popover(":material/more_horiz:", use_container_width=True):
        if st.button("Use in chat", key=f"m_use_{s['name']}", use_container_width=True, disabled=s["status"] == "unavailable"):
            actions.use_in_chat([s["name"]])
            actions.go("Chat")
            st.rerun()
        if st.button("Open", key=f"m_open_{s['name']}", use_container_width=True, disabled=s["status"] == "unavailable"):
            dialogs.open_source(s)
        if st.button("Known people", key=f"m_kp_{s['name']}", use_container_width=True, disabled=s["status"] == "unavailable"):
            dialogs.known_people_dialog(s)
        if st.button("Scenarios", key=f"m_sc_{s['name']}", use_container_width=True, disabled=s["status"] == "unavailable"):
            dialogs.scenarios_dialog(s)
        from vitasense.scenarios import feedback as FB
        fb = FB.counts(s["name"])
        if fb["neg"] or fb["pos"]:
            st.caption(f"Operator feedback: {fb['neg']} not correct, {fb['pos']} correct")
            if st.button("Clear feedback", key=f"m_fbc_{s['name']}", use_container_width=True):
                FB.clear(s["name"])
                st.rerun()
        if up and s["status"] == "failed" and st.button("Re-ingest", key=f"m_ing_{s['name']}", use_container_width=True):
            data.start_ingest(s["path"])
            st.rerun(scope="fragment")
        if up and st.button("Remove from list", key=f"m_rm_{s['name']}", use_container_width=True):
            from . import store
            st_ = store.load("settings", {})
            st_["hidden"] = st_.get("hidden", []) + [s["name"]]
            store.save("settings", st_)
            st.rerun()


def _card(s: dict, multi: bool, selected: set) -> None:
    label, kind = BADGE[s["status"]]
    if s["status"] == "ingesting":
        label += f" {s['frac'] * 100:.0f}%"
    scan = s.get("scan")
    scanning = bool(scan and scan["status"] in ("queued", "running"))
    if scanning:
        label, kind = f"{data.SCAN_STATUS} {scan['frac'] * 100:.0f}%", "brand"
    chips = theme.chip(label, kind) + (theme.chip("Uploaded", "brand") if s["origin"] == "upload" else "")
    chips += theme.chip(s["env"]) if s.get("env") else ""
    sel = data.selected_scenarios(s["name"])
    if sel is not None:
        chips += theme.chip(f"Scenarios: {len(sel)}", "ok" if sel else "")
    from vitasense.scenarios import feedback as FB
    fb = FB.counts(s["name"])
    chips += theme.chip(f"Feedback: {fb['neg']} rejected / {fb['pos']} confirmed", "") if fb["neg"] or fb["pos"] else ""
    nk = data.n_known(s["name"])
    chips += theme.chip(f"Known people: {nk}", "ok") if nk else ""
    sj = data.stranger_job(s["name"])
    if sj and sj["status"] in ("queued", "running"):
        chips += theme.chip("Stranger check…", "brand")
    meta = (f"📅 {time.strftime('%d/%m/%Y, %H:%M', time.localtime(s['date']))}<br>⏱ {_dur(s.get('duration', 0))}"
            + (f" · {s['n_events']} events" if s.get("n_events") else ""))
    if s.get("error"):
        meta += f"<br>{s['error'][:80]}"
    st.markdown(theme.card(ms.url_for(s.get("thumb")), s.get("title") or s["name"], chips, meta=meta,
                           frac=(scan["frac"] if scanning else s["frac"] if s["status"] in ("ingesting", "queued") else None)), unsafe_allow_html=True)
    a, b = st.columns([3, 1])
    if multi:
        if a.checkbox("Select", key=f"chk_{s['name']}", value=s["name"] in selected):
            selected.add(s["name"])
        else:
            selected.discard(s["name"])
    elif s["status"] in ("indexed", "ingesting"):
        if a.button("Use in chat", key=f"use_{s['name']}", use_container_width=True):
            actions.use_in_chat([s["name"]])
            actions.go("Chat")
            st.rerun()
    elif s["status"] == "not_indexed" and s["origin"] == "upload":
        if a.button("Ingest", key=f"ing_{s['name']}", use_container_width=True):  # uploads only (normally auto-started)
            data.start_ingest(s["path"])
            st.rerun(scope="fragment")
    with b:
        _menu(s)


def render() -> None:
    ui = st.session_state.setdefault("srcs_ui", {"sort": "Name", "group": "None", "layout": "Grid", "multi": False,
                                                 "status": [], "sel": set(), "n": PAGE})
    st.write("")
    c = st.columns([1.1, 1.2, 1.3, 1.2, 1.3, 1.4])
    with c[0].popover(":material/filter_list: Filters"):
        opts = list(data.scenario_filters())
        ui["scen"] = st.pills("Scenario", opts, selection_mode="multi", default=[x for x in ui.get("scen", []) if x in opts],
                              key="f_scen") or []
    with c[1].popover(":material/sort: Sort by"):
        ui["sort"] = st.radio("Sort by", ["Name", "Date", "Duration"], index=["Name", "Date", "Duration"].index(ui["sort"]),
                              label_visibility="collapsed", key="f_sort")
    with c[2].popover(":material/workspaces: Group by"):
        ui["group"] = st.radio("Group by", ["None", "Indoor / outdoor", "Status"],
                               index=["None", "Indoor / outdoor", "Status"].index(ui["group"]), label_visibility="collapsed", key="f_group")
    ui["layout"] = c[3].segmented_control("Layout", ["Grid", "List"], default=ui["layout"], label_visibility="collapsed",
                                          key="f_layout") or "Grid"
    ui["multi"] = c[4].toggle("Multi-select", value=ui["multi"], key="f_multi")
    if c[5].button(":material/add: New source", key="src_new", type="primary", use_container_width=True):
        dialogs.upload_dialog()
    if ui["multi"]:
        sel = ui["sel"]
        if st.button(f"Use selected in chat ({len(sel)})", disabled=not sel, key="use_sel"):
            actions.use_in_chat(sorted(sel))
            actions.go("Chat")
            st.rerun()
    st.fragment(_grid, run_every=2 if data.busy_jobs() else None)(ui)


def _grid(ui: dict) -> None:
    if not data.warm()["ready"]:
        st.markdown('<div class="bl-empty">Loading lake…</div>', unsafe_allow_html=True)
        st.fragment(_wait_ready, run_every=1)()
        return
    items = data.sources()
    want = data.filter_ids(ui.get("scen"))
    if want is not None:   # sources configured for a chosen scenario; a never-configured source can run any of them
        items = [s for s in items if (data.selected_scenarios(s["name"]) is None) or (data.selected_scenarios(s["name"]) & want)]
    key = {"Name": lambda s: s["name"].lower(), "Date": lambda s: -s["date"], "Duration": lambda s: -(s.get("duration") or 0)}
    items.sort(key=key[ui["sort"]])
    if not items:
        st.markdown('<div class="bl-empty">No sources match. Use “+ New source” to upload a video.</div>', unsafe_allow_html=True)
        return
    busy_now = bool(data.busy_jobs())
    if st.session_state.get("_src_busy") and not busy_now:
        st.session_state["_src_busy"] = False
        st.rerun()
    st.session_state["_src_busy"] = busy_now
    groups: dict = {"": items}
    if ui["group"] == "Indoor / outdoor":
        groups = {}
        for s in items:
            groups.setdefault((s.get("env") or "unspecified").title(), []).append(s)
    elif ui["group"] == "Status":
        groups = {}
        for s in items:
            groups.setdefault(BADGE[s["status"]][0], []).append(s)
    ncols = 4 if ui["layout"] == "Grid" else 1
    shown = 0
    for g, its in groups.items():
        if g:
            st.markdown(f'<div class="bl-h">{g}<b>{len(its)}</b></div>', unsafe_allow_html=True)
        for row in range(0, len(its), ncols):
            if shown >= ui["n"]:
                break
            for col, s in zip(st.columns(ncols), its[row:row + ncols]):
                with col:
                    _card(s, ui["multi"], ui["sel"])
                shown += 1
    if shown < len(items) and st.button(f"Show more ({len(items) - shown})", key="src_more"):
        ui["n"] += PAGE
        st.rerun(scope="fragment")


def _wait_ready() -> None:
    if data.warm()["ready"]:
        st.rerun()
