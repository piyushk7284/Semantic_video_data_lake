"""Chat view: attached-source player cards + Claude-like conversation with result clips (bbox overlay)."""
from __future__ import annotations

import time
import uuid

import streamlit as st

from . import actions, data, dialogs, feedback_ui, media_server as ms, player, store, theme

PAGE = 6


def _msgs() -> list:
    return st.session_state.setdefault("msgs", [])


def _persist() -> None:
    msgs = _msgs()
    if not msgs:
        return
    iid = st.session_state.setdefault("inv_id", uuid.uuid4().hex[:10])
    first = next((m["text"] for m in msgs if m["role"] == "user" and m.get("text")), "Investigation")
    nres = sum(len(m.get("results", [])) for m in msgs if m["role"] == "assistant")
    store.upsert_investigation({"id": iid, "title": first[:80], "updated": time.time(),
                                "created": st.session_state.setdefault("inv_created", time.time()),
                                "sources": list(actions.attached()), "n_results": nres, "msgs": msgs})


def open_investigation(inv: dict) -> None:
    st.session_state["msgs"] = inv["msgs"]
    st.session_state["inv_id"] = inv["id"]
    st.session_state["inv_created"] = inv.get("created", time.time())
    st.session_state["sel_list"] = list(inv.get("sources", []))
    actions.go("Chat")


def _scope_busy(scope: list) -> list:
    return [(k, j) for k, j in data.busy_jobs() if not scope or k.removeprefix("scan:") in scope]


def _filtered(results: list, c: dict) -> list:
    meta = {s["id"]: s for s in data.scenarios(include_hidden=True)}
    want = data.filter_ids(c["cats"])
    out = []
    for r in results:
        if r["score"] < c["min_conf"]:
            continue
        m = meta.get(r.get("scenario_id"))
        if m and c["env"] != "Any" and m["env"].lower() not in ("both", c["env"].lower()):
            continue
        if want is not None and r.get("scenario_id") not in want:
            continue
        if r.get("bucket") == "stranger" and not c.get("show_strangers", True):
            continue
        if feedback_ui.hidden(r):       # the operator marked this span as not correct for this camera
            continue
        out.append(r)
    return out


def _vdur(video_id: str):
    return next((float(v.get("duration") or 0) for v in data.videos() if v.get("video_id") == video_id), None)


def _clip(ev: dict, jump: bool) -> None:
    s, e = ev.get("play_start"), ev.get("play_end")
    if s is None or e is None:
        s, e = data.svc().display_window(ev["start"], ev["end"], _vdur(ev["video_id"]))
    poster = data.frame_poster(ev["video_path"], (s + e) / 2.0) or ev.get("thumb_path") or ev.get("crop_path")
    tl = ev.get("bbox_timeline") or []
    src, p0, p1 = ms.url_for(ev["video_path"]), s, e
    clip = data.result_clip(ev["video_path"], s, e)
    if clip:   # the result's own file: starts at 0 s, boxes shifted to clip time
        src, p0, p1 = ms.url_for(clip), 0.0, e - s
        tl = [{**x, "start_ts": x["start_ts"] - s, "end_ts": x["end_ts"] - s} for x in tl]
    player.render(src, p0, p1, timeline=tl,
                  bbox=ev.get("bbox"), poster=ms.url_for(poster),
                  label=ev.get("class_name", ""), box_label=ev.get("class_name", ""), height=270, vid=ev["video_id"],
                  jump=jump, poster_t=(p0 + p1) / 2.0, win=(s, e))      # the poster is the frame at the middle of the played window


BUCKETS = (("known", "Known people"), ("stranger", "Strangers"), ("unidentified", "Unidentified"))


def _card(ev: dict, mi: int, jump: bool) -> None:
    key = f"r{mi}_{ev.get('event_id', '')}_{ev['video_id']}_{ev['start']:.1f}"
    if ev.get("bucket"):        # identity result: just the name (known) or "Stranger", under the clip
        _clip(ev, jump)
        st.markdown(f'<div style="margin:4px 0 2px"><b>{ev["identity_label"]}</b><span class="bl-sub" style="margin-left:6px">'
                    f'{ev["video_id"]} · {ev["start"]:.1f}s–{ev["end"]:.1f}s</span></div>', unsafe_allow_html=True)
        return
    chips = theme.chip(f"{ev.get('score_label', 'CLIP relevance')} {ev['score']:.0f}%", "ok") + theme.chip(ev.get("class_name", ""), "brand")
    for b in ev.get("badges", [])[:2]:
        chips += theme.chip(b)
    for o in ev.get("also", [])[:3]:
        chips += theme.chip(o)
    _clip(ev, jump)
    st.markdown(f'<div style="margin:4px 0 2px">{chips}<span class="bl-sub" style="margin-left:4px">'
                f'{ev["video_id"]} · {ev["start"]:.1f}s–{ev["end"]:.1f}s</span></div>', unsafe_allow_html=True)
    feedback_ui.buttons(ev, key, fragment=True)


def _bucketed(hits: list, n: int, mi: int, jump: bool) -> None:
    shown = 0
    for b, title in BUCKETS:
        items = [h for h in hits if h.get("bucket") == b]
        if not items or shown >= n:
            continue
        take = items[:n - shown]
        st.markdown(f'<div class="bl-h">{title}<b>{len(items)}</b></div>', unsafe_allow_html=True)
        for row in range(0, len(take), 2):
            cols = st.columns(2)
            for col, ev in zip(cols, take[row:row + 2]):
                with col:
                    _card(ev, mi, jump)
        shown += len(take)


def _search(query: str, scope: list) -> list:
    data.ensure_scans(query, scope)      # 'gun' on a source never scanned for weapons queues that scan (progress chip shows it)
    one = scope[0] if len(scope) == 1 else None
    res = data.search_cached(query, one, data.table_version() + data.driver_events_ver(),
                             float(actions.cfg().get("min_dur", 1.0)), data.source_pack(one))
    gone = data.hidden_names()
    return [r for r in res if r["video_id"] in scope and r["video_id"] not in gone] if len(scope) > 1 else [r for r in res if r["video_id"] not in gone]


def results_block(mi: int) -> None:
    """Fragment. While attached sources are still indexing it re-runs the same query as new chunks land."""
    m = _msgs()[mi]
    busy = _scope_busy(m["scope"])
    ver = data.table_version()
    if mi == len(_msgs()) - 1 and busy and ver != m.get("ver"):
        m["results"], m["ver"] = _search(m["query"], m["scope"]), ver
    c = actions.cfg()
    hits = _filtered(m["results"], c)
    n = st.session_state.get(f"n_{mi}", PAGE)
    if busy and mi == len(_msgs()) - 1:
        frac = min(j["frac"] for _, j in busy)
        st.info(f"Searching the first {frac * 100:.0f}% of the video — results will refresh as indexing continues.")
    elif m.get("was_busy") and mi == len(_msgs()) - 1:
        m["was_busy"] = False
        _persist()
        st.rerun()
    m["was_busy"] = bool(busy)
    st.caption(f"{len(hits)} of {len(m['results'])} results at or above {c['min_conf']:.0f}% confidence")
    if not hits:
        msg = ("No matches yet; checking again as indexing continues." if busy and not m["results"]
               else "Nothing above the confidence threshold. Lower it in Filters.")
        st.markdown(f'<div class="bl-empty">{msg}</div>', unsafe_allow_html=True)
    jump = False  # one video at a time: results play their own clip, never the full source
    if any(h.get("bucket") for h in hits):      # identity results: Known people / Strangers (/ Unidentified) buckets
        _bucketed(hits, n, mi, jump)
    else:
        for row in range(0, min(n, len(hits)), 2):
            cols = st.columns(2)
            for col, ev in zip(cols, hits[row:min(row + 2, n)]):
                with col:
                    _card(ev, mi, jump)
    if len(hits) > n:
        st.button(f"Show more ({len(hits) - n})", key=f"more_{mi}", on_click=st.session_state.update,
                  kwargs={f"n_{mi}": n + PAGE})


def source_cards(searching: bool = False) -> None:
    """Attached source player(s): poster first, native controls, created immediately; results jump-seek it."""
    sel = actions.attached()
    srcs = {s["name"]: s for s in data.sources(probe=False)}
    sel = [s for s in sel if s in srcs]
    if not sel:
        return
    if (searching or any(m["role"] == "assistant" for m in _msgs())) and not st.toggle(
            "Show full source video", value=False, key="show_src",
            help="Hidden once you have results, so only the result clip you play is on screen."):
        return
    cur = sel[0] if len(sel) == 1 else st.pills("Viewing", sel, default=sel[0], label_visibility="collapsed", key="viewing") or sel[0]
    s = srcs[cur]
    player.render(ms.url_for(s["path"]), 0, 0, poster=ms.url_for(s.get("thumb")), label=cur, vid=cur, full=True,
                  eager=True, height=340)


def _progress_chip() -> None:
    sel = actions.attached()
    busy = [(k, j) for k, j in data.busy_jobs() if not sel or k in sel]
    for k, j in busy:
        txt = f"Queued {k}" if j["status"] == "queued" else f"Indexing {k} · {j['frac'] * 100:.0f}%"
        st.markdown(f'<span class="bl-pill">{txt}</span>', unsafe_allow_html=True)
    if st.session_state.get("_chip_busy") and not busy:
        st.session_state["_chip_busy"] = False
        st.rerun()
    st.session_state["_chip_busy"] = bool(busy)


def render() -> None:
    msgs = _msgs()
    prompt = st.chat_input("Ask about your videos…", accept_file="multiple", file_type=data.VIDEO_EXT, key="chat_in")
    query = st.session_state.pop("pending", None)
    if prompt:
        if prompt.files:
            actions.register_upload(prompt.files)
            msgs = _msgs()  # register_upload started a fresh thread; don't keep rendering the old list
        query = (prompt.text or "").strip() or query
    top = st.columns([6, 1.3, 1.3])
    title = top[0].empty()
    with top[1]:
        from .views_home import filters_popover
        filters_popover("chat")
    if top[2].button("New search", key="newq"):
        actions.new_thread()
        actions.go("Home")
        st.rerun()
    source_cards(bool(query))
    if query:
        msgs.append({"role": "user", "text": query})
        st.session_state["last_q"] = query
        scope = list(actions.attached())
        t0 = time.time()
        with st.spinner("Searching…"):
            res = _search(query, scope)
        msgs.append({"role": "assistant", "query": query, "scope": scope, "results": res, "dt": time.time() - t0,
                     "ver": data.table_version()})
        _persist()
    title.markdown(f'**{next((m["text"] for m in msgs if m["role"] == "user"), "New investigation")}**')
    if not msgs:
        st.markdown('<div class="bl-empty">Ask about anything in your videos, e.g. <i>person falling</i>, '
                    '<i>fire or smoke</i>. Attach a video with the + button.</div>', unsafe_allow_html=True)
    for i, m in enumerate(msgs):
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["text"])
            else:
                where = ", ".join(m["scope"]) if m["scope"] else "all sources"
                st.markdown(f"Found **{len(m['results'])}** candidate moments in {where} for “{m['query']}” in {m['dt']:.1f}s.")
                busy = i == len(msgs) - 1 and _scope_busy(m["scope"])
                st.fragment(results_block, run_every=3 if busy else None)(i)
    busy_any = [k for k, j in data.busy_jobs()]
    st.fragment(_progress_chip, run_every=2 if busy_any else None)()
