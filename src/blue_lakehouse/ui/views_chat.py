"""Chat view: attached-source player cards + Claude-like conversation with result clips (bbox overlay)."""
from __future__ import annotations

import time
import uuid

import streamlit as st

from . import actions, data, dialogs, media_server as ms, player, store, theme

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
    return [(k, j) for k, j in data.busy_jobs() if not scope or k in scope]


def _filtered(results: list, c: dict) -> list:
    meta = {s["id"]: s for s in data.scenarios(include_hidden=True)}
    out = []
    for r in results:
        if r["score"] < c["min_conf"]:
            continue
        m = meta.get(r.get("scenario_id"))
        if m and ((c["env"] != "Any" and m["env"].lower() != c["env"].lower()) or (c["cats"] and m["category"] not in c["cats"])):
            continue
        out.append(r)
    return out


def _clip(ev: dict, jump: bool) -> None:
    s, e = float(ev["start"]), float(ev["end"])
    player.render(ms.url_for(ev["video_path"]), max(s - 0.3, 0), e + 0.3, timeline=ev.get("bbox_timeline") or [],
                  bbox=ev.get("bbox"), poster=ms.url_for(ev.get("thumb_path") or ev.get("crop_path")),
                  label=ev.get("class_name", ""), box_label=ev.get("class_name", ""), height=270, vid=ev["video_id"],
                  jump=jump)


def _search(query: str, scope: list) -> list:
    res = data.search_cached(query, scope[0] if len(scope) == 1 else None, data.table_version())
    return [r for r in res if r["video_id"] in scope] if len(scope) > 1 else res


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
    jump = bool(actions.attached())
    for row in range(0, min(n, len(hits)), 2):
        cols = st.columns(2)
        for col, ev in zip(cols, hits[row:min(row + 2, n)]):
            with col:
                chips = theme.chip(f"{ev['score']:.0f}%", "ok") + theme.chip(ev.get("class_name", ""), "brand")
                for b in ev.get("badges", [])[:2]:
                    chips += theme.chip(b)
                _clip(ev, jump)
                st.markdown(f'<div style="margin:4px 0 2px">{chips}<span class="bl-sub" style="margin-left:4px">'
                            f'{ev["video_id"]} · {ev["start"]:.1f}s–{ev["end"]:.1f}s</span></div>', unsafe_allow_html=True)
                ver_r = st.session_state.get("ver", {}).get(ev["event_id"]) or ev.get("verification")
                if ver_r and "error" not in ver_r:
                    ok = ver_r.get("is_match")
                    st.markdown(theme.chip("VLM: match" if ok else "VLM: no match", "ok" if ok else "warn") +
                                f'<span class="bl-sub"> {ver_r.get("verdict", "")[:140]}</span>', unsafe_allow_html=True)
                elif st.button("Verify with VLM", key=f"v_{mi}_{ev['event_id']}"):
                    with st.spinner("Verifying…"):
                        try:
                            r = data.svc().verify_event(ev["event_id"])
                        except Exception as e:
                            r = {"error": str(e)}
                    st.session_state.setdefault("ver", {})[ev["event_id"]] = r
                    st.rerun(scope="fragment")
    if len(hits) > n:
        st.button(f"Show more ({len(hits) - n})", key=f"more_{mi}", on_click=st.session_state.update,
                  kwargs={f"n_{mi}": n + PAGE})


def source_cards() -> None:
    """Attached source player(s): poster first, native controls, created immediately; results jump-seek it."""
    sel = actions.attached()
    srcs = {s["name"]: s for s in data.sources(probe=False)}
    sel = [s for s in sel if s in srcs]
    if not sel:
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
    source_cards()
    if query:
        msgs.append({"role": "user", "text": query})
        st.session_state["last_q"] = query
        scope = list(actions.attached())
        t0 = time.time()
        with st.spinner("Searching…"):
            res = _search(query, scope)
        if actions.cfg()["vlm_auto"] and res:  # Settings: verify the top result automatically (slow, opt-in)
            with st.spinner("Verifying top result with the VLM…"):
                try:
                    st.session_state.setdefault("ver", {})[res[0]["event_id"]] = data.svc().verify_event(res[0]["event_id"])
                except Exception as e:
                    st.session_state.setdefault("ver", {})[res[0]["event_id"]] = {"error": str(e)}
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
