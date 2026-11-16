"""Alerts tab: pre-verified alerts as cards grouped by scenario; Inspect opens the bbox player."""
from __future__ import annotations

from collections import defaultdict

import streamlit as st

from . import actions, data, media_server as ms, player, theme

PER_GROUP = 6


def _f(v) -> str:
    return "n/a" if v is None else f"{float(v):.2f}"


def _stranger_panel() -> None:
    """Stranger-check results per source (identity rule). Shown even while scenario 3 is a candidate (alert feed is gated)."""
    runs = [(s["name"], data.stranger_run(s["name"])) for s in data.sources(probe=False) if data.n_known(s["name"])]
    runs = [(n, r) for n, r in runs if r]
    if not runs:
        return
    from . import dialogs
    with st.expander(f"Stranger check results ({sum(r['n_stranger'] for _, r in runs)} stranger tracks)"):
        for n, r in runs:
            st.markdown(f"**{n}** · gallery {r['gallery']} · {r['n_stranger']} stranger / {r['n_known']} known / "
                        f"{r['n_unresolved']} unidentified")
            dialogs.show_stranger_results(r)


def _status_chip(a: dict) -> str:
    return theme.chip("indirect cue", "warn") if a.get("status") == "proxy" else theme.chip("verified", "ok")


def _thumb(a: dict) -> str:
    for p in list(a.get("evidence_paths") or []) + [a.get("sheet_path")]:
        u = ms.url_for(p)
        if u:
            return u
    return ""


@st.dialog("Inspect alert", width="large")
def inspect(a: dict) -> None:
    conf = f"{data.pct(a.get('confidence')):.0f}% confidence"
    st.markdown(f"**{a.get('scenario_name', '')}**  \n"
                f"{theme.chip(a.get('category', ''), 'brand')}{_status_chip(a)}{theme.chip(conf, 'ok')}",
                unsafe_allow_html=True)
    s, e = float(a.get("start", 0)), float(a.get("end", 0))
    bb = a.get("bbox")
    s0, e0 = max(s - 0.5, 0), e + 0.5  # play a little context; box held across the whole window
    tl = [t for t in (a.get("bbox_timeline") or []) if t.get("bbox")] or ([{"start_ts": s0, "end_ts": e0, "bbox": bb}] if bb else [])
    player.render(ms.url_for(a.get("video_path")), s0, e0, timeline=tl,
                  poster=_thumb(a), label=a.get("video_id", ""), box_label=a.get("scenario_name", "")[:28],
                  height=440, autoplay=True)
    if a.get("identity"):
        i = a["identity"]
        bf = i.get("best_face")
        st.caption(f"Identity check (rule-verified, no VLM): {a.get('vlm_reason', '')}  |  closest known-face similarity "
                   f"{_f(bf)}, quality face frames {i.get('n_good', 0)}/{i.get('n_frames', 0)}, "
                   f"body similarity {_f(i.get('best_body'))}")
        for p in (a.get("evidence_paths") or [])[:2]:
            if ms.url_for(p):
                st.image(p, width=160)
    elif a.get("vlm_reason"):
        st.caption(f"{a.get('vlm_model', 'VLM')}: {a['vlm_reason']}")


def visible_alerts() -> list:
    """Alerts of enabled rules (default all) that pass env/category filters (not the confidence slider)."""
    from .dialogs import enabled_rules
    en = enabled_rules()
    meta = {s["id"]: s for s in data.scenarios()}
    cfg = actions.cfg()
    out = []
    for a in data.alerts():
        sid = a.get("scenario_id")
        if en is not None and sid not in en:
            continue
        m = meta.get(sid, {})
        if cfg["env"] != "Any" and m.get("env") and m["env"].lower() != cfg["env"].lower():
            continue
        if cfg["cats"] and (m.get("category") or a.get("category")) not in cfg["cats"]:
            continue
        out.append(a)
    return out


def render() -> None:
    from . import dialogs, views_home
    t1, t2, t3 = st.columns([1.2, 1.2, 6])
    with t1:
        views_home.filters_popover("alerts")
    if t2.button(":material/add_alert: Alert rule", key="al_rule"):
        dialogs.rules_dialog()
    min_conf = float(actions.cfg()["min_conf"])
    _stranger_panel()
    pool = visible_alerts()
    al = [a for a in pool if data.pct(a.get("confidence")) >= min_conf]
    total = len(pool)
    if not al:
        msg = ("No alerts yet. Run <code>scripts/build_demo.py</code> to pre-compute verified alerts."
               if not total else f"No alerts at or above {min_conf:.0f}% confidence ({total} hidden).")
        st.markdown(f'<div class="bl-empty">{msg}</div>', unsafe_allow_html=True)
        return
    groups: dict = defaultdict(list)
    for a in al:
        groups[(a.get("category", ""), a.get("scenario_name", ""))].append(a)
    st.caption(f"{len(al)} alerts across {len(groups)} scenarios")
    for (cat, name), items in sorted(groups.items()):
        items.sort(key=lambda x: -data.pct(x.get("confidence")))
        st.markdown(f'<div class="bl-h">{name}<b>{cat} · {len(items)}</b></div>', unsafe_allow_html=True)
        show_all = st.session_state.get(f"all_{name}", False)
        shown = items if show_all else items[:PER_GROUP]
        for row in range(0, len(shown), 3):
            cols = st.columns(3)
            for col, a in zip(cols, shown[row:row + 3]):
                with col:
                    chips = _status_chip(a) + theme.chip(f"{data.pct(a.get('confidence')):.0f}%", "ok")
                    st.markdown(theme.card(_thumb(a), f"{a.get('video_id', '')} · {a.get('start', 0):.0f}s", chips,
                                           a.get("vlm_reason", "")), unsafe_allow_html=True)
                    if st.button("Inspect", key=f"ins_{a.get('alert_id')}", use_container_width=True):
                        inspect(a)
        if len(items) > PER_GROUP and not show_all:
            st.button(f"Show all {len(items)}", key=f"more_{name}", on_click=st.session_state.update,
                      kwargs={f"all_{name}": True})
