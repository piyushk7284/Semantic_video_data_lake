"""Alerts tab: pre-verified alerts as cards grouped by scenario; Inspect opens the bbox player."""
from __future__ import annotations

from collections import defaultdict

import streamlit as st

from . import actions, data, feedback_ui, media_server as ms, player, theme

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


def _identity_intent(sid) -> str:
    """'stranger' | 'known' | '' for a scenario id, from its route in scenarios/answers.json."""
    from vitasense.scenarios import router
    r = router.route_for_sid(sid) if sid is not None else None
    return (r[1].get("identity_intent") or "") if r and r[1].get("answer") == "identity" else ""


def _identity_name(a: dict) -> str:
    """'<name>' for a known-person alert, 'Stranger' for a stranger alert, '' for everything else."""
    kind = _identity_intent(a.get("scenario_id"))
    if kind == "stranger":
        return "Stranger"
    if kind == "known" and a.get("identity"):
        return str(a["identity"].get("person") or "Known person")
    return ""


def _status_chip(a: dict) -> str:
    """Unvalidated scenarios (enabled.json alert_unvalidated) are always labelled; they have not cleared the held-out promotion bar."""
    if a.get("unvalidated"):
        return theme.chip("Unvalidated", "warn")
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
    st.markdown(f"**{data.label(a.get('scenario_name', ''))}**  \n"
                f"{theme.chip(a.get('category', ''), 'brand')}{_status_chip(a)}{theme.chip(conf, 'ok')}",
                unsafe_allow_html=True)
    s, e = float(a.get("start", 0)), float(a.get("end", 0))
    bb = a.get("bbox")
    s0, e0 = max(s - 0.5, 0), e + 0.5  # play a little context; box held across the whole window
    tl = [t for t in (a.get("bbox_timeline") or []) if t.get("bbox")] or ([{"start_ts": s0, "end_ts": e0, "bbox": bb}] if bb else [])
    player.render(ms.url_for(a.get("video_path")), s0, e0, timeline=tl,
                  poster=_thumb(a), label=a.get("video_id", ""), box_label=a.get("scenario_name", "")[:28],
                  height=440, autoplay=True, poster_boxes=False)
    if a.get("identity"):
        i = a["identity"]
        bf, pr = i.get("agg_face", i.get("best_face")), i.get("prob")
        st.caption(f"Identity check (rule-verified): {data.reason(a)}  |  closest known person "
                   f"{'n/a' if pr is None else f'{pr:.0%} match probability'} (face cosine {_f(bf)}), quality face frames {i.get('n_good', 0)}/{i.get('n_frames', 0)}, "
                   f"body similarity {_f(i.get('best_body'))}")
        for p in (a.get("evidence_paths") or [])[:2]:
            if ms.url_for(p):
                st.image(p, width=160)
    elif data.reason(a):
        st.caption(data.reason(a))


def visible_alerts() -> list:
    """Alerts of each source's selected scenarios (a source never configured shows all) that pass env/category filters
    (not the confidence slider)."""
    sel_cache: dict = {}
    meta = {s["id"]: s for s in data.scenarios()}
    cfg = actions.cfg()
    want = data.filter_ids(cfg["cats"])
    out = []
    gone = data.hidden_names()
    for a in data.alerts():
        sid = a.get("scenario_id")
        vid = a.get("video_id")
        if vid in gone:
            continue
        if vid not in sel_cache:
            sel_cache[vid] = data.selected_scenarios(vid)
        en = sel_cache[vid]
        if en is not None and sid not in en:
            continue
        m = meta.get(sid, {})
        if cfg["env"] != "Any" and m.get("env") and m["env"].lower() not in ("both", cfg["env"].lower()):
            continue
        if want is not None and sid not in want:
            continue
        if _identity_intent(sid) == "stranger" and not cfg.get("show_strangers", True):
            continue
        if feedback_ui.hidden(a):
            continue
        out.append(a)
    return out


def render() -> None:
    from . import views_home
    t1, t2 = st.columns([1.2, 7.2])
    with t1:
        views_home.filters_popover("alerts")
    t2.caption("Alerts follow the scenarios chosen per source (Sources > menu > Scenarios).")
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
        groups[(a.get("category", ""), data.label(a.get("scenario_name", "")))].append(a)
    st.caption(f"{len(al)} alerts across {len(groups)} scenarios")
    for (cat, name), items in sorted(groups.items()):
        items.sort(key=lambda x: -data.pct(x.get("confidence")))
        unv = " · unvalidated" if any(x.get("unvalidated") for x in items) else ""
        st.markdown(f'<div class="bl-h">{name}<b>{cat} · {len(items)}{unv}</b></div>', unsafe_allow_html=True)
        show_all = st.session_state.get(f"all_{name}", False)
        shown = items if show_all else items[:PER_GROUP]
        for row in range(0, len(shown), 3):
            cols = st.columns(3)
            for col, a in zip(cols, shown[row:row + 3]):
                with col:
                    chips = _status_chip(a) + theme.chip(f"{data.pct(a.get('confidence')):.0f}%", "ok")
                    where = f"{a.get('video_id', '')} · {a.get('start', 0):.0f}s"
                    if sid_ident := _identity_name(a):     # known person: the name; stranger: just "Stranger"
                        st.markdown(theme.card(_thumb(a), sid_ident, "", where), unsafe_allow_html=True)
                    else:
                        st.markdown(theme.card(_thumb(a), where, chips, data.reason(a)), unsafe_allow_html=True)
                    if st.button("Inspect", key=f"ins_{a.get('alert_id')}", use_container_width=True):
                        inspect(a)
                    feedback_ui.buttons(a, f"a_{a.get('alert_id')}")
        if len(items) > PER_GROUP and not show_all:
            st.button(f"Show all {len(items)}", key=f"more_{name}", on_click=st.session_state.update,
                      kwargs={f"all_{name}": True})
