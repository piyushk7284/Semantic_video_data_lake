"""Dialogs: upload (start ingest immediately), alert rules, open source."""
from __future__ import annotations

from collections import defaultdict

import streamlit as st

from . import actions, data, media_server as ms, player, store, theme


@st.dialog("Connect a source")
def upload_dialog() -> None:
    st.caption("Pick videos from your computer. They are attached to the current chat and indexing starts immediately in the background.")
    files = st.file_uploader("Videos", type=data.VIDEO_EXT, accept_multiple_files=True, label_visibility="collapsed")
    if files:
        names = actions.register_upload(files)
        st.toast(f"Indexing started: {', '.join(names)}")
        st.rerun()


def enabled_rules():
    """None = all in-scope scenarios enabled."""
    return store.load("rules", {}).get("enabled")


@st.dialog("New alert rule", width="large")
def rules_dialog() -> None:
    st.caption("Choose which scenarios are monitored. The Alerts view only shows alerts for enabled scenarios.")
    scen = data.scenarios()
    cur = enabled_rules()
    on = {s["id"] for s in scen} if cur is None else set(cur)
    groups: dict = defaultdict(list)
    for s in scen:
        groups[(s["env"], s["category"])].append(s)
    chosen = set()
    from blue_lakehouse.lake import gallery as G
    has_gallery = any(G.n_people(g) for g in G.list_galleries())
    st.markdown("**Identity**")
    stranger_on = st.checkbox("Stranger alert (a person who is not one of the known people)" if has_gallery
                              else "Stranger alert: add known people to a source first", disabled=not has_gallery,
                              value=has_gallery and (cur is None or 3 in cur), key="rule_3",
                              help="Needs a gallery of known people linked to the source (Sources > menu > Known people). "
                                   "Candidate rule: not validated yet.")
    if stranger_on:
        chosen.add(3)
    for (env, cat), items in sorted(groups.items()):
        with st.expander(f"{cat} · {env} ({sum(i['id'] in on for i in items)}/{len(items)})"):
            for s in items:
                tag = " (indirect cue)" if s["status"] == "proxy" else ""
                if st.checkbox(s["name"] + tag, value=s["id"] in on, key=f"rule_{s['id']}"):
                    chosen.add(s["id"])
    if st.button("Save rules", type="primary"):
        all_ids = {s["id"] for s in scen} | ({3} if has_gallery else set())
        store.save("rules", {"enabled": None if chosen == all_ids else sorted(chosen)})
        st.rerun()


@st.dialog("Source", width="large")
def open_source(src: dict) -> None:
    st.markdown(f"**{src['name']}**")
    player.render(ms.url_for(src["path"]), 0, 0, poster=ms.url_for(src.get("thumb")), vid=src["name"], full=True,
                  eager=True, height=440)


def _refresh() -> None:
    """Rerun just the dialog. On the dialog's very first run (not a fragment rerun) Streamlit refuses the fragment scope:
    ignore that, the rest of the script then renders with the fresh state anyway."""
    try:
        st.rerun(scope="fragment")
    except st.errors.StreamlitAPIException:
        pass


def _cand_dir():
    return store.state_dir() / "galleries" / "_cands"


@st.dialog("Known people", width="large")
def known_people_dialog(src: dict) -> None:
    """Gallery for one source: link/create a gallery, enrol people from photos or from this video, run the check."""
    from blue_lakehouse.lake import gallery as G
    vid = src["name"]
    st.caption("Stranger alerts compare every person in this video with the people you enrol here. Photos are stored only on "
               "this computer (.vitasense/galleries) and can be deleted at any time.")
    gals = G.list_galleries()
    cur = G.gallery_for(vid)
    NEW = "+ New gallery"
    opts = gals + [NEW]
    c1, c2 = st.columns([1, 1])
    pick = c1.selectbox("Gallery (use case)", opts, index=opts.index(cur) if cur in opts else (len(opts) - 1 if not gals else 0),
                        key=f"kp_g_{vid}")
    gname = pick
    if pick == NEW:
        gname = c2.text_input("New gallery name", placeholder="e.g. Household, Warehouse staff", key=f"kp_gn_{vid}").strip()
    if gname and gname != NEW and gname != cur:
        try:
            G.create_gallery(gname)
            G.link_source(vid, gname)
            _refresh()
        except ValueError:
            st.warning("Please use letters, numbers, spaces, - or _.")
            gname = ""
    if not gname or gname == NEW:
        st.markdown('<div class="bl-empty">Create or pick a gallery, then add known people. '
                    'Add known people to enable stranger alerts.</div>', unsafe_allow_html=True)
        return
    people = G.list_people(gname)
    st.markdown(f"**{gname}**: {len(people)} known {'person' if len(people) == 1 else 'people'} (linked to this source)")
    for p in people:
        a, b, c = st.columns([1, 4, 1])
        if p["photos"]:
            a.image(p["photos"][0], width=64)
        warn = "" if p["n_face"] else "  \nno face detected in any photo: only weak appearance matching"
        b.markdown(f"**{p['person']}**  \n{p['n_photos']} photo(s), {p['n_face']} with a usable face{warn}")
        if c.button("Delete", key=f"kp_del_{gname}_{p['person']}"):
            G.delete_person(gname, p["person"])
            _refresh()
    st.divider()
    t1, t2 = st.tabs(["Add from photos", "Pick from this video"])
    with t1:
        who = st.text_input("Person name", key=f"kp_name_{vid}", placeholder="e.g. Alex")
        files = st.file_uploader("Photos (clear, front-facing face; 1 or more)", type=["jpg", "jpeg", "png", "webp"],
                                 accept_multiple_files=True, key=f"kp_files_{vid}")
        if st.button("Enrol photos", disabled=not (who.strip() and files), key=f"kp_enrol_{vid}"):
            try:
                res = actions.enrol_uploads(gname, who.strip(), files)
                bad = [r for r in res if r.get("warning")]
                st.toast(f"Enrolled {len(res) - len(bad)} photo(s) for {who.strip()}" + (f"; {len(bad)} with a warning" if bad else ""))
                for r in bad:
                    st.warning(f"{r.get('name', r.get('file'))}: {r['warning']}")
                if not bad:
                    _refresh()
            except ValueError:
                st.warning("Please enter a valid name.")
    with t2:
        st.caption("People detected in this video. Choose the ones who are known; faces are small in CCTV, so pick a clear frame.")
        if not (src.get("path") and __import__("os").path.isfile(src["path"])):
            st.info("The video file is not available.")
        else:
            key = f"kp_cands_{vid}"
            if st.button("Detect people in this video", key=f"kp_det_{vid}"):
                from blue_lakehouse.alerts import db_dir
                from blue_lakehouse.scenarios import stranger_check
                with st.spinner("Reading person tracks..."):
                    try:
                        st.session_state[key] = stranger_check.person_candidates(
                            src["path"], str(db_dir() / "obs_cache"), n=12, out_dir=str(_cand_dir() / vid))
                    except Exception as e:
                        st.session_state[key] = []
                        st.warning(f"Could not read people from the video: {e}")
            cands = st.session_state.get(key) or []
            for row in range(0, len(cands), 4):
                for col, cd in zip(st.columns(4), cands[row:row + 4]):
                    with col:
                        st.image(cd["crop_path"], caption=f"track {cd['track']} · {cd['start']:.0f}-{cd['end']:.0f}s", width=120)
                        nm = st.text_input("Name", key=f"kp_cn_{vid}_{cd['track']}", label_visibility="collapsed", placeholder="name")
                        if st.button("Add", key=f"kp_ca_{vid}_{cd['track']}", disabled=not nm.strip()):
                            r = actions.enrol_crop(gname, nm.strip(), cd["crop"], {"video": vid, "track": cd["track"], "t": cd["t"]})
                            st.toast(f"Added {nm.strip()}" + (f": {r['warning']}" if r.get("warning") else ""))
                            _refresh()
    st.divider()
    job = data.stranger_job(vid)
    running = bool(job and job["status"] in ("queued", "running"))
    if st.button("Run stranger check", type="primary", disabled=not people or running, key=f"kp_run_{vid}"):
        data.start_stranger_check(src["path"], vid)
        running = True
    st.fragment(_check_status, run_every=2 if running else None)(vid)


def _check_status(vid: str) -> None:
    job = data.stranger_job(vid)
    if job and job["status"] in ("queued", "running"):
        st.progress(min(0.99, job["frac"]), text=f"Stranger check: {job['msg']}")
        return
    if job and job["status"] == "failed":
        st.warning(job["error"])
    run = data.stranger_run(vid)
    if run:
        st.caption(f"Last check: {run['n_tracks']} person tracks, {run['n_stranger']} stranger, {run['n_known']} known, "
                   f"{run['n_unresolved']} unidentified (no usable face; never alerted).")
        show_stranger_results(run)


def show_stranger_results(run: dict) -> None:
    rows = [t for t in run.get("tracks", []) if t["label"] in ("stranger", "stranger_unverified")]
    if run.get("registry_status") != "validated":
        st.caption("Stranger alert is a candidate rule (not validated), so these results are shown here, not in the Alerts feed.")
    for a in run.get("alerts", []):
        c1, c2 = st.columns([1, 4])
        for p in (a.get("evidence_paths") or [])[:1]:
            c1.image(p, width=90)
        ident = a.get("identity") or {}
        bf = ident.get("best_face")
        c2.markdown(f"**{a['vlm_reason'].split(':')[0]}** at {a['start']:.0f}s - {data.pct(a['confidence']):.0f}% confidence  \n"
                    f"closest known face similarity: {'n/a' if bf is None else f'{bf:.2f}'}; quality faces: {ident.get('n_good', 0)}")
    if not rows:
        st.caption("No stranger tracks.")
