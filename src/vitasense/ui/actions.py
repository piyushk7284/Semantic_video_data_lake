"""Shared session actions: config, navigation, ask, upload registration."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from . import data, store

DEFAULTS = {"min_dur": 1.0, "min_conf": 50, "env": "Any", "cats": [], "show_strangers": True}


def cfg() -> dict:
    if "cfg" not in st.session_state:
        st.session_state["cfg"] = {**DEFAULTS, **{k: v for k, v in store.load("settings", {}).items() if k in DEFAULTS}}
    return st.session_state["cfg"]


def save_cfg() -> None:
    s = store.load("settings", {})
    s.update({k: cfg()[k] for k in DEFAULTS})
    store.save("settings", s)


def go(view: str) -> None:
    st.session_state["view"] = view


def ask(query: str) -> None:
    st.session_state["pending"] = query.strip()
    go("Chat")
    st.rerun()


def attached() -> list:
    return st.session_state.setdefault("sel_list", [])


def attach(names) -> None:
    cur = attached()
    for n in names:
        if n not in cur:
            cur.append(n)


def use_in_chat(names) -> None:
    """Make `names` THE current chat source(s): replace the attached list and start a fresh thread."""
    new_thread()
    attached().clear()
    st.session_state.pop("viewing", None)
    attach(list(names))


def register_upload(files) -> list:
    """Save -> register -> attach to chat -> start ingestion immediately (background)."""
    names = []
    for uf in files:
        p = data.save_upload(uf)
        data.start_ingest(p)
        names.append(Path(p).name)
    # a new upload becomes THE current video: replace (not append to) the attached list and start a fresh thread,
    # so older videos and their results no longer render in the chat
    if names:
        new_thread()
        attached().clear()
        st.session_state.pop("viewing", None)
    attach(names)
    return names


def new_thread() -> None:
    for k in ("msgs", "inv_id"):
        st.session_state.pop(k, None)


def enrol_uploads(gallery: str, person: str, files) -> list:
    """Enrol uploaded photos (bytes -> BGR) for `person` in `gallery`; returns per-photo result dicts (warnings included)."""
    import cv2
    import numpy as np
    from vitasense.lake import gallery as G
    G.create_gallery(gallery)
    out = []
    for uf in files:
        img = cv2.imdecode(np.frombuffer(uf.getbuffer(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            out.append({"file": uf.name, "warning": "not a readable image"})
            continue
        out.append({**G.add_photo(gallery, person, img, kind="photo"), "name": uf.name})
    return out


def enrol_crop(gallery: str, person: str, crop_bgr, source: dict) -> dict:
    from vitasense.lake import gallery as G
    G.create_gallery(gallery)
    return G.add_photo(gallery, person, crop_bgr, kind="crop", source=source)
