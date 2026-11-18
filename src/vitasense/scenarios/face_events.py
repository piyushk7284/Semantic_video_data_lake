"""Face-identity events (scenarios 3 and 52) as search results for sources linked to a gallery.

`stranger_check.run_check` stores a per-track decision (known person / stranger / unresolved). This module turns that run
into result events with the person boxes (from the cached person tracks) and answers identity questions:

  "stranger", "unknown person", "who is not enrolled"   -> stranger tracks
  "known person", "recognised", "identified"            -> known tracks (any enrolled person)
  "<enrolled name>", "where is <first name>"            -> that person's tracks
  "who is in the video", "all people", "faces"          -> every decided track (+ unresolved, marked unidentified)
Light (json + obs cache); no models are loaded here.
"""
from __future__ import annotations

import re
from pathlib import Path

STRANGER_WORDS = ("stranger", "unknown", "unfamiliar", "unrecognis", "unrecogniz", "unauthoris", "unauthoriz", "not enrolled", "not recogni", "outsider", "visitor")
KNOWN_WORDS = ("known person", "known people", "recognis", "recogniz", "identified", "familiar", "enrolled", "authoris", "authoriz", "who is this", "who is that")
ALL_WORDS = ("who is in", "who's in", "all people", "everyone", "all faces", "faces", "people in", "identify")


def intent(query: str, names: list) -> dict | None:
    """{'kind': 'stranger'|'known'|'person'|'all', 'person': name|None} or None when the query is not about identity."""
    q = query.lower()
    for n in names:
        parts = [x for x in re.split(r"\s+", n.lower()) if len(x) >= 3]
        if n.lower() in q or any(re.search(rf"\b{re.escape(p)}\b", q) for p in parts):
            return {"kind": "person", "person": n}
    if any(w in q for w in STRANGER_WORDS):
        return {"kind": "stranger", "person": None}
    if any(w in q for w in KNOWN_WORDS):
        return {"kind": "known", "person": None}
    if any(w in q for w in ALL_WORDS):
        return {"kind": "all", "person": None}
    return None


def _timeline(obs, tid: int, start: float, end: float, label: str) -> list:
    from .rules_stranger import person_tracks      # split at shot cuts, same ids as the stored run
    tr = person_tracks(obs).get(int(tid)) or []
    return [{"start_ts": round(d.t, 2), "end_ts": round(d.t + 0.5, 2), "bbox": [round(float(x), 4) for x in d.box],
             "label": label, "track_id": int(tid)} for d in tr if start - 0.01 <= d.t <= end + 0.01]


def events(video_id: str, video_path: str, query: str, db_dir=None) -> list | None:
    """Result events for an identity query on a gallery-linked source; None = not an identity query / no stored run."""
    from vitasense.lake import gallery as G
    from . import stranger_check as SC
    g = G.gallery_for(video_id)
    run = SC.load_run(video_id) if g else None
    if not g or not run:
        return None
    names = [p["person"] for p in G.list_people(g)]
    it = intent(query, names)
    if it is None:
        return None
    from vitasense.alerts import db_dir as _db
    obs = SC._obs(video_path, str((Path(db_dir) if db_dir else _db()) / "obs_cache"))
    out = []
    for tr in run.get("tracks", []):
        lab = tr["label"]
        who = tr.get("person") if lab.startswith("known") else None
        if it["kind"] == "stranger" and lab != "stranger":
            continue
        if it["kind"] == "known" and lab != "known":
            continue
        if it["kind"] == "person" and not (lab == "known" and who == it["person"]):
            continue
        if it["kind"] == "all" and lab == "stranger_unverified":
            continue
        name = who if lab == "known" else "stranger" if lab == "stranger" else "unidentified"
        disp = f"{name} (known)" if lab == "known" else name
        out.append({"bucket": "known" if lab == "known" else "stranger" if lab == "stranger" else "unidentified",
                    "identity_label": who if lab == "known" else "Stranger" if lab == "stranger" else "Unidentified",
                    "video_id": video_id, "video_path": video_path, "class_name": disp, "start": round(tr["start"], 2), "end": round(tr["end"], 2),
                    "score": round(float(tr.get("score", 0.5)) * 100, 1), "badges": [tr["why"][:60]],
                    "bbox": None, "bbox_timeline": _timeline(obs, tr["track_id"], tr["start"], tr["end"], disp),
                    "thumb_path": "", "crop_path": "", "event_id": f"face_{tr['track_id']}_{int(tr['start'])}",
                    "scenario_id": 3 if lab == "stranger" else 52 if lab == "known" else None})
    for e in out:
        tl = e["bbox_timeline"]
        e["bbox"] = tl[len(tl) // 2]["bbox"] if tl else None
    return sorted(out, key=lambda e: (-e["score"], e["start"]))
