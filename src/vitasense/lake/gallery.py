"""Known-people gallery store (local, biometric: never leaves the machine, git-ignored).

Layout (root = $VITASENSE_GALLERY_DIR or <state_dir>/galleries, i.e. .vitasense/galleries, ignored by git):
    <root>/<gallery>/<person>/photos/<n>.jpg     enrolment photos as stored (crop or whole photo)
    <root>/<gallery>/<person>/meta.json          per-photo info (source video/time, kind), face embeddings, body descriptors
    <root>/_runs, <root>/_cands                  stranger-check results/evidence crops and enrolment candidate crops (local, deletable)
    <root>/links.json                            {video_id: gallery}  (which gallery watches which source)

A *gallery* is a use case ("Household", "Warehouse staff"); it holds one or many persons with 1..N photos each.
Delete a person or gallery and every file for them is removed (right to erasure). Names are slugged for the disk
(no path traversal); the display name is kept in meta.json. Embeddings are model-specific: `engine` is recorded and
a gallery enrolled with another model must be re-enrolled (embeddings are rebuilt from the stored photos).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

import cv2
import numpy as np


def root() -> Path:
    p = os.environ.get("VITASENSE_GALLERY_DIR")
    if p:
        return Path(p)
    from vitasense.ui import store          # plain-json helper; no streamlit import
    return store.state_dir() / "galleries"


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._ -]+", "", (name or "").strip()).strip(" .-_")[:60]
    if not s or s in (".", ".."):
        raise ValueError("invalid name")
    return s


def _gdir(g: str) -> Path:
    return root() / slug(g)


def _pdir(g: str, p: str) -> Path:
    return _gdir(g) / slug(p)


# ── galleries / people ───────────────────────────────────────────────────────
def list_galleries() -> list[str]:
    r = root()
    return sorted(d.name for d in r.iterdir() if d.is_dir() and not d.name.startswith("_")) if r.is_dir() else []


def create_gallery(g: str) -> str:
    _gdir(g).mkdir(parents=True, exist_ok=True)
    return slug(g)


def delete_gallery(g: str) -> None:
    shutil.rmtree(_gdir(g), ignore_errors=True)
    links = _links()
    save = {k: v for k, v in links.items() if v != slug(g)}
    if save != links:
        _save_links(save)


def list_people(g: str) -> list[dict]:
    d = _gdir(g)
    out = []
    for p in sorted(x for x in d.iterdir() if x.is_dir()) if d.is_dir() else []:
        m = _meta(p)
        out.append({"person": p.name, "n_photos": len(m["photos"]), "n_face": sum(1 for x in m["photos"] if x.get("face")),
                    "n_body": sum(1 for x in m["photos"] if x.get("body")),
                    "photos": [str(p / "photos" / x["file"]) for x in m["photos"]]})
    return out


def n_people(g: str | None) -> int:
    try:
        return len(list_people(g)) if g else 0
    except ValueError:
        return 0


def delete_person(g: str, p: str) -> None:
    shutil.rmtree(_pdir(g, p), ignore_errors=True)


def delete_photo(g: str, p: str, file: str) -> None:
    d = _pdir(g, p)
    m = _meta(d)
    m["photos"] = [x for x in m["photos"] if x["file"] != file]
    (d / "photos" / Path(file).name).unlink(missing_ok=True)
    _write_meta(d, m)
    if not m["photos"]:
        shutil.rmtree(d, ignore_errors=True)


# ── enrolment ────────────────────────────────────────────────────────────────
def _meta(pdir: Path) -> dict:
    try:
        return json.loads((pdir / "meta.json").read_text())
    except (OSError, ValueError):
        return {"photos": []}


def _write_meta(pdir: Path, m: dict) -> None:
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "meta.json").write_text(json.dumps(m))


def add_photo(g: str, person: str, img_bgr: np.ndarray, *, kind: str = "photo", source: dict | None = None,
              engine=None) -> dict:
    """Enrol one photo. `kind`: 'photo' (uploaded picture, may be a face close-up or a whole person) or 'crop'
    (person box cut from a source video). The largest detected face is embedded; a body descriptor is stored when the
    image looks like a whole person (kind='crop', or portrait aspect with the face in the top third).
    Returns {file, face(bool), face_px, body(bool), warning}. A photo without a detectable face is still stored
    (body tier only) but flagged: face-tier matching will not use it."""
    from vitasense.detectors import faces as F
    eng = engine or F.get_engine()
    d = _pdir(g, person)
    (d / "photos").mkdir(parents=True, exist_ok=True)
    m = _meta(d)
    m.setdefault("name", person)
    m["engine"] = eng.name
    fs = [f for f in eng.detect(img_bgr) if f.score >= 0.6]
    # the enrolled face = the largest among the MOST CONFIDENT detections: taking the largest box regardless of score enrolled a
    # motorbike headlight (score 0.83, 1319 px) instead of the rider's real face (0.92, 449 px) in a public portrait
    top = max((f.score for f in fs), default=0.0)
    pool = sorted([f for f in fs if f.score >= top - 0.08], key=lambda f: -f.box[2] * f.box[3])
    face = pool[0] if pool else None
    H, W = img_bgr.shape[:2]
    whole = kind == "crop" or (face is not None and H > 2.2 * face.box[3] and face.box[1] < H / 3) or (face is None and H > 1.6 * W)
    n = max([int(Path(x["file"]).stem) for x in m["photos"]] + [0]) + 1
    fn = f"{n}.jpg"
    cv2.imwrite(str(d / "photos" / fn), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    emb = eng.embed(img_bgr, face).tolist() if face is not None else None
    body = F.body_descriptor(img_bgr).tolist() if whole and F.body_descriptor(img_bgr) is not None else None
    rec = {"file": fn, "kind": kind, "face": emb is not None, "body": body is not None,
           "face_px": int(face.box[2]) if face is not None else 0, "added": time.time(), "source": source or {},
           "emb": emb, "body_desc": body}
    m["photos"].append(rec)
    _write_meta(d, m)
    rec = {k: v for k, v in rec.items() if k not in ("emb", "body_desc")}
    rec["warning"] = "" if face is not None else "no face found: this photo only supports (weak) body matching"
    if face is not None and len(fs) > 1:
        rec["warning"] = f"{len(fs)} faces detected: the most confident/largest was enrolled; use a photo of one person"
    if face is not None and face.box[2] < 60:
        rec["warning"] = f"small face ({int(face.box[2])}px): a clear, larger face photo gives better matching"
    return rec


class Gallery:
    """In-memory matrices of one gallery for matching."""

    def __init__(self, g: str):
        self.name = slug(g)
        self.face_emb, self.face_owner, self.body, self.body_owner = [], [], [], []
        self.engine = None
        for p in (x for x in _gdir(g).iterdir() if x.is_dir()) if _gdir(g).is_dir() else []:
            m = _meta(p)
            self.engine = self.engine or m.get("engine")
            for ph in m["photos"]:
                if ph.get("emb"):
                    self.face_emb.append(ph["emb"]); self.face_owner.append(p.name)
                if ph.get("body_desc"):
                    self.body.append(ph["body_desc"]); self.body_owner.append(p.name)
        self.face_emb = np.asarray(self.face_emb, np.float32) if self.face_owner else np.zeros((0, 1), np.float32)
        self.body = np.asarray(self.body, np.float32) if self.body_owner else np.zeros((0, 1), np.float32)
        self.people = sorted(set(self.face_owner) | set(self.body_owner))

    def __bool__(self):
        return bool(self.people)

    def face_sims(self, emb: np.ndarray) -> dict[str, float]:
        """person -> best cosine similarity of `emb` to that person's enrolled faces."""
        out: dict[str, float] = {}
        if len(self.face_owner):
            for o, s in zip(self.face_owner, self.face_emb @ emb):
                out[o] = max(out.get(o, -1.0), float(s))
        return out

    def body_sims(self, desc: np.ndarray) -> dict[str, float]:
        out: dict[str, float] = {}
        if len(self.body_owner):
            for o, s in zip(self.body_owner, self.body @ desc):
                out[o] = max(out.get(o, -1.0), float(s))
        return out


# ── source <-> gallery link ──────────────────────────────────────────────────
def _links() -> dict:
    try:
        return json.loads((root() / "links.json").read_text())
    except (OSError, ValueError):
        return {}


def _save_links(d: dict) -> None:
    root().mkdir(parents=True, exist_ok=True)
    (root() / "links.json").write_text(json.dumps(d))


def link_source(video_id: str, gallery: str | None) -> None:
    d = _links()
    if gallery:
        d[video_id] = slug(gallery)
    else:
        d.pop(video_id, None)
    _save_links(d)


def gallery_for(video_id: str) -> str | None:
    g = _links().get(video_id)
    return g if g and _gdir(g).is_dir() else None
