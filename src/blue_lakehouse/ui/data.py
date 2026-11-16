"""Data access for the UI: lake warm-up, source registry, cached search, alerts, ingest queue."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import streamlit as st

from . import store

UPLOAD_DIR = Path(os.environ.get("BLUE_UPLOAD_DIR", "vitasense_uploads"))
DEMO_DIR = Path(os.environ.get("BLUE_DEMO_DIR", "demo_sources"))
VIDEO_EXT = ["mp4", "mov", "avi", "mkv", "webm", "m4v"]
SEARCH_LIMIT = 24
MAX_INGEST = max(1, int(os.environ.get("BLUE_INGEST_CONCURRENCY", "1")))  # 8GB machine: queue the rest
VERSION = "0.2"


def svc():
    from blue_lakehouse.lake import service
    return service


def table_version() -> int:
    """Cheap lake change marker (mtime of the lance _versions dir); changes whenever a chunk lands."""
    try:
        d = Path(svc()._CFG["db_path"]) / "video_tracklets.lance" / "_versions"
        return d.stat().st_mtime_ns
    except Exception:
        return 0


@st.cache_resource
def warm() -> dict:
    """One-time background load of the lake + text encoder so first paint isn't blocked."""
    state = {"ready": False, "videos": [], "ver": -1}

    def run():
        try:
            state["ver"] = table_version()
            state["videos"] = svc().list_videos()
            try:
                svc().search("person", limit=1, min_rel=100.0)
            except Exception:
                pass
        except Exception:
            pass
        state["ready"] = True

    threading.Thread(target=run, daemon=True, name="lake-warm").start()
    return state


def videos() -> list:
    w = warm()
    if w["ready"] and table_version() != w["ver"]:
        try:
            w["ver"] = table_version()
            w["videos"] = svc().list_videos()
        except Exception:
            pass
    return w["videos"]


@st.cache_data(show_spinner=False, max_entries=64)
def search_cached(query: str, video_id: str | None, ver: int) -> list:
    """ONE service.search per (query, video, table version); min_rel=0 so the slider filters client-side."""
    return svc().search(query, video_id=video_id, min_rel=0.0, limit=SEARCH_LIMIT)


@st.cache_data(show_spinner=False, ttl=5)
def _alerts(path_key: str, mtime: float) -> list:
    from blue_lakehouse.alerts import load_alerts
    return load_alerts()


def alerts() -> list:
    from blue_lakehouse.alerts import db_dir
    p = db_dir() / "alerts.json"
    try:
        return _alerts(str(p), p.stat().st_mtime)
    except OSError:
        return []


@st.cache_data(show_spinner=False)
def scenarios(include_hidden: bool = False) -> list:
    """Selectable alert types: validated scenarios only (registry gate); include_hidden for chat search."""
    try:
        from blue_lakehouse.scenarios import list_scenarios
        return [s for s in list_scenarios(include_hidden=include_hidden) if s.get("status") in ("implemented", "proxy")]
    except Exception:
        return []


def pct(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return v * 100 if 0 <= v <= 1.0 else v


# ── source registry ──────────────────────────────────────────────────────────
def _probe(path: str) -> dict:
    """Duration + first-frame thumbnail for non-indexed files (cached on disk)."""
    cache = store.load("probe", {})
    key = f"{path}:{os.path.getsize(path)}"
    if key in cache:
        return cache[key]
    info = {"duration": 0.0, "thumb": ""}
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        info["duration"] = n / max(fps, 1.0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(int(fps), max(int(n) - 1, 0)))
        ok, fr = cap.read()
        cap.release()
        if ok:
            h, w = fr.shape[:2]
            fr = cv2.resize(fr, (480, int(480 * h / w)))
            td = store.state_dir() / "thumbs"
            td.mkdir(parents=True, exist_ok=True)
            tp = td / (Path(path).stem[:60] + f"_{abs(hash(key)) % 10**6}.jpg")
            cv2.imwrite(str(tp), fr)
            info["thumb"] = str(tp)
    except Exception:
        pass
    cache[key] = info
    store.save("probe", cache)
    return info


def curated() -> list:
    """Curated demo sources: demo_sources/videos.txt (path<TAB>scenario ids per line; BLUE_SOURCES_LIST overrides)."""
    import json
    lst = Path(os.environ.get("BLUE_SOURCES_LIST") or DEMO_DIR / "videos.txt")
    try:
        paths = [ln.split("\t")[0].strip() for ln in lst.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    except OSError:
        return []
    try:
        meta = {s["file"]: s for s in json.loads((DEMO_DIR / "sources.json").read_text()).get("sources", [])}
    except Exception:
        meta = {}
    out = []
    for p in paths:
        pp = Path(p) if Path(p).is_absolute() or Path(p).exists() else lst.parent / Path(p).name
        m = meta.get(pp.name, {})
        out.append({"name": pp.name, "path": str(pp), "title": m.get("title") or pp.stem.replace("_", " "),
                    "env": m.get("indoor_outdoor", "")})
    return out


def sources(probe: bool = True) -> list:
    """Curated demo sources (always indexed) + user uploads. Nothing else is listed."""
    lake = {v["video_id"]: v for v in videos()}
    hidden = set(store.load("settings", {}).get("hidden", []))
    with_alerts = {a.get("video_id") for a in alerts()}
    # Curated sources are shown only if they have at least one verified alert (once alerts exist).
    reg: dict = {c["name"]: {**c, "origin": "curated"} for c in curated()
                 if not with_alerts or c["name"] in with_alerts}
    if UPLOAD_DIR.is_dir():
        for p in sorted(UPLOAD_DIR.iterdir()):
            if p.suffix.lower().lstrip(".") in VIDEO_EXT and p.name not in reg:
                reg[p.name] = {"name": p.name, "path": str(p), "title": p.stem, "origin": "upload", "env": ""}
    out = []
    for name, e in reg.items():
        if name in hidden and e["origin"] == "upload":
            continue
        v, j = lake.get(name), JOBS.get(name)
        if v:
            e.update(duration=v["duration"], n_events=v["n_events"], thumb=v.get("thumb_path", ""))
        if e["origin"] == "curated":
            e["status"] = "indexed" if v else "unavailable"
            e["frac"] = 1.0 if v else 0.0
        elif j and j["status"] in ("queued", "running"):
            e["status"] = "ingesting" if j["status"] == "running" else "queued"
        elif j and j["status"] == "failed":
            e["status"] = "failed"
        else:
            e["status"] = "indexed" if v else "not_indexed"
        if e["origin"] != "curated":
            e["frac"] = j["frac"] if j else (1.0 if v else 0.0)
        e["error"] = j["error"] if j else ""
        if os.path.isfile(e["path"]):
            e["date"] = os.path.getmtime(e["path"])
        elif e["origin"] == "upload":
            continue
        else:
            e["date"] = 0
            e["status"] = "unavailable"
        e.setdefault("n_events", 0)
        if probe and os.path.isfile(e["path"]) and (not e.get("thumb") or not e.get("duration")):
            pr = _probe(e["path"])
            e["thumb"] = e.get("thumb") or pr["thumb"]
            e["duration"] = e.get("duration") or pr["duration"]
        out.append(e)
    return out


def busy_jobs() -> list:
    return [(k, j) for k, j in JOBS.items() if j["status"] in ("queued", "running")]


# ── background ingest queue ──────────────────────────────────────────────────
JOBS: dict = {}
_SEM = threading.Semaphore(MAX_INGEST)


def start_ingest(path: str) -> bool:
    """Queue ingestion immediately (non-blocking). Skips fully indexed videos. Returns True if queued."""
    name = Path(path).name
    j = JOBS.get(name)
    if j and j["status"] in ("queued", "running"):
        return False
    lake = {v["video_id"]: v for v in videos()}
    if name in lake:
        dur = _probe(path)["duration"] if os.path.isfile(path) else 0
        if dur and lake[name]["duration"] >= dur - 1.5:
            return False
    job = {"path": path, "status": "queued", "frac": 0.0, "error": "", "t0": time.time()}
    JOBS[name] = job

    def cb(info):
        t = info.get("total_sec") or 0
        if t:
            job["frac"] = min(float(info.get("done_sec", 0)) / t, 1.0)

    def run():
        with _SEM:
            job["status"] = "running"
            try:
                svc().ingest(path, progress_cb=cb)
                job["frac"], job["status"] = 1.0, "done"
            except Exception as e:
                job["error"], job["status"] = str(e), "failed"

    threading.Thread(target=run, daemon=True, name=f"ingest-{name}").start()
    return True


# ── known people / stranger check ────────────────────────────────────────────
_STRANGER_SEM = threading.Semaphore(1)       # concurrency 1 like ingest (8 GB machine)


def gallery_of(video_id: str) -> str | None:
    try:
        from blue_lakehouse.lake import gallery as G
        return G.gallery_for(video_id)
    except Exception:
        return None


def n_known(video_id: str) -> int:
    try:
        from blue_lakehouse.lake import gallery as G
        return G.n_people(G.gallery_for(video_id))
    except Exception:
        return 0


def start_stranger_check(path: str, video_id: str | None = None) -> bool:
    """Run scenario 3 for one source in a background job (queued behind other stranger checks). False if already running."""
    vid = video_id or Path(path).name
    key = f"stranger:{vid}"
    j = JOBS.get(key)
    if j and j["status"] in ("queued", "running"):
        return False
    job = {"path": path, "status": "queued", "frac": 0.0, "error": "", "t0": time.time(), "msg": "queued"}
    JOBS[key] = job

    def cb(frac, msg):
        job["frac"], job["msg"] = frac, msg

    def run():
        with _STRANGER_SEM:
            job["status"] = "running"
            try:
                from blue_lakehouse.scenarios import stranger_check
                stranger_check.run_check(path, vid, progress=cb)
                job["frac"], job["status"] = 1.0, "done"
            except Exception as e:
                job["error"], job["status"] = str(e), "failed"
            finally:
                try:
                    from blue_lakehouse.detectors import faces
                    faces.free()
                except Exception:
                    pass

    threading.Thread(target=run, daemon=True, name=f"stranger-{vid}").start()
    return True


def stranger_job(video_id: str):
    return JOBS.get(f"stranger:{video_id}")


def stranger_run(video_id: str):
    try:
        from blue_lakehouse.scenarios import stranger_check
        return stranger_check.load_run(video_id)
    except Exception:
        return None


def save_upload(uf) -> str:
    """Write an uploaded file once to UPLOAD_DIR; same name+size reuses the file, else suffix _1, _2..."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stem, suf = Path(uf.name).stem, Path(uf.name).suffix
    dest, i = UPLOAD_DIR / Path(uf.name).name, 0
    while dest.exists() and dest.stat().st_size != uf.size:
        i += 1
        dest = UPLOAD_DIR / f"{stem}_{i}{suf}"
    if not dest.exists():
        dest.write_bytes(uf.getbuffer())
    return str(dest)
