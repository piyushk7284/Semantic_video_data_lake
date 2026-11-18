"""Data access for the UI: lake warm-up, source registry, cached search, alerts, ingest queue."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import streamlit as st

from . import store

UPLOAD_DIR = Path(os.environ.get("VITASENSE_UPLOAD_DIR", "vitasense_uploads"))
DEMO_DIR = Path(os.environ.get("VITASENSE_DEMO_DIR", "demo_sources"))
VIDEO_EXT = ["mp4", "mov", "avi", "mkv", "webm", "m4v"]
SEARCH_LIMIT = 24
MAX_INGEST = max(1, int(os.environ.get("VITASENSE_INGEST_CONCURRENCY", "1")))  # 8GB machine: queue the rest
VERSION = "0.2"


def svc():
    from vitasense.lake import service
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
def search_cached(query: str, video_id: str | None, ver: int, min_dur: float = 1.0, label_pack: str | None = None) -> list:
    """ONE service.search per (query, video, table version); min_rel=0 so the slider filters client-side.
    `label_pack` = the source's configured pack (e.g. dashcam: only people and phones are searchable)."""
    if video_id:
        try:
            from vitasense.scenarios import face_events
            v = next((x for x in videos() if x.get("video_id") == video_id), {})
            fe = face_events.events(video_id, v.get("video_path", ""), query) if v.get("video_path") else None
        except Exception:
            fe = None
        if fe is not None:
            for e in fe:
                e["play_start"], e["play_end"] = svc().display_window(e["start"], e["end"], float(v.get("duration") or 0) or None)
            return fe
    if label_pack == "fall_care" and video_id:
        from vitasense.scenarios import fall_events
        if fall_events.is_fall_query(query):
            fe = _fall_results(video_id)
            if fe is not None:
                return fe
    if video_id:
        vr = _violence_results(video_id, query)
        if vr is not None:
            return vr
    wr = _weapon_results(video_id, query)
    if wr is not None:      # weapon alerts (scenario 27) ARE the answer to "gun"/"pistol"/...; the COCO-class lake search cannot find a gun and only adds
        return wr           # unrelated 'person' rows and false 'weapon' tracks ([] = scanned, nothing found, or still scanning)
    if label_pack == "dashcam" and video_id and _is_driver_phone_query(query):
        ev = _driver_phone_results(video_id)
        if ev is not None:
            return ev
    return svc().search(query, video_id=video_id, min_rel=0.0, limit=SEARCH_LIMIT, min_dur=min_dur, label_pack=label_pack)


def frame_poster(video_path: str, t: float) -> str:
    """Cached JPEG of the frame at time t, so a result's thumbnail is the footage that plays (not a crop from elsewhere)."""
    try:
        import cv2
        td = store.state_dir() / "thumbs"
        td.mkdir(parents=True, exist_ok=True)
        tp = td / f"{Path(video_path).stem[:50]}_{int(float(t) * 10)}.jpg"
        if not tp.exists():
            cap = cv2.VideoCapture(video_path)
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, fr = cap.read()
            cap.release()
            if not ok:
                return ""
            h, w = fr.shape[:2]
            cv2.imwrite(str(tp), cv2.resize(fr, (640, int(640 * h / w))), [cv2.IMWRITE_JPEG_QUALITY, 80])
        return str(tp)
    except Exception:
        return ""


def result_clip(video_path: str, s: float, e: float) -> str:
    """Cut [s, e] of the source into its own small MP4 (cached) so a result plays its own file from 0 s: no seeking inside the
    full video, so the main video can never start by mistake. '' if ffmpeg is unavailable or fails."""
    import shutil
    import subprocess
    ff = shutil.which("ffmpeg")
    if not ff or not video_path:
        return ""
    try:
        cd = store.state_dir() / "clips"
        cd.mkdir(parents=True, exist_ok=True)
        key = f"{Path(video_path).stem[:40]}_{int(os.path.getsize(video_path))}_{int(s * 10)}_{int(e * 10)}.mp4"
        out = cd / key
        if not out.exists():
            tmp = out.with_suffix(".part.mp4")
            subprocess.run([ff, "-nostdin", "-y", "-v", "error", "-ss", f"{s:.3f}", "-t", f"{max(e - s, 0.5):.3f}", "-i", video_path, "-an",
                            "-vf", "scale='min(960,iw)':-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)], check=True, timeout=120,
                           stdin=subprocess.DEVNULL)    # never read the terminal: a server started as a background job would freeze on SIGTTIN
            tmp.replace(out)
        return str(out)
    except Exception:
        return ""


def _is_driver_phone_query(query: str) -> bool:
    q = query.lower()
    return any(w in q for w in ("phone", "texting", "distract", "mobile")) and any(w in q for w in ("driver", "driving", "phone", "texting"))


def _fall_results(video_id: str):
    """Fall windows (scenarios/fall_events.py; unvalidated candidate scenario 6) shaped like search results; None if not computed."""
    from vitasense.scenarios import fall_events
    evs = fall_events.events(video_id)
    if evs is None:
        return None
    v = next((x for x in videos() if x.get("video_id") == video_id), {})
    out = []
    for i, e in enumerate(evs):
        ps, pe = svc().display_window(e["start"], e["end"], float(v.get("duration") or 0) or None)
        out.append({"video_id": video_id, "video_path": v.get("video_path", ""), "class_name": "person falling", "start": e["start"],
                    "end": e["end"], "play_start": ps, "play_end": pe, "score": e["score"], "bbox": e["bbox"],
                    "bbox_timeline": e["bbox_timeline"], "badges": ["Fall (unvalidated candidate)"], "thumb_path": "",
                    "crop_path": "", "event_id": f"fall6_{i}", "scenario_id": 6})
    return sorted(out, key=lambda r: r["start"])


_KIND_NAME = {"fight": "fight", "aggression": "aggression", "vandalism": "vandalism"}


def _violence_results(video_id: str, query: str):
    """Fight / aggression / vandalism candidate windows (scenarios/violence_events.py) for a source configured with that scenario;
    None when the query is not about them, the source did not select the scenario, or nothing was computed yet."""
    try:
        from vitasense.scenarios import violence_events as VE
        kind = VE.query_kind(query)
        if not kind or VE.SCENARIOS[kind] not in (selected_scenarios(video_id) or set()):
            return None
        evs = VE.events(video_id, kind)
    except Exception:
        return None
    if evs is None:
        return None
    v = next((x for x in videos() if x.get("video_id") == video_id), {})
    out = []
    for i, e in enumerate(evs):
        ps, pe = svc().display_window(e["start"], e["end"], float(v.get("duration") or 0) or None)
        out.append({"video_id": video_id, "video_path": v.get("video_path", ""), "class_name": kind, "start": e["start"],
                    "end": e["end"], "play_start": ps, "play_end": pe, "score": e["score"], "bbox": e.get("bbox"),
                    "bbox_timeline": e.get("bbox_timeline") or [], "badges": [f"{kind.title()} (unvalidated candidate)"],
                    "thumb_path": "", "crop_path": "", "event_id": f"{kind}_{i}", "scenario_id": VE.SCENARIOS[kind]})
    return sorted(out, key=lambda r: r["start"])


def alert_backed_scenario(query: str):
    """Scenario id when `query` names a scenario whose evidence is its stored alerts rather than lake object classes (flag-tier scenarios:
    weapon 27 -- no COCO class is a gun). The match comes from the scenario registry keywords (scenarios/registry.py), nothing is hardcoded here."""
    try:
        from vitasense.scenarios import enabled
        from vitasense.scenarios.registry import SCENARIO_ENGINE
        m = SCENARIO_ENGINE.match_scenario(query or "")
        return int(m["id"]) if m and enabled.is_flag_tier(m["id"]) else None
    except Exception:
        return None


def lake_scan_scenario(query: str):
    """Scenario id when `query` names a scenario whose evidence is an extra lake pass over the video (pet monitoring 17: high-resolution cat/dog
    pass), so unseen sources get that pass on demand like the weapon scan. Registry-matched, nothing hardcoded."""
    try:
        from vitasense.scenarios import packs
        from vitasense.scenarios.registry import SCENARIO_ENGINE
        m = SCENARIO_ENGINE.match_scenario(query or "")
        return int(m["id"]) if m and "pets" in packs.detectors_for([int(m["id"])]) else None
    except Exception:
        return None


def _weapon_results(video_id: str | None, query: str):
    """Stored alerts of the scenario the query names (weapon 27: fine-tuned gun detector, Unvalidated tier) shaped like search results,
    one per alert window with the per-time gun box. None when the query does not name such a scenario; [] when nothing was found."""
    sid = alert_backed_scenario(query)
    if sid is None:
        return None
    vids = {v["video_id"]: v for v in videos()}
    out = []
    for a in alerts():
        if int(a.get("scenario_id") or 0) != sid:
            continue
        if video_id and a["video_id"] != video_id:
            continue
        v = vids.get(a["video_id"], {})
        ps, pe = svc().display_window(a["start"], a["end"], float(v.get("duration") or 0) or None)
        out.append({"video_id": a["video_id"], "video_path": v.get("video_path") or a.get("video_path", ""), "class_name": a.get("label", "").split(" (")[0].lower() or "weapon",
                    "start": a["start"], "end": a["end"], "play_start": ps, "play_end": pe, "score": float(a.get("confidence") or 0) * 100,
                    "bbox": a.get("bbox"), "bbox_timeline": a.get("bbox_timeline") or [], "badges": [f"{a.get('scenario_name', 'Alert').split(' (')[0]} (unvalidated)" if a.get("unvalidated") else a.get("scenario_name", "Alert")],
                    "score_label": "Detector confidence", "thumb_path": "", "crop_path": "", "event_id": a.get("alert_id", ""), "scenario_id": sid})
    return sorted(out, key=lambda r: (-r["score"], r["video_id"], r["start"]))


def scanned(video_id: str, sid: int) -> bool:
    """True when scenario `sid` has been run on this source (marker written when a scan job finishes) or already produced an alert for it."""
    if sid in set(store.load("scanned", {}).get(video_id, [])):
        return True
    return any(a.get("video_id") == video_id and int(a.get("scenario_id") or 0) == sid for a in alerts())


def _pets_done(path: str) -> bool:
    """Has the high-resolution cat/dog pass run on this source (ingest stage record), or is the source not yet ingested (the scan waits for it)?"""
    try:
        return "pets" in svc().get_lake().get_stage(str(path))["secondary"]
    except Exception:
        return False


def ensure_scans(query: str, names) -> list:
    """Query-time analysis: when the query names an alert-backed scenario (e.g. 'gun'), queue that scenario's scan for every in-scope source
    that has not been scanned for it yet (a video given during a demo needs no manual scenario selection). Returns the names queued/running."""
    sid = alert_backed_scenario(query)
    lake_only = sid is None
    if lake_only:
        sid = lake_scan_scenario(query)
    if sid is None:
        return []
    started = []
    hidden = hidden_names()
    by = {s["name"]: s for s in sources(probe=False)}
    for n in (names or by):
        s = by.get(n)
        if not s or n in hidden or not os.path.isfile(s["path"]):
            continue
        if (_pets_done(s["path"]) if lake_only else scanned(n, sid)):
            continue
        j = JOBS.get(f"scan:{n}")
        if j and j["status"] in ("queued", "running"):
            started.append(n)
        elif not (j and j["status"] == "failed"):       # a failed scan is not retried on every keystroke
            if start_secondary(s["path"], [sid], alerts=not lake_only):
                started.append(n)
    return started


def _driver_phone_results(video_id: str):
    """Verified driver-phone windows (scenarios/driver_events.py) shaped like search results; None if not computed."""
    from vitasense.scenarios import driver_events
    evs = driver_events.events(video_id)
    if evs is None:
        return None
    v = next((x for x in videos() if x.get("video_id") == video_id), {})
    out = []
    for i, e in enumerate(evs):
        ps, pe = svc().display_window(e["start"], e["end"], float(v.get("duration") or 0) or None)
        out.append({"video_id": video_id, "video_path": v.get("video_path", ""), "class_name": "driver on phone",
                    "start": e["start"], "end": e["end"], "play_start": ps, "play_end": pe, "score": e["score"],
                    "bbox": e["bbox"], "bbox_timeline": e["bbox_timeline"], "badges": ["Driver phone use"],
                    "thumb_path": "", "crop_path": "", "event_id": f"driver51_{i}", "scenario_id": 51})
    return sorted(out, key=lambda r: -r["score"])


def driver_events_ver() -> int:
    try:
        from vitasense.scenarios import driver_events, fall_events, violence_events
        from vitasense.alerts import db_dir
        try:
            am = (db_dir() / "alerts.json").stat().st_mtime      # new weapon alerts must invalidate cached gun searches
        except OSError:
            am = 0.0
        return int((driver_events.version() + fall_events.version() + violence_events.version() + am) * 1000) % 10**9
    except Exception:
        return 0


def source_pack(video_id: str | None) -> str | None:
    rec = store.get_source(video_id) if video_id else None
    return (rec or {}).get("pack") or None


@st.cache_data(show_spinner=False, ttl=5)
def _alerts(path_key: str, mtime: float) -> list:
    from vitasense.alerts import load_alerts
    return load_alerts()


def alerts() -> list:
    from vitasense.alerts import db_dir
    p = db_dir() / "alerts.json"
    try:
        return _alerts(str(p), p.stat().st_mtime)
    except OSError:
        return []


@st.cache_data(show_spinner=False)
def scenarios(include_hidden: bool = False) -> list:
    """Selectable alert types: validated scenarios only (registry gate); include_hidden for chat search."""
    try:
        from vitasense.scenarios import list_scenarios
        return [s for s in list_scenarios(include_hidden=include_hidden) if s.get("status") in ("implemented", "proxy")]
    except Exception:
        return []


# Headline scenarios offered in every Filters menu: label -> (registry ids, name keywords for scenarios added later)
_FILTERS = [("Fire", (11, 45), ("fire",)), ("Smoke", (11, 45), ("smoke",)), ("Night intrusion", (19,), ("night intrusion",)),
            ("Known person", (52,), ("known person",)), ("Stranger", (3,), ("stranger",)),
            ("Person falling", (6, 10), ("fall", "collapse")), ("Fight", (30,), ("fight",)), ("Aggression", (53,), ("aggression",)),
            ("Vandalism", (54,), ("vandal",)), ("Weapon", (27,), ("weapon",)), ("Driver on phone", (51,), ("driver",)),
            ("Loitering", (28,), ("loitering",)), ("Abandoned object", (29,), ("abandoned",))]


def scenario_filters() -> dict:
    """{label: set(scenario ids)} for the Filters menus (only scenarios that exist in the registry)."""
    reg = scenarios(include_hidden=True)
    out: dict = {}
    for label, ids, words in _FILTERS:
        have = {s["id"] for s in reg if s["id"] in ids or any(w in s["name"].lower() for w in words)}
        if have:
            out[label] = have
    return out


def filter_ids(labels) -> set | None:
    """Union of scenario ids for the chosen filter labels (None when nothing is chosen)."""
    if not labels:
        return None
    f = scenario_filters()
    return set().union(*[f.get(x, set()) for x in labels])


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
    """Curated demo sources: demo_sources/videos.txt (path<TAB>scenario ids per line; VITASENSE_SOURCES_LIST overrides)."""
    import json
    lst = Path(os.environ.get("VITASENSE_SOURCES_LIST") or DEMO_DIR / "videos.txt")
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


def hidden_names() -> set:
    """Sources the user removed from the list (Sources > menu > Remove from list): they take no part in search or alerts."""
    return set(store.load("settings", {}).get("hidden", []))


def sources(probe: bool = True) -> list:
    """Curated demo sources (always indexed) + user uploads. Nothing else is listed."""
    lake = {v["video_id"]: v for v in videos()}
    hidden = set(store.load("settings", {}).get("hidden", []))
    with_alerts = {a.get("video_id") for a in alerts()}
    # Curated sources are shown if they have a verified alert or are already indexed in the lake.
    reg: dict = {c["name"]: {**c, "origin": "curated"} for c in curated()
                 if not with_alerts or c["name"] in with_alerts or c["name"] in lake}
    if UPLOAD_DIR.is_dir():
        for p in sorted(UPLOAD_DIR.iterdir()):
            if p.suffix.lower().lstrip(".") in VIDEO_EXT and p.name not in reg:
                reg[p.name] = {"name": p.name, "path": str(p), "title": p.stem, "origin": "upload", "env": ""}
    out = []
    for name, e in reg.items():
        e["scan"] = JOBS.get(f"scan:{name}")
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


def _stages(path: str):
    """{'primary': bool, 'secondary': set} from the lake service, or None if it does not expose stages."""
    try:
        return svc().indexed_stages(path)
    except Exception:
        return None


def start_ingest(path: str) -> bool:
    """Queue the PRIMARY ingest (detect + track + CLIP -> lake) silently in the background. Skips already indexed
    videos. Returns True if queued. No toast / notification: progress is only a subtle badge on the source card."""
    name = Path(path).name
    j = JOBS.get(name)
    if j and j["status"] in ("queued", "running"):
        return False
    stg = _stages(path)
    if stg is not None:
        if stg.get("primary"):
            return False
    else:  # service without stage info: fall back to "same duration already in the lake"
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
                fn = getattr(svc(), "ingest_primary", None) or svc().ingest
                fn(path, progress_cb=cb)
                job["frac"], job["status"] = 1.0, "done"
            except Exception as e:
                job["error"], job["status"] = str(e), "failed"

    threading.Thread(target=run, daemon=True, name=f"ingest-{name}").start()
    return True


_AUTO = {"done": False}


def autostart_primary() -> int:
    """Once per process, when the lake is ready: silently queue primary ingest for every video in the uploads
    (sources) dir that is not yet indexed. Returns the number queued."""
    if _AUTO["done"] or not warm()["ready"]:
        return 0
    _AUTO["done"] = True
    n = 0
    if UPLOAD_DIR.is_dir():
        for p in sorted(UPLOAD_DIR.iterdir()):
            if p.suffix.lower().lstrip(".") in VIDEO_EXT and p.is_file():
                try:
                    n += bool(start_ingest(str(p)))
                except Exception:
                    pass
    return n


# ── per-source scenarios: secondary ingest + scenario analysis ───────────────
SCAN_STATUS = "Indexing / Analysing"


def scan_job(video_id: str):
    return JOBS.get(f"scan:{video_id}")


def _scan_cb(job: dict, lo: float, hi: float):
    def cb(*a, **k):
        try:
            if a and isinstance(a[0], dict):
                t = a[0].get("total_sec") or 0
                f = float(a[0].get("done_sec", 0)) / t if t else None
            elif len(a) >= 2 and isinstance(a[0], str):      # run_for_video: (stage, fraction, message)
                f = float(a[1])
                if len(a) > 2 and isinstance(a[2], str) and a[2]:
                    job["msg"] = a[2]
            elif a:
                f = float(a[0])
            else:
                f = None
            if f is not None:
                job["frac"] = lo + (hi - lo) * max(0.0, min(f, 1.0))
            if len(a) > 1 and isinstance(a[1], str):
                job["msg"] = a[1]
        except (TypeError, ValueError):
            pass
    return cb


def start_secondary(path: str, scenario_ids, alerts: bool = True) -> bool:
    """Background job: ingest_secondary(only the detectors the scenarios need) then run_for_video (writes alerts).
    Waits for the video's primary ingest first. False if a scan for this video is already queued/running."""
    name = Path(path).name
    key = f"scan:{name}"
    j = JOBS.get(key)
    if j and j["status"] in ("queued", "running"):
        return False
    ids = sorted({int(i) for i in scenario_ids})
    job = {"path": path, "status": "queued", "frac": 0.0, "error": "", "t0": time.time(), "msg": SCAN_STATUS}
    JOBS[key] = job

    def run():
        while (JOBS.get(name) or {}).get("status") in ("queued", "running"):
            time.sleep(0.5)                       # primary first (tracklets are the input of the secondary stage)
        with _SEM:
            job["status"] = "running"
            try:
                from vitasense import scenarios as S
                from vitasense.scenarios import packs
                # ingest_secondary wants {detector: bool}; the weapon scenario runs its own fine-tuned detector from the video (run_for_video),
                # so the legacy lake 'weapon' specialist (junk 'weapon' tracks, full extra pass) is not run for it
                dets = {d: True for d in packs.detectors_for(ids) if d != "weapon"}
                if dets:
                    svc().ingest_secondary(path, scenarios=ids, enabled_detectors=dets, progress_cb=_scan_cb(job, 0.0, 0.6))
                if alerts:       # a lake-only scan (cat/dog pass for a pet query) feeds search rows, not alerts
                    S.run_for_video(path, ids, progress_cb=_scan_cb(job, 0.6, 1.0))
                if 51 in ids:
                    from vitasense.scenarios import driver_events
                    driver_events.compute(path)
                if 6 in ids:
                    from vitasense.scenarios import fall_events
                    fall_events.compute(path)
                if {30, 53, 54} & set(ids):
                    from vitasense.scenarios import violence_events
                    violence_events.compute(path)
                sc = store.load("scanned", {})
                sc[name] = sorted(set(sc.get(name, [])) | set(ids))
                store.save("scanned", sc)
                job["frac"], job["status"] = 1.0, "done"
                _alerts.clear()
            except Exception as e:
                job["error"], job["status"] = str(e), "failed"

    threading.Thread(target=run, daemon=True, name=f"scan-{name}").start()
    return True


def save_source_scenarios(video_id: str, path: str, pack: str, ids) -> None:
    """Persist the selection for this source and (if any scenario is selected) start the secondary job."""
    store.save_source(video_id, pack, ids)
    if ids:
        start_secondary(path, ids)


def validated_scenarios() -> list:
    """Selectable scenarios: validated ones plus those allowed to alert as 'unvalidated' (scenarios.enabled.is_alerting);
    entries carry `unvalidated` so the pickers can label them."""
    try:
        from vitasense.scenarios import enabled
        return [{**s, "unvalidated": not enabled.is_enabled(s["id"])} for s in scenarios(include_hidden=True) if enabled.is_alerting(s["id"])]
    except Exception:
        return []


def packs() -> dict:
    try:
        from vitasense.scenarios import packs as P
        return dict(P.PACKS)
    except Exception:
        return {}


def pack_label(name: str) -> str:
    return str(name).replace("_", " ").capitalize()


def pack_scenarios(name: str) -> list:
    try:
        from vitasense.scenarios import packs as P
        return list(P.scenarios_for_pack(name))
    except Exception:
        return list(packs().get(name, []))


def selected_scenarios(video_id: str):
    """Scenario ids chosen for this source, or None if the source was never configured (= no filter)."""
    rec = store.get_source(video_id)
    return None if rec is None else set(rec.get("scenarios") or [])


def label(name: str) -> str:
    """Display name: the only wording for loitering is 'Loitering' (never 'suspicious')."""
    import re
    n = str(name or "")
    if re.search("suspicious", n, re.I):
        n = re.sub(r"(?i)suspicious\s*", "", n).strip().capitalize() or "Loitering"
    return n


def reason(a: dict) -> str:
    return a.get("reason") or a.get("vlm_reason") or ""


# ── known people / stranger check ────────────────────────────────────────────
_STRANGER_SEM = threading.Semaphore(1)       # concurrency 1 like ingest (8 GB machine)


def gallery_of(video_id: str) -> str | None:
    try:
        from vitasense.lake import gallery as G
        return G.gallery_for(video_id)
    except Exception:
        return None


def n_known(video_id: str) -> int:
    try:
        from vitasense.lake import gallery as G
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
                from vitasense.scenarios import stranger_check
                stranger_check.run_check(path, vid, progress=cb)
                job["frac"], job["status"] = 1.0, "done"
            except Exception as e:
                job["error"], job["status"] = str(e), "failed"
            finally:
                try:
                    from vitasense.detectors import faces
                    faces.free()
                except Exception:
                    pass

    threading.Thread(target=run, daemon=True, name=f"stranger-{vid}").start()
    return True


def stranger_job(video_id: str):
    return JOBS.get(f"stranger:{video_id}")


def stranger_run(video_id: str):
    try:
        from vitasense.scenarios import stranger_check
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
