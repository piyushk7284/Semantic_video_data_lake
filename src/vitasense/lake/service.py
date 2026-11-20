"""Thin service facade over the semantic video lake (the API the Web UI codes against).

Public functions (stable signatures)
------------------------------------
    search(query, video_id=None, min_rel=50.0, limit=12) -> list[dict]
    list_videos() -> list[dict]
    ingest_primary(path, progress_cb=None) -> dict          # YOLO + ByteTrack + CLIP -> LanceDB only
    ingest_secondary(path, scenarios=None, enabled_detectors=None, progress_cb=None) -> dict
                                                            # ONLY the specialists / post detectors required
    indexed_stages(path) -> {"primary": bool, "secondary": set[str]}
    ingest(path, progress_cb=None) -> dict                  # primary + secondary(all); compatibility wrapper
    get_event(event_id) -> dict | None
    get_lake() / configure(db_path=..., crops_dir=...)   (advanced)

Event dict schema (all JSON-serializable)
-----------------------------------------
    event_id        str    deterministic 12-hex id (sha1 of video_id|track_id|start_ts)
    video_id        str    exact-match key == basename of the video file
    video_path      str    path used at ingest
    start, end      float  seconds (merged temporal window)
    score           float  relevance 0-100 (0 for get_event())
    class_name      str
    badges          list[str]  e.g. ["Fire / Smoke", "Fall Alert"]
    scenario_id     int|None   matched scenario id (search only)
    scenario_ids    list[int]
    scenario_name   str
    bbox            [x1,y1,x2,y2] normalised 0-1
    bbox_timeline   list[{"start_ts","end_ts","bbox":[..],"label","track_id"[,"placeholder":true]}]
                    Boxes of ONE object only (the best-scoring track of the event, same class as
                    class_name); merged windows never mix classes/tracks. Stored with up to 120
                    per-frame samples per tracklet (consecutive entries are contiguous within
                    ~1.5s so the UI can interpolate). Entries with "placeholder": true carry a
                    fake [0.2,0.2,0.8,0.8] box and must NOT be drawn. Legacy rows lacking
                    label/track_id are filled lazily on read (no migration needed).
    crop_path       str    evidence crop jpg (<=384px)
    thumb_path      str    small full-frame scene thumbnail jpg ("" if none)
    track_id        int
    detail          str    human readable attribute detail ("" if none)
    relevance       float  CLIP-based relevance 0-100 (same value as `score`; 0 for get_event())

Env: VITASENSE_LAKE_DB / VITASENSE_LAKE_CROPS (legacy VITASENSE_LAKE_DB / VITASENSE_LAKE_CROPS) set the default db
path / crops dir.

search() performs retrieval + CLIP rerank only; no video decoding, YOLO or VLM calls happen at query time.
(The VLM `verify` option, `verify_event` and the `verification` event field were removed.)

Stages: PRIMARY = YOLO+ByteTrack+CLIP tracklets (instant, on upload). SECONDARY = specialist models
(hazard/weapon/pose/ppe) and whole-file post detectors (gunshot/intrusion), run lazily for only what the
selected scenarios need, on top of the primary rows (no YOLO/ByteTrack redo), idempotent.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

from vitasense.lake.ids import make_event_id, make_video_id

logger = logging.getLogger("lake.service")

_LOCK = threading.RLock()
_LAKE = None
# Defaults honour env VITASENSE_LAKE_DB / VITASENSE_LAKE_CROPS (unset -> legacy defaults).
from vitasense import config as _cfg  # noqa: E402
_CFG = {"db_path": _cfg.env("VITASENSE_LAKE_DB", None, ("VITASENSE_LAKE_DB",)) or "./vitasense_lancedb",
        "crops_dir": _cfg.env("VITASENSE_LAKE_CROPS", None, ("VITASENSE_LAKE_CROPS",)) or "./lake_crops"}


def configure(db_path: Optional[str] = None, crops_dir: Optional[str] = None) -> None:
    """Override storage locations (resets the cached lake instance)."""
    global _LAKE
    with _LOCK:
        if db_path:
            _CFG["db_path"] = str(db_path)
        if crops_dir:
            _CFG["crops_dir"] = str(crops_dir)
        _LAKE = None


def get_lake():
    """Lazily-created process-wide SemanticVideoDataLake."""
    global _LAKE
    with _LOCK:
        if _LAKE is None:
            from vitasense.lake.data_lake import SemanticVideoDataLake
            _LAKE = SemanticVideoDataLake(db_path=_CFG["db_path"], crops_dir=_CFG["crops_dir"])
        return _LAKE


def _jsonable(v: Any) -> Any:
    try:
        import numpy as np
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
    except Exception:
        pass
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, float) and v != v:
        return None
    return v


def _badges(r: dict) -> list:
    out = []
    sb = str(r.get("scenario_badge") or "").strip()
    if sb:
        out.append(sb)
    for key, label in (("threat_tag", "Weapon"), ("pose_tag", None), ("ppe_tag", "PPE"),
                       ("event_tag", None), ("gunshot_tag", "Gunshot"), ("intrusion_tag", "Intrusion")):
        val = str(r.get(key) or "").strip()
        if not val:
            continue
        txt = val.replace("_", " ").title() if label is None else f"{label}: {val.replace('_', ' ')}" if key != "threat_tag" else f"Weapon: {val}"
        if txt not in out:
            out.append(txt)
    return out


def row_to_event(r: dict) -> dict:
    """Convert a lake row / search result into the documented event dict."""
    vp = str(r.get("video_path") or "")
    vid = str(r.get("video_id") or make_video_id(vp))
    start = float(r.get("start_ts", r.get("start", 0.0)) or 0.0)
    end = float(r.get("end_ts", r.get("end", start)) or start)
    tl = r.get("bbox_timeline") or []
    if isinstance(tl, str):
        try:
            tl = json.loads(tl)
        except Exception:
            tl = []
    from vitasense.lake.data_lake import normalize_timeline
    tl = normalize_timeline({"bbox_timeline": tl, "track_id": r.get("track_id", 0), "class_name": r.get("class_name")})
    sid = r.get("scenario_id")
    ev = {
        "event_id": str(r.get("event_id") or make_event_id(vid, r.get("track_id", 0) or 0, start)),
        "video_id": vid,
        "video_path": vp,
        "start": start,
        "end": end,
        "score": float(r.get("relevance_score", 0.0) or 0.0),
        "class_name": str(r.get("class_name") or ""),
        "badges": _badges(r),
        "scenario_id": sid,
        "scenario_ids": [sid] if sid is not None else [],
        "scenario_name": str(r.get("scenario_name") or ""),
        "bbox": [float(x) for x in (list(r["bbox"]) if r.get("bbox") is not None and len(r["bbox"]) >= 4 else [0.2, 0.2, 0.8, 0.8])],
        "bbox_timeline": tl,
        "crop_path": str(r.get("crop_path") or ""),
        "thumb_path": str(r.get("thumb_path") or ""),
        "track_id": int(r.get("track_id", 0) or 0),
        "detail": str(r.get("attribute_detail") or ""),
        "also": [str(c) for c in (r.get("also") or [])],
        "relevance": float(r.get("relevance_score", 0.0) or 0.0),
    }
    return _jsonable(ev)


from vitasense import tuning as _tuning

_T = _tuning.section("display")      # thresholds: vitasense/tuning.json
DISPLAY_PAD = _T["display_pad"]   # seconds of context on each side of a clip
DISPLAY_MIN_LEN = _T["display_min_len"]   # shortest clip we show
SEARCH_MIN_DUR = _T["search_min_dur"]   # default minimum merged event length for search (alerts use 0)


def display_window(start: float, end: float, video_dur: Optional[float] = None,
                   pad: float = DISPLAY_PAD, min_len: float = DISPLAY_MIN_LEN) -> tuple:
    """(start, end) to PLAY for an event: padded each side, at least `min_len` long, clamped to [0, video_dur].
    Short events are centred; when a bound is hit the window slides to keep the length."""
    s, e = float(start), max(float(end), float(start))
    s, e = s - pad, e + pad
    if e - s < min_len:
        mid = (s + e) / 2.0
        s, e = mid - min_len / 2.0, mid + min_len / 2.0
    if s < 0:
        e, s = e - s, 0.0
    if video_dur and video_dur > 0:
        if e > video_dur:
            s, e = max(0.0, s - (e - video_dur)), float(video_dur)
    return round(s, 2), round(e, 2)


@lru_cache(maxsize=256)
def _video_dur(path: str) -> float:
    try:
        return _duration(path) if path and os.path.isfile(path) else 0.0
    except Exception:
        return 0.0


def search(query: str, video_id: Optional[str] = None, min_rel: float = 50.0, limit: int = 12,
           min_dur: float = SEARCH_MIN_DUR, label_pack: Optional[str] = None) -> list:
    """Search events. `min_dur` drops merged events shorter than that many seconds (alerts pass 0).
    `label_pack` (per-source pack id; default env VITASENSE_LABEL_PACK) selects the label allow-list.
    Each event also carries play_start/play_end: the padded, min-length, clamped display window."""
    lake = get_lake()
    rows = lake.search_lake(query=query, limit=limit, video_id=video_id, min_relevance=min_rel, min_dur=min_dur,
                            label_pack=label_pack)
    out = []
    for r in rows:
        ev = row_to_event(r)
        if drop_scenario_ghost(ev):
            continue
        ev["play_start"], ev["play_end"] = display_window(ev["start"], ev["end"], _video_dur(ev["video_path"]))
        out.append(ev)
    return clamp_play_windows(out)


def clamp_play_windows(events: list) -> list:
    """Padding and the minimum clip length must not make the played clips of one video overlap even though the events themselves
    do not: between two neighbouring events the boundary is at most the midpoint of the gap between them."""
    by_video: dict = {}
    for ev in events:
        by_video.setdefault(ev.get("video_id"), []).append(ev)
    for evs in by_video.values():
        evs.sort(key=lambda e: (e["start"], e["end"]))
        for a, b in zip(evs, evs[1:]):
            if a["play_end"] > b["play_start"]:
                cut = max(a["end"], min(b["start"], (a["end"] + b["start"]) / 2.0))
                a["play_end"] = min(a["play_end"], round(cut, 2))
                b["play_start"] = max(b["play_start"], round(cut, 2))
    return events


PERSON_SCENARIOS = {19}   # night intrusion: the subject is a moving person; other classes / static false boxes are not results


def _box_iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def static_ghost(ev: dict, max_dur: float = 8.0, min_iou: float = 0.7) -> bool:
    """A short event whose person box never moves (every pair of boxes overlaps IoU >= min_iou) is a detector ghost
    (bush, post, shadow), not an intruder. Real people move or last longer than max_dur."""
    if float(ev.get("end", 0)) - float(ev.get("start", 0)) > max_dur:
        return False
    boxes = [t["bbox"] for t in (ev.get("bbox_timeline") or []) if t.get("bbox") and len(t["bbox"]) >= 4]
    if len(boxes) < 2:
        return False
    return all(_box_iou(a, b) >= min_iou for i, a in enumerate(boxes) for b in boxes[i + 1:])


def drop_scenario_ghost(ev: dict) -> bool:
    """True when a scenario-matched event must not be shown (see PERSON_SCENARIOS)."""
    try:
        if int(ev.get("scenario_id") or 0) not in PERSON_SCENARIOS:
            return False
    except (TypeError, ValueError):
        return False
    return str(ev.get("class_name", "")).lower() != "person" or static_ghost(ev)


def list_videos() -> list:
    """[{video_id, video_path, duration, n_events, classes, thumb_path}] for ingested videos."""
    return get_lake().list_videos()


def _duration(path) -> float:
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / max(fps, 1.0)
    cap.release()
    return float(total)


def indexed_stages(path: str) -> dict:
    """{'primary': bool, 'secondary': set[str]} - which ingest stages are complete for this video.
    secondary entries are drawn from hazard, weapon, pose, ppe, gunshot, intrusion. Videos indexed before
    stage tracking are inferred (rows reach the end of the file -> primary done and all secondary done)."""
    lake = get_lake()
    st = lake.get_stage(str(path), duration=_duration(path) or None)
    return {"primary": bool(st["primary"]), "secondary": set(st["secondary"])}


def _cb(progress_cb, **base):
    def call(info: dict):
        if progress_cb:
            try:
                progress_cb({**base, **info})
            except Exception:
                logger.exception("progress_cb failed")
    return call


def ingest_primary(path: str, progress_cb: Optional[Callable[[dict], None]] = None) -> dict:
    """PRIMARY stage only: YOLO + ByteTrack + CLIP -> tracklet rows (no specialist models, no post detectors).
    Resumes a partial ingest from the last committed chunk, skips when complete (idempotent).
    progress_cb receives {"done_sec","total_sec","chunk_idx","is_last","video_id","stage":"primary"}."""
    lake = get_lake()
    total = _duration(path)
    vid = make_video_id(path)
    st = lake.get_stage(str(path), duration=total or None)
    if st["primary"]:
        return {"video_id": vid, "video_path": str(path), "duration": total, "num_tracklets": 0, "skipped": True,
                "stage": "primary"}
    start_from = float(st["primary_done_sec"]) if st["primary_done_sec"] else 0.0
    emit = _cb(progress_cb, video_id=vid, total_sec=total, stage="primary")
    n = 0
    only_objects = {"objects": True, "hazard": False, "weapon": False, "pose": False, "ppe": False,
                    "gunshot": False, "intrusion": False}
    for info in lake.ingest_video_stream(video_path=str(path), chunk_duration_sec=20.0, camera_id="CAM_01",
                                         start_from_sec=start_from, enabled_detectors=only_objects, run_post=False):
        n += int(info.get("num_records", 0) or 0)
        emit({"chunk_idx": info.get("chunk_idx", 0), "done_sec": info.get("end_sec", 0.0),
              "is_last": bool(info.get("is_last"))})
        if info.get("is_last"):
            break
    return {"video_id": vid, "video_path": str(path), "duration": total, "num_tracklets": n, "skipped": False,
            "stage": "primary"}


def detectors_for_scenarios(scenarios) -> set:
    """Scenario ids -> lake secondary detector names (hazard/weapon/pose/ppe/gunshot/intrusion), from each
    scenario's required observation passes (SPECS[sid].passes); unknown ids are ignored."""
    out: set = set()
    try:
        from vitasense.scenarios.specs import SPECS
        from vitasense.scenarios.registry import SCENARIOS
    except Exception:
        return out
    pmap = {"fire": "hazard", "weapon": "weapon", "pose": "pose", "ppe": "ppe"}
    for sid in scenarios or []:
        try:
            sid = int(sid)
        except Exception:
            continue
        sp = SPECS.get(sid)
        for p in (sp.passes if sp else ()):
            if p in pmap:
                out.add(pmap[p])
        tag = str((SCENARIOS.get(sid) or {}).get("tag") or "")
        if tag == "gunshot_flash" or (sp and "audio" in sp.needs and sid == 36):
            out.add("gunshot")
        if tag == "night_intrusion":
            out.add("intrusion")
        if tag == "pet_monitoring":
            out.add("pets")
    return out


def ingest_secondary(path: str, scenarios=None, enabled_detectors: Optional[dict] = None,
                     progress_cb: Optional[Callable[[dict], None]] = None) -> dict:
    """SECONDARY stage: add ONLY the specialist rows (hazard/weapon/pose/ppe) and post detectors
    (gunshot/intrusion) that are required and not yet indexed, on top of the primary rows. Needs the primary
    stage (run first if missing). Never redoes primary work; calling again with the same arguments is a no-op.

    Selection: `enabled_detectors` ({name: bool}) wins; else the detectors needed by `scenarios` (ids, via
    detectors_for_scenarios); else (both None) everything available (the old all-in-one behaviour)."""
    lake = get_lake()
    total = _duration(path)
    vid = make_video_id(path)
    if enabled_detectors is not None:
        want = {k for k, v in enabled_detectors.items() if v and k in lake.ALL_SECONDARY}
    elif scenarios is not None:
        want = detectors_for_scenarios(scenarios)
    else:
        want = {n for n in lake.SPECIALISTS if lake.specialist_available(n)} | {"gunshot", "intrusion"}
    st = lake.get_stage(str(path), duration=total or None)
    if not st["primary"]:
        ingest_primary(path, progress_cb)
        st = lake.get_stage(str(path), duration=total or None)
    todo = want - set(st["secondary"])
    out = {"video_id": vid, "video_path": str(path), "duration": total, "requested": sorted(want),
           "ran": [], "skipped": not todo, "stage": "secondary", "new_rows": 0, "tagged_rows": 0}
    if not todo:
        return out
    emit = _cb(progress_cb, video_id=vid, total_sec=total, stage="secondary")
    specs = [n for n in lake.SPECIALISTS if n in todo]
    if specs:
        res = lake.ingest_specialists(str(path), specs, progress_cb=emit)
        out["ran"] += res["ran"]
        out["new_rows"] += res["new_rows"]
        out["tagged_rows"] += res["tagged_rows"]
        # a requested specialist whose weights are missing is not retried forever: record as attempted-unavailable
        for n in set(specs) - set(res["ran"]):
            logger.warning(f"specialist '{n}' unavailable for {vid}; skipped")
    for kind in ("gunshot", "intrusion"):
        if kind in todo:
            emit({"done_sec": total, "phase": kind})
            lake.run_post_detector(str(path), kind)
            out["ran"].append(kind)
    lake.finalize_ingest(optimize=True)
    emit({"done_sec": total, "is_last": True})
    return out


def ingest(path: str, progress_cb: Optional[Callable[[dict], None]] = None) -> dict:
    """Compatibility wrapper: primary + secondary(all available). progress_cb as in ingest_primary."""
    res = ingest_primary(path, progress_cb)
    ingest_secondary(path)  # silent: progress_cb reflects the primary stage only
    return res


def get_event(event_id: str) -> Optional[dict]:
    row = get_lake().get_event_row(event_id)
    return None if row is None else row_to_event(row)
