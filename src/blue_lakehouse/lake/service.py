"""Thin service facade over the semantic video lake (the API the Web UI codes against).

Public functions (stable signatures)
------------------------------------
    search(query, video_id=None, min_rel=50.0, limit=12, verify=False) -> list[dict]
    list_videos() -> list[dict]
    ingest(path, progress_cb=None) -> dict
    get_event(event_id) -> dict | None
    verify_event(event_id, scenario=None) -> dict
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
    verification    dict|None  {"is_match": bool, "confidence": float, "verdict": str,
                                "query": str, "model": str, "cached": bool} or None

Env: BLUE_LAKE_DB / BLUE_LAKE_CROPS set the default db path / crops dir.

search() performs retrieval + heuristic rerank only; no video decoding, YOLO or
VLM calls happen at query time (verify=True runs the VLM on the top results).
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from blue_lakehouse.lake.ids import make_event_id, make_video_id

logger = logging.getLogger("lake.service")

_LOCK = threading.RLock()
_LAKE = None
# Defaults honour env BLUE_LAKE_DB / BLUE_LAKE_CROPS (unset -> legacy defaults).
_CFG = {"db_path": os.environ.get("BLUE_LAKE_DB") or "./blue_lancedb",
        "crops_dir": os.environ.get("BLUE_LAKE_CROPS") or "./lake_crops"}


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
            from blue_lakehouse.lake.data_lake import SemanticVideoDataLake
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


def row_to_event(r: dict, verification: Optional[dict] = None) -> dict:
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
    from blue_lakehouse.lake.data_lake import normalize_timeline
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
        "verification": verification if verification is not None else r.get("verification"),
    }
    return _jsonable(ev)


def search(query: str, video_id: Optional[str] = None, min_rel: float = 50.0,
           limit: int = 12, verify: bool = False) -> list:
    lake = get_lake()
    rows = lake.search_lake(
        query=query, limit=limit, video_id=video_id, min_relevance=min_rel,
        verify_top_k=(min(limit, 8) if verify else 0),
    )
    return [row_to_event(r) for r in rows]


def list_videos() -> list:
    """[{video_id, video_path, duration, n_events, classes, thumb_path}] for ingested videos."""
    return get_lake().list_videos()


def ingest(path: str, progress_cb: Optional[Callable[[dict], None]] = None) -> dict:
    """Ingest a video in chunks. progress_cb receives {"done_sec","total_sec","chunk_idx","is_last","video_id"}."""
    lake = get_lake()
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / max(fps, 1.0)
    cap.release()
    vid = make_video_id(path)
    n = 0
    start_from = lake.get_max_indexed_timestamp(video_path=str(path))
    if total and start_from >= total - 1.5:
        return {"video_id": vid, "video_path": str(path), "duration": total, "num_tracklets": 0, "skipped": True}
    for info in lake.ingest_video_stream(video_path=str(path), chunk_duration_sec=20.0,
                                         camera_id="CAM_01", start_from_sec=start_from):
        n += int(info.get("num_records", info.get("num_tracklets", 0)) or 0)
        if progress_cb:
            try:
                progress_cb({"video_id": vid, "total_sec": total, "chunk_idx": info.get("chunk_idx", 0),
                             "done_sec": info.get("end_sec", info.get("processed_sec", 0.0)),
                             "is_last": bool(info.get("is_last"))})
            except Exception:
                logger.exception("progress_cb failed")
        if info.get("is_last"):
            break
    lake.finalize_ingest()
    return {"video_id": vid, "video_path": str(path), "duration": total, "num_tracklets": n, "skipped": False}


def get_event(event_id: str) -> Optional[dict]:
    row = get_lake().get_event_row(event_id)
    if row is None:
        return None
    ver = get_lake().verification_store.get(event_id)
    return row_to_event(row, verification=ver)


def verify_event(event_id: str, scenario: Optional[str] = None) -> dict:
    """Run (or fetch cached) VLM verification for an event. Returns the verification dict
    {"is_match","confidence","verdict","query","model","cached"} (or {"error": ...})."""
    return get_lake().verify_event(event_id, scenario=scenario)
