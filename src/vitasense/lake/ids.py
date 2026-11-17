"""Stable identifier helpers shared by ingest, search and the service facade."""
from __future__ import annotations

import hashlib
from pathlib import Path


def make_video_id(video_path: str) -> str:
    """Exact-match video key: the file basename (stable across dirs/symlinks)."""
    return Path(str(video_path or "")).name


def make_event_id(video_id: str, track_id, start_ts) -> str:
    """Deterministic 12-hex event id from (video_id, track_id, start_ts)."""
    raw = f"{video_id}|{int(track_id)}|{round(float(start_ts or 0.0), 2):.2f}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
