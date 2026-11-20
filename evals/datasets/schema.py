"""Unified eval-dataset schema + validator.

One JSONL file per scenario at evals/datasets/<scenario>.jsonl, one line per video.

Required: video, scenario, negative, intervals, split, fps, duration, source, licence
Optional: bboxes (MOT-format gt path), queries ([{text, intervals:[[s,e]]}]),
          coarse (bool: interval is an approximation), needs_review (bool), notes (str), media ("video"|"audio")

CLI:  python evals/datasets/schema.py [files...]   (default: every evals/datasets/*.jsonl)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Iterable, List

SCENARIOS = ["fall", "fire", "explosion", "weapon", "burglary_intrusion", "robbery_assault", "fight", "loitering_dwell",
             "person_vehicle", "vandalism", "crowd_count", "abandoned_object", "cry_glass_audio", "normal", "road_accident"]
SPLITS = ("dev", "test")
REQUIRED = {"video": str, "scenario": str, "negative": bool, "intervals": list, "split": str, "fps": (int, float),
            "duration": (int, float), "source": str, "licence": str}
OPTIONAL = {"bboxes": str, "queries": list, "coarse": bool, "needs_review": bool, "notes": str, "media": str}
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def split_for(video: str) -> str:
    """Deterministic ~50/50 dev/test split from the video file name (never splits one source video)."""
    h = hashlib.md5(os.path.basename(video).encode()).hexdigest()
    return "dev" if int(h[:8], 16) % 2 == 0 else "test"


def frames_to_sec(frame: float, fps: float) -> float:
    return round(float(frame) / float(fps), 3)


def validate_record(r: dict, expect_scenario: str | None = None, check_exists: bool = False) -> List[str]:
    errs: List[str] = []
    for k, t in REQUIRED.items():
        if k not in r:
            errs.append(f"missing '{k}'")
        elif not isinstance(r[k], t) or (t is bool and not isinstance(r[k], bool)):
            errs.append(f"'{k}' has wrong type {type(r[k]).__name__}")
    for k, t in OPTIONAL.items():
        if k in r and not isinstance(r[k], t):
            errs.append(f"'{k}' has wrong type {type(r[k]).__name__}")
    if errs:
        return errs
    if r["scenario"] not in SCENARIOS:
        errs.append(f"unknown scenario '{r['scenario']}'")
    if expect_scenario and r["scenario"] != expect_scenario:
        errs.append(f"scenario '{r['scenario']}' in file for '{expect_scenario}'")
    if r["split"] not in SPLITS:
        errs.append(f"bad split '{r['split']}'")
    elif r["split"] != split_for(r["video"]):
        errs.append("split does not match deterministic hash of video name")
    if r["fps"] < 0 or (r["fps"] == 0 and r.get("media") != "audio"):
        errs.append("fps must be > 0 (0 allowed only for media=audio)")
    if r["duration"] < 0:
        errs.append("duration < 0")
    if r["negative"] and r["intervals"]:
        errs.append("negative video must have no intervals")
    if os.path.isabs(r["video"]):
        errs.append("video path must be relative to repo root")
    for iv in r["intervals"]:
        if not (isinstance(iv, dict) and {"start", "end", "label"} <= set(iv)):
            errs.append(f"bad interval {iv}")
            continue
        if not (0 <= iv["start"] <= iv["end"]):
            errs.append(f"interval start/end invalid {iv}")
        elif r["duration"] and iv["end"] > r["duration"] + 1.0:
            errs.append(f"interval end {iv['end']} beyond duration {r['duration']}")
    for q in r.get("queries", []) or []:
        if not (isinstance(q, dict) and isinstance(q.get("text"), str)
                and all(isinstance(x, list) and len(x) == 2 and x[0] <= x[1] for x in q.get("intervals", []))):
            errs.append(f"bad query {str(q)[:60]}")
    if check_exists and not os.path.exists(os.path.join(REPO_ROOT, r["video"])):
        errs.append(f"video not found: {r['video']}")
    return errs


def validate(path: str, check_exists: bool = False) -> List[str]:
    """Validate a scenario JSONL file; returns a list of 'file:line: message' errors (empty = valid)."""
    scen = os.path.splitext(os.path.basename(path))[0]
    errs: List[str] = []
    seen = set()
    with open(path) as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception as e:  # noqa: BLE001
                errs.append(f"{path}:{i}: invalid JSON ({e})")
                continue
            for m in validate_record(r, scen if scen in SCENARIOS else None, check_exists):
                errs.append(f"{path}:{i}: {m}")
            if r.get("video") in seen:
                errs.append(f"{path}:{i}: duplicate video {r.get('video')}")
            seen.add(r.get("video"))
    return errs


def load(path: str) -> list:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argv: Iterable[str]) -> int:
    files = list(argv) or sorted(os.path.join(os.path.dirname(__file__), f) for f in os.listdir(os.path.dirname(__file__))
                                 if f.endswith(".jsonl"))
    bad = 0
    for p in files:
        e = validate(p, check_exists=True)
        print(f"{os.path.basename(p)}: {'OK' if not e else str(len(e)) + ' errors'}")
        for m in e[:10]:
            print("  ", m)
        bad += len(e)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
