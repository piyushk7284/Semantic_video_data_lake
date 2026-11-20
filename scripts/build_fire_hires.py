#!/usr/bin/env python
"""Build evals/datasets/fire_hires.jsonl: hi-res (>= 480 p) real flame/smoke footage from Wikimedia Commons (CC0 / CC BY, see
eval_data/fire_hires/sources.json), video-level positives (whole clip, coarse). Negatives are the hi-res normal.jsonl videos that the
alerts eval adds automatically. Clips listed in EXCLUDE were rejected after looking at their frames (no fire visible).

    PYTHONPATH=src .venv/bin/python scripts/build_fire_hires.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals" / "datasets"))
import cv2  # noqa: E402

from schema import split_for  # noqa: E402

SRC = ROOT / "eval_data" / "fire_hires"
EXCLUDE: set = set()
MIN_DUR = 12.0          # the fire rule needs >= ~11.9 s inside one shot (dev-fit duration gate): shorter clips cannot be alerted by design
FLAME_HINT = ("Brand", "brand", "Eastbourne", "Bus_Fire", "Veok", "FELLE", "Kerkbrand", "veembrand", "explosie")


def main():
    meta = json.loads((SRC / "sources.json").read_text())
    out = []
    for m in meta:
        if m["file"] in EXCLUDE or not (SRC / m["file"]).exists():
            continue
        cap = cv2.VideoCapture(str(SRC / m["file"]))
        fps, n = cap.get(cv2.CAP_PROP_FPS) or 25.0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        dur = round(n / fps, 2) if n else 0.0
        if dur < MIN_DUR:
            continue
        rel = f"eval_data/fire_hires/{m['file']}"
        out.append(dict(video=rel, scenario="fire", negative=False, intervals=[dict(start=0.0, end=max(dur - 0.5, 1.0), label="fire")], split=split_for(rel),
                        fps=round(fps, 2), duration=dur, source=f"Wikimedia Commons fire video ({m['title']})", licence=f"{m['lic']} (Wikimedia Commons)",
                        coarse=True, kind="flame" if any(h in m["file"] for h in FLAME_HINT) else "smoke", notes=f"{m['w']}x{m['h']}; whole-clip label (video-level)"))
    (ROOT / "evals" / "datasets" / "fire_hires.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n")
    print(len(out), "records;", sum(r["split"] == "dev" for r in out), "dev /", sum(r["split"] == "test" for r in out), "test")


if __name__ == "__main__":
    main()
