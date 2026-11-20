#!/usr/bin/env python
"""End-to-end fire (id 11) / explosion (id 38) check on every demo_sources clip with the CURRENT calibration:
rule -> persistence/gates -> CLIP verifier, in an isolated cache. Prints every candidate and whether it would alert.
Only locker_room_fire_315s.mp4 contains real fire; anything published elsewhere is a false alarm.

    PYTHONPATH=src scripts/heavy.sh .venv/bin/python scripts/eval_fire_demo.py [--ids 11 38]
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("EVAL_CACHE", str(ROOT / "evals" / "results" / "_cache" / "demo_fire"))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_pipeline as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ids", nargs="+", type=int, default=[11])
a = ap.parse_args()
E.REFRESH = True
rows = ["| clip | id | candidates | published alerts |", "|---|---|---|---|"]
for sid in a.ids:
    for vp in sorted((ROOT / "demo_sources").glob("*.mp4")):
        c = E.run_video_candidates(sid, dict(video=str(vp)))
        pub = [x for x in c["cands"] if x.get("published")]
        f = lambda xs: ", ".join(f"{x['start']:.0f}-{x['end']:.0f}s ({x.get('score', 0):.2f})" for x in xs[:5])
        rows.append(f"| {vp.name} | {sid} | {len(c['cands'])} | {len(pub)} {f(pub)} |")
        print(rows[-1], flush=True)
(ROOT / "evals" / "results" / "fire_demo_pipeline.md").write_text(
    "# Demo clips through the real pipeline (current calibration)\n\nOnly locker_room_fire_315s.mp4 has fire.\n\n" + "\n".join(rows) + "\n")
