#!/usr/bin/env python
"""Repair a lake built before specialist rows were tied to verified persons.

    PYTHONPATH=src .venv/bin/python scripts/repair_specialist_orphans.py --db demo_lancedb_stitched --crops demo_lancedb_crops [--dry-run] [--video NAME ...]

Orphan rows made by the specialists (track ids: weapon 60001+, pose 70001+, ppe 80001+) are deleted: weapons and PPE are attributes of a
person (never rows of their own), and pose-only 'person' boxes are re-created by re-running the pose specialist, which now needs the primary
detector to confirm a person (lake/data_lake.py _pose_box_is_person). Hazard (fire/smoke) rows are independent objects and are left alone."""
import argparse, os, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True)
ap.add_argument("--crops", default="demo_lancedb_crops")
ap.add_argument("--video", nargs="*", default=[])
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
os.environ["VITASENSE_LAKE_DB"], os.environ["VITASENSE_LAKE_CROPS"] = a.db, a.crops
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import lancedb
from vitasense.lake.service import get_lake

from vitasense import tuning
RANGES = {n: tuning.spec_id_range(n) for n in ("weapon", "pose", "ppe")}
df = lancedb.connect(a.db).open_table("video_tracklets").to_pandas()
lake = get_lake()
for vid in sorted(df.video_id.unique()):
    if a.video and vid not in a.video:
        continue
    d = df[df.video_id == vid]
    n = {k: int(((d.track_id >= lo) & (d.track_id < hi)).sum()) for k, (lo, hi) in RANGES.items()}
    if not any(n.values()):
        continue
    path = str(d.iloc[0].video_path)
    print(f"{vid}: weapon {n['weapon']} pose {n['pose']} ppe {n['ppe']}", "(dry run)" if a.dry_run else "", flush=True)
    if a.dry_run:
        continue
    tbl = lake._open()
    for k, (lo, hi) in RANGES.items():
        if n[k]:
            tbl.delete(f"video_id = '{vid}' AND track_id >= {lo} AND track_id < {hi}")
    if n["pose"] and os.path.exists(path):
        r = lake.ingest_specialists(path, ["pose"])
        print("   pose re-run:", {k: r[k] for k in ("new_rows", "tagged_rows")}, flush=True)
lake.finalize_ingest(optimize=True)
