#!/usr/bin/env python
"""Migrate an existing LanceDB lake to the current schema (idempotent).

Adds video_id / thumb_path / bbox_timeline, builds scalar (+ vector, if large) indexes, and
optionally backfills real bboxes / bbox_timelines / scene thumbnails for legacy rows
(--resolve-bboxes: runs YOLO once per legacy row at migrate time, never at query time).

    PYTHONPATH=src python scripts/migrate_lake.py [--db ./vitasense_lancedb] [--resolve-bboxes]

--stitch applies the ingest fragmentation passes (lake/stitch.py: chunk-edge continuation, same-class re-linking,
specialist event grouping, min-evidence filter) to the stored rows without re-decoding any video. It never needs
models. Recommended: --copy-to a new directory first and inspect with
`scripts/eval_pipeline.py lake-stats --db <copy>`; --dry-run only reports. Idempotent.
    PYTHONPATH=src python scripts/migrate_lake.py --db demo_lancedb --stitch --copy-to /tmp/demo_stitched
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def stitch_lake(a):
    import collections
    import shutil
    import lancedb
    from vitasense.lake import stitch
    db = a.db
    if a.copy_to:
        if os.path.exists(a.copy_to):
            sys.exit(f"{a.copy_to} exists; refusing to overwrite")
        shutil.copytree(a.db, a.copy_to)
        db = a.copy_to
        print("working on copy:", db)
    tbl = lancedb.connect(db).open_table("video_tracklets")
    rows = tbl.to_arrow().to_pylist()
    by = collections.defaultdict(list)
    for r in rows:
        by[r.get("video_id") or r["video_path"]].append(r)
    tot, delete, changed = collections.Counter(), [], []
    for vid, rs in by.items():
        new, st = stitch.stitch_rows(rs)
        d, c = stitch.diff_rows(rs, new)
        delete += d
        changed += c
        tot.update({k: v for k, v in st.items()})
    print("stitch:", dict(tot), "delete", len(delete), "upsert", len(changed))
    if a.dry_run or (not delete and not changed):
        return
    for i in range(0, len(delete), 400):
        inl = ", ".join("'" + x.replace("'", "''") + "'" for x in delete[i:i + 400])
        tbl.delete(f"event_id IN ({inl})")
    if changed:
        import pyarrow as pa
        keep = set(tbl.schema.names)
        data = pa.Table.from_pylist([{k: v for k, v in r.items() if k in keep} for r in changed], schema=tbl.schema)
        tbl.merge_insert("event_id").when_matched_update_all().when_not_matched_insert_all().execute(data)
    print("rows now:", tbl.count_rows())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="./vitasense_lancedb")
    ap.add_argument("--crops", default="./lake_crops")
    ap.add_argument("--resolve-bboxes", action="store_true")
    ap.add_argument("--stitch", action="store_true", help="merge fragments / group specialist events / drop weak rows")
    ap.add_argument("--copy-to", default=None, help="copy the lake here first and operate on the copy")
    ap.add_argument("--dry-run", action="store_true", help="with --stitch: only print the stats")
    a = ap.parse_args()
    if a.stitch:
        return stitch_lake(a)
    from vitasense.lake.data_lake import SemanticVideoDataLake
    lake = SemanticVideoDataLake(db_path=a.db, crops_dir=a.crops)
    print("migrate:", lake.migrate_schema())
    if a.resolve_bboxes:
        print("backfilled rows:", lake.backfill_bboxes())


if __name__ == "__main__":
    main()
