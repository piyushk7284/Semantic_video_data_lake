#!/usr/bin/env python
"""Migrate an existing LanceDB lake to the current schema (idempotent).

Adds video_id / thumb_path / bbox_timeline, builds scalar (+ vector, if large) indexes, and
optionally backfills real bboxes / bbox_timelines / scene thumbnails for legacy rows
(--resolve-bboxes: runs YOLO once per legacy row at migrate time, never at query time).

    PYTHONPATH=src python scripts/migrate_lake.py [--db ./vitasense_lancedb] [--resolve-bboxes]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="./vitasense_lancedb")
    ap.add_argument("--crops", default="./lake_crops")
    ap.add_argument("--resolve-bboxes", action="store_true")
    a = ap.parse_args()
    from vitasense.lake.data_lake import SemanticVideoDataLake
    lake = SemanticVideoDataLake(db_path=a.db, crops_dir=a.crops)
    print("migrate:", lake.migrate_schema())
    if a.resolve_bboxes:
        print("backfilled rows:", lake.backfill_bboxes())


if __name__ == "__main__":
    main()
