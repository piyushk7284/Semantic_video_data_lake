#!/usr/bin/env python
"""Fill missing evidence boxes in <db>/alerts.json from cached observations (no VLM, no new model passes).

Idempotent: alerts that already carry bbox_source are left alone (use --force to recompute the ones
that were derived here). Alerts with a rule box get bbox_source='rule'. Backs up to alerts.json.bak
(only once, so the first backup is the pristine file).
Usage: PYTHONPATH=src python scripts/backfill_alert_boxes.py [--db demo_lancedb] [--force] [--dry]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blue_lakehouse.alerts import SUPPRESSED  # noqa: E402
from blue_lakehouse.alerts.boxes import derive_box, ensure_bbox  # noqa: E402
from blue_lakehouse.scenarios import observations as O  # noqa: E402


def backfill(alerts: list[dict], cache_dir: Path, force: bool = False) -> int:
    obs_by_video: dict = {}
    changed = 0
    for a in alerts:
        derived = a.get("bbox_source") in ("detector", "flash", "roi_diff", "motion", "fallback_full_frame")
        need = a.get("bbox") is None or (force and derived)
        if not need:
            if "bbox_source" not in a:
                a["bbox_source"] = "rule"
                a.setdefault("bbox_timeline", [])
                changed += 1
            continue
        vp = a["video_path"]
        if vp not in obs_by_video:
            p = O.obs_cache_path(cache_dir, vp, 2.0)
            obs_by_video[vp] = O.load_obs(p, vp) if p.exists() else None
        obs = obs_by_video[vp]
        if obs is None:
            r = {"bbox": None}
        else:
            r = derive_box(obs, int(a["scenario_id"]), float(a["start"]), float(a["end"]))
        a.update({k: v for k, v in r.items() if v is not None})
        ensure_bbox(a)
        changed += 1
    return changed


def withdraw(alerts: list[dict], rejected: list[dict]) -> int:
    """Move alerts of suppressed scenarios to audit_rejected (idempotent). Mutates both lists."""
    keep = [a for a in alerts if int(a["scenario_id"]) not in SUPPRESSED]
    moved = [a for a in alerts if int(a["scenario_id"]) in SUPPRESSED]
    have = {r.get("alert_id") for r in rejected}
    for a in moved:
        if a["alert_id"] not in have:
            rejected.append({**a, "verdict": "withdrawn", "withdrawn_reason": SUPPRESSED[int(a["scenario_id"])]})
    alerts[:] = keep
    return len(moved)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "demo_lancedb"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    db = Path(args.db)
    f = db / "alerts.json"
    alerts = json.loads(f.read_text())
    rf = db / "audit_rejected.json"
    rejected = json.loads(rf.read_text()) if rf.exists() else []
    n_w = withdraw(alerts, rejected)
    print(f"{n_w} alert(s) withdrawn (suppressed scenarios)")
    changed = backfill(alerts, db / "obs_cache", args.force)
    print(f"{changed}/{len(alerts)} alerts updated")
    for k, c in sorted(Counter((a["scenario_id"], a.get("bbox_source")) for a in alerts).items()):
        print("  scenario", k[0], k[1], c)
    if args.dry:
        return
    bak = f.with_suffix(".json.bak")
    if not bak.exists():
        shutil.copy2(f, bak)
    if n_w:
        rb = rf.with_suffix(".json.bak")
        if rf.exists() and not rb.exists():
            shutil.copy2(rf, rb)
        rf.write_text(json.dumps(rejected, indent=1))
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(alerts, indent=1))
    tmp.replace(f)


if __name__ == "__main__":
    main()
