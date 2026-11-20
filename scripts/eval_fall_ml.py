#!/usr/bin/env python
"""Pose-sequence fall classifier (scenario 6): extract cached observations, train on DEV, evaluate event-level on TEST.

    PYTHONPATH=src scripts/heavy.sh .venv/bin/python scripts/eval_fall_ml.py extract --only-split dev
    PYTHONPATH=src .venv/bin/python scripts/eval_fall_ml.py train      # fits on dev only, writes src/vitasense/scenarios/fall_model.json
    PYTHONPATH=src .venv/bin/python scripts/eval_fall_ml.py eval       # rule_fall_v2 vs ML on the SAME held-out videos, bootstrap CIs

Observations: evals/results/_cache/obs_shared (coco+pose at 6 fps, the same cache as eval_rules.py / eval_pipeline.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_pipeline as E  # noqa: E402
import eval_rules as R  # noqa: E402

MAX_DUR = 150.0


def records(max_duration=MAX_DUR):
    """All fall.jsonl videos (+ the normal-footage negatives that already have cached observations)."""
    recs = [r for r in E.load_dataset("fall")]
    recs += [r for r in E.load_dataset("normal") if r.get("negative")]
    return [r for r in recs if not (r.get("duration") and r["duration"] > max_duration)]


def cmd_extract(a):
    t0, n, miss = time.time(), 0, 0
    for r in records():
        if a.only_split and r.get("split", "test") != a.only_split:
            continue
        if a.fall_only and "normal" in r.get("source", "").lower():
            continue
        src = r["source"].split(" (")[0]
        if src in ("UCF-Crime", "XD-Violence", "CUHK Avenue") and not a.all_normal:
            # normal-footage negatives: only those already cached (a few hundred more would add hours, not information)
            obs = R.get_obs(r, ("coco", "pose"), 6.0, False)
        else:
            obs = R.get_obs(r, ("coco", "pose"), 6.0, True)
        n += obs is not None
        miss += obs is None
        if (n + miss) % 20 == 0:
            print(f"[{time.time() - t0:.0f}s] done {n} missing {miss}", flush=True)
    print(f"extract done: {n} cached, {miss} skipped in {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("--only-split", default=None)
    e.add_argument("--fall-only", action="store_true")
    e.add_argument("--all-normal", action="store_true")
    for name in ("train", "eval", "verify", "verify_report"):
        p = sp.add_parser(name)
        p.add_argument("--cap", type=int, default=0)
        p.add_argument("--tag", default="")
        p.add_argument("--keep-position", action="store_true", help="train WITH clip-position features (leaky; ablation only)")
    a = ap.parse_args()
    if a.cmd == "extract":
        cmd_extract(a)
    else:
        import fall_ml_lib as L
        getattr(L, "cmd_" + a.cmd)(a)


if __name__ == "__main__":
    main()
