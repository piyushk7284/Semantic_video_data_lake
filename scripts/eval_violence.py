#!/usr/bin/env python
"""Violence scenarios: fight (30), aggression (53), vandalism (54). Pose-interaction window classifier trained on DEV, scored on TEST.

    PYTHONPATH=src scripts/heavy.sh .venv/bin/python scripts/eval_violence.py extract      # coco+pose observations (6 fps cache)
    PYTHONPATH=src .venv/bin/python scripts/eval_violence.py train                          # fits on dev only -> violence_model.json
    PYTHONPATH=src .venv/bin/python scripts/eval_violence.py eval                           # event-level dev/test tables
    PYTHONPATH=src scripts/heavy.sh .venv/bin/python scripts/eval_violence.py verify        # CLIP verifier on the model's candidates (stage 2)
    PYTHONPATH=src .venv/bin/python scripts/eval_violence.py verify_report                  # model alone vs model + verifier
    PYTHONPATH=src .venv/bin/python scripts/eval_violence.py vandal                         # vandalism (54) rule-only eval

Observations: evals/results/_cache/obs_shared (same cache as eval_rules.py). Outputs: evals/results/violence*.{json,md}.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_pipeline as E  # noqa: E402
import eval_rules as R  # noqa: E402

MAX_DUR = 150.0


def fight_records(max_duration=MAX_DUR, max_pos_duration=400.0):
    """Fight positives up to `max_pos_duration` s (scarce, so longer ones are kept) + normal negatives up to `max_duration` s."""
    return [r for r in R.load_records("fight", 0, max(max_duration, max_pos_duration))
            if (r.get("duration") or 0) <= (max_duration if r.get("negative") else max_pos_duration)]


def vandal_records(max_duration=MAX_DUR):
    recs = [r for r in E.load_dataset("vandalism")]
    recs += [r for r in E.load_dataset("normal") if r.get("negative")]
    return [r for r in recs if not (r.get("duration") and r["duration"] > max_duration)]


def cmd_extract(a):
    t0, n, miss = time.time(), 0, 0
    for r in fight_records() + [x for x in vandal_records() if not x.get("negative")]:   # vandal_records() has no positives while all vandalism clips are low-res
        if a.only_split and r.get("split") != a.only_split:
            continue
        if r.get("negative") and not a.negatives:
            obs = R.get_obs(r, ("coco", "pose"), 6.0, False)       # normal-footage negatives: only those already cached
        else:
            obs = R.get_obs(r, ("coco", "pose"), 6.0, True)
        n += obs is not None
        miss += obs is None
        if (n + miss) % 10 == 0:
            print(f"[{time.time() - t0:.0f}s] cached {n} missing {miss}", flush=True)
    print(f"extract done: {n} cached, {miss} skipped in {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("--only-split", default=None)
    e.add_argument("--negatives", action="store_true", help="also extract the (<= 150 s) normal-footage negatives that are not cached yet")
    for name in ("train", "eval", "vandal", "verify", "verify_report"):
        p = sp.add_parser(name)
        p.add_argument("--tag", default="")
        p.add_argument("--set", action="append", default=[], help="vandal: cfg override k=v (float)")
    a = ap.parse_args()
    if a.cmd == "extract":
        cmd_extract(a)
    else:
        import violence_lib as L
        getattr(L, "cmd_" + a.cmd)(a)


if __name__ == "__main__":
    main()
