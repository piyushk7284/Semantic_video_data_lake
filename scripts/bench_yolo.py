#!/usr/bin/env python
"""YOLO size/generation comparison, evaluated from detections cached by bench_track.py.

Workflow (heavy part, one model at a time, hold /private/tmp/claude-501/heavy.lock):
  PYTHONPATH=src .venv/bin/python scripts/bench_track.py detect --model <weights>      # caches bench_work/track/dets/*.npz
Then (cheap, no models):
  PYTHONPATH=src .venv/bin/python scripts/bench_yolo.py eval --models yolo11n,yolo11s,yolo26n,yolo26s --ref yolo11m

Metrics: per-frame ms (MPS, imgsz default 640 in ultralytics predict, conf 0.22 as in ingest) -> FPS;
person / vehicle precision+recall (IoU>=0.5, Hungarian) of each model at conf 0.22 against yolo11m pseudo-labels
(conf >= 0.40) on our demo videos at 5 fps; person P/R vs MOT15 GT. Tracking (HOTA/IDF1) comes from
`bench_track.py track --trackers bytetrack --model <weights>` (results in bench_work/track/track_results_*.json).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_track as bt

WORK = bt.ROOT / "bench_work" / "track"
GROUPS = {"person": [0], "vehicle": [2, 3, 5, 7]}   # COCO ids: car, motorcycle, bus, truck
PSEUDO_CONF = 0.40


def match(d, r, thr=0.5):
    if not len(d) or not len(r):
        return 0, len(d), len(r)
    iou = bt.iou_mat(d[:, :4], r[:, :4]); a, b = linear_sum_assignment(-iou)
    tp = int((iou[a, b] >= thr).sum()); return tp, len(d) - tp, len(r) - tp


def cmd_detect(a):
    """Cache detections of one model on our demo videos only (MOT15 not downloaded: archive too large for the budget)."""
    (WORK / "dets").mkdir(parents=True, exist_ok=True)
    model, dev = bt.load_model(a.model)
    for s in bt.OWN:
        out = bt.cache_path(WORK, a.model, s)
        if out.exists() and not a.force: continue
        keys, dets, mss = [], [], []
        for k, d, ms in bt.detect_stream(model, dev, bt.own_video(s)(), classes=None):
            keys.append(k); dets.append(d); mss.append(ms)
        np.savez_compressed(out, keys=np.array(keys), ms=np.array(mss), **{f"d{i}": d for i, d in enumerate(dets)})
        print(a.model, s, len(keys), "frames", round(float(np.median(mss[3:])), 1), "ms", flush=True)


def cmd_eval(a):
    out = {}
    for m in a.models.split(","):
        row = {}
        for g, ids in GROUPS.items():
            tp = fp = fn = 0
            for s in bt.OWN:
                kd, dd, ms = bt.load_dets(bt.cache_path(WORK, m, s)); _, rd, _ = bt.load_dets(bt.cache_path(WORK, a.ref, s))
                for d, r in zip(dd, rd):
                    d = d[(d[:, 4] >= bt.CONF) & np.isin(d[:, 5], ids)]; r = r[(r[:, 4] >= PSEUDO_CONF) & np.isin(r[:, 5], ids)]
                    t, f, n = match(d, r); tp += t; fp += f; fn += n
            row[g] = dict(P=round(tp / max(tp + fp, 1) * 100, 1), R=round(tp / max(tp + fn, 1) * 100, 1), n_ref=tp + fn)
        # MOT15 GT person P/R
        tp = fp = fn = 0
        for s in bt.MOT_SEQS:
            p = bt.cache_path(WORK, m, s)
            if not p.exists(): continue
            _, dets, _ = bt.load_dets(p); _, gt, _, frames = bt.mot_seq(WORK, s)
            for f, d in zip(frames, dets):
                t, fp_, fn_ = bt.prf(d, gt[f]); tp += t; fp += fp_; fn += fn_
        row["mot15_person"] = dict(P=round(tp / max(tp + fp, 1) * 100, 1), R=round(tp / max(tp + fn, 1) * 100, 1)) if tp + fn else None
        lat = {}
        for s in bt.OWN:
            p = bt.cache_path(WORK, m, s)
            if p.exists():
                lat[s] = float(np.median(bt.load_dets(p)[2][3:]))
        row["ms_median_per_frame"] = round(float(np.median(list(lat.values()))), 1)
        row["fps"] = round(1000 / row["ms_median_per_frame"], 1)
        out[m] = row; print(m, json.dumps(row), flush=True)
    (WORK.parent / "yolo_results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("eval"); e.add_argument("--models", default="yolo11n,yolo11s,yolo26n,yolo26s"); e.add_argument("--ref", default="yolo11m")
    e.set_defaults(f=cmd_eval)
    d = sp.add_parser("detect"); d.add_argument("--model", required=True); d.add_argument("--force", action="store_true")
    d.set_defaults(f=cmd_detect)
    a = ap.parse_args(); a.f(a)
