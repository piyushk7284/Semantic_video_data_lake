"""Pure metric functions for the VitaSense eval harness (no model / lake imports at module load).

Intervals are (start, end) tuples in seconds. Event matching is greedy by IoU (>= 0.3 by default).
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

Interval = tuple[float, float]
IOU_THR = 0.3


def _iv(x) -> Interval:
    if isinstance(x, dict):
        s, e = x.get("start", x.get("start_ts")), x.get("end", x.get("end_ts"))
    else:
        s, e = x[0], x[1]
    s, e = float(s), float(e)
    return (s, e) if e >= s else (e, s)


def temporal_iou(a, b) -> float:
    (s1, e1), (s2, e2) = _iv(a), _iv(b)
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = (e1 - s1) + (e2 - s2) - inter
    if union <= 0:
        return 0.0
    return inter / union


def overlap_frac(pred, gt) -> float:
    """Share of the predicted interval covered by gt (0 for zero-length preds outside gt, 1 inside)."""
    (s1, e1), (s2, e2) = _iv(pred), _iv(gt)
    d = e1 - s1
    if d <= 0:
        return 1.0 if s2 <= s1 <= e2 else 0.0
    return max(0.0, min(e1, e2) - max(s1, s2)) / d


def match_events(preds: Sequence, gts: Sequence, thr: float = IOU_THR) -> dict:
    """Greedy one-to-one matching by descending IoU. Returns tp pairs [(pi, gi, iou)], unmatched pred/gt indices."""
    cand = []
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            v = temporal_iou(p, g)
            if v >= thr:
                cand.append((v, i, j))
    cand.sort(reverse=True)
    up, ug, pairs = set(), set(), []
    for v, i, j in cand:
        if i in up or j in ug:
            continue
        up.add(i); ug.add(j); pairs.append((i, j, v))
    return dict(pairs=pairs, fp=[i for i in range(len(preds)) if i not in up],
                fn=[j for j in range(len(gts)) if j not in ug])


def prf1(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), precision=p, recall=r, f1=f)


def event_prf(per_video: Iterable[tuple[Sequence, Sequence]], thr: float = IOU_THR) -> dict:
    """per_video: iterable of (pred_intervals, gt_intervals). Aggregates event-level TP/FP/FN."""
    tp = fp = fn = 0
    for preds, gts in per_video:
        m = match_events(list(preds), list(gts), thr)
        tp += len(m["pairs"]); fp += len(m["fp"]); fn += len(m["fn"])
    return prf1(tp, fp, fn)


def false_alarms_per_hour(n_false_alarms: int, total_seconds: float) -> float:
    return n_false_alarms / (total_seconds / 3600.0) if total_seconds > 0 else 0.0


def fragmentation(retrieved: Sequence, gts: Sequence, min_overlap: float = 0.0) -> dict:
    """Retrieved segments per true event: for each GT event count retrieved segments overlapping it.
    Events with zero segments are excluded from the mean/median (they are misses) and counted in `missed`."""
    counts = []
    for g in gts:
        n = sum(1 for r in retrieved if _overlap_len(r, g) > min_overlap)
        counts.append(n)
    hit = [c for c in counts if c > 0]
    return dict(per_event=counts, mean=(sum(hit) / len(hit)) if hit else 0.0, median=percentile(hit, 50) if hit else 0.0,
                missed=len(counts) - len(hit))


def _overlap_len(a, b) -> float:
    (s1, e1), (s2, e2) = _iv(a), _iv(b)
    return max(0.0, min(e1, e2) - max(s1, s2))


def percentile(xs: Sequence[float], q: float) -> float:
    xs = sorted(float(x) for x in xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] if lo == hi else xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def duration_stats(durations: Sequence[float], short: float = 2.0) -> dict:
    d = [float(x) for x in durations]
    if not d:
        return dict(n=0, p10=None, p25=None, p50=None, p75=None, p90=None, share_lt_short=None, share_zero=None, short=short)
    return dict(n=len(d), p10=percentile(d, 10), p25=percentile(d, 25), p50=percentile(d, 50), p75=percentile(d, 75),
                p90=percentile(d, 90), share_lt_short=sum(x < short for x in d) / len(d),
                share_zero=sum(x <= 1e-9 for x in d) / len(d), short=short)


def is_relevant(seg, gts: Sequence, thr: float = IOU_THR, min_cover: float = 0.5) -> bool:
    """A retrieved segment is relevant if IoU >= thr with a GT event, or >= min_cover of it lies inside one."""
    return any(temporal_iou(seg, g) >= thr or overlap_frac(seg, g) >= min_cover for g in gts)


def precision_at_k(ranked_segments: Sequence, gts: Sequence, k: int) -> float:
    top = list(ranked_segments)[:k]
    if not top:
        return 0.0
    return sum(is_relevant(s, gts) for s in top) / len(top)


def event_recall(retrieved: Sequence, gts: Sequence, thr: float = IOU_THR) -> float:
    """Share of GT events touched by a retrieved segment (IoU >= thr, or segment inside event)."""
    if not gts:
        return float("nan")
    hit = sum(1 for g in gts if any(temporal_iou(r, g) >= thr or overlap_frac(r, g) >= 0.5 for r in retrieved))
    return hit / len(gts)


def mean_over(values: Iterable[float]) -> float:
    v = [x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(v) / len(v) if v else float("nan")


def wrong_label_rate(labelled_crops: Sequence[dict]) -> dict:
    """labelled_crops: [{"pred": str, "truth": str | None, "class"?}]; truth None/'' = unlabelled (skipped).
    Returns overall rate and per predicted class {n, wrong, rate}."""
    per: dict[str, list[int]] = {}
    n = w = 0
    for c in labelled_crops:
        t = c.get("truth")
        if t in (None, ""):
            continue
        wrong = int(str(c["pred"]).lower() != str(t).lower())
        n += 1; w += wrong
        a = per.setdefault(str(c["pred"]), [0, 0]); a[0] += 1; a[1] += wrong
    return dict(n=n, wrong=w, rate=(w / n if n else float("nan")),
                per_class={k: dict(n=v[0], wrong=v[1], rate=v[1] / v[0]) for k, v in per.items()})


def mot_scores(gt_frames: Sequence, tr_frames: Sequence) -> dict:
    """IDF1 / ID switches. Per-frame arrays of rows [id,x1,y1,x2,y2]. Uses scripts/bench_track.py if importable,
    else motmetrics directly."""
    try:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
        from bench_track import motmetrics_scores
        r = motmetrics_scores(gt_frames, tr_frames)
    except ImportError:
        import numpy as np
        import motmetrics as mm
        acc = mm.MOTAccumulator(auto_id=True)
        for gf, tf in zip(gt_frames, tr_frames):
            gi = [int(r[0]) for r in gf]; ti = [int(r[0]) for r in tf]
            d = mm.distances.iou_matrix([r[1:5] for r in gf], [r[1:5] for r in tf], max_iou=0.5) if gf is not None and len(gf) and len(tf) \
                else np.empty((len(gi), len(ti)))
            acc.update(gi, ti, d)
        s = mm.metrics.create().compute(acc, metrics=["idf1", "num_switches", "mota"], name="x")
        r = {k: float(s[k].iloc[0]) for k in s.columns}
    return dict(idf1=r["idf1"], id_switches=int(r["num_switches"]), mota=r.get("mota"))


def bootstrap_ci(per_video: Sequence[tuple[int, int, int]], n: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """95% bootstrap CIs over VIDEOS (the independent unit; events of one video are correlated). per_video: (tp, fp, fn) per
    video, positives and negatives together. Returns {metric: (lo, hi)} for precision, recall and the false-alarm-video rate
    (share of videos with fp > 0 among videos with no tp/fn, i.e. negatives)."""
    import random
    rng = random.Random(seed)
    rows = list(per_video)
    if not rows:
        return {}
    res = {"precision": [], "recall": [], "fa_video_rate": []}
    for _ in range(n):
        smp = [rows[rng.randrange(len(rows))] for _ in range(len(rows))]
        tp = sum(r[0] for r in smp); fp = sum(r[1] for r in smp); fn = sum(r[2] for r in smp)
        if tp + fp:
            res["precision"].append(tp / (tp + fp))
        if tp + fn:
            res["recall"].append(tp / (tp + fn))
        neg = [r for r in smp if r[0] + r[2] == 0]
        if neg:
            res["fa_video_rate"].append(sum(1 for r in neg if r[1] > 0) / len(neg))
    out = {}
    for k, v in res.items():
        if v:
            v.sort()
            out[k] = (v[int(alpha / 2 * len(v))], v[min(len(v) - 1, int((1 - alpha / 2) * len(v)))])
    return out
