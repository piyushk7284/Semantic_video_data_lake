#!/usr/bin/env python
"""Road-accident / vehicle-collision flag eval (event-level, temporal IoU >= 0.3, dev-fit / test-report).

    PYTHONPATH=src .venv/bin/python scripts/eval_collision.py build      # evals/datasets/road_accident.jsonl
    PYTHONPATH=src .venv/bin/python scripts/eval_collision.py extract    # tracks (yolo11n+ByteTrack @6fps), cached; HEAVY -> take heavy.lock
    PYTHONPATH=src .venv/bin/python scripts/eval_collision.py eval       # old rule vs new rule, fits thresholds on dev

Positives: person_vehicle.jsonl road_accident intervals (UCF RoadAccidents, XD-Violence car crashes).
Negatives: normal.jsonl sample (XD/UCF/Avenue normal clips), demo package_delivery_*, and person_vehicle clips without an
accident (MEVA parking/school, demo road/parking). Only the detector+tracker pass is heavy; rules are replayed from cache.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")
DS = ROOT / "evals" / "datasets"
RES = ROOT / "evals" / "results"
CACHE = RES / "_cache" / "collision_tracks"
SHARED = RES / "_cache" / "obs_shared"
SAMPLE_FPS = 6.0
N_NEG_NORMAL = int(os.environ.get("COLL_NEG_NORMAL", 70))
IOU_T = 0.3


# ------------------------------------------------------------------ dataset
def _fps_dur(p):
    import cv2
    c = cv2.VideoCapture(str(p)); f = c.get(cv2.CAP_PROP_FPS) or 25.0; n = c.get(cv2.CAP_PROP_FRAME_COUNT) or 0; c.release()
    return round(f, 3), round(n / f, 3)


def build():
    pv = [json.loads(l) for l in open(DS / "person_vehicle.jsonl")]
    normal = [json.loads(l) for l in open(DS / "normal.jsonl")]
    rows = []
    for r in pv:
        ivs = [i for i in r["intervals"] if i["label"] == "road_accident"]
        if not Path(ROOT / r["video"]).exists():
            continue
        if ivs:
            rows.append(dict(r, scenario="road_accident", negative=False, intervals=ivs,
                             coarse=r["video"].startswith("eval_data/xd_violence") or r.get("coarse", False)))
        elif r["video"].startswith("eval_data/xd_violence"):
            continue                       # XD car-crash clips with no interval: ambiguous, skip
        else:
            rows.append(dict(r, scenario="road_accident", negative=True, intervals=[],
                             notes="traffic/parking footage without an accident"))
    cached = None
    from vitasense.scenarios import observations as O
    have = {f.split("_")[1] for f in os.listdir(SHARED)} if SHARED.exists() else set()
    neg = []
    for r in normal:
        p = ROOT / r["video"]
        if not p.exists():
            continue
        demo = r["video"].startswith("demo_dataset")
        h = int(hashlib.md5(os.path.basename(r["video"]).encode()).hexdigest(), 16)
        neg.append((0 if demo else (1 if O.video_fingerprint(str(p)) in have else 2), h, r))
    neg.sort(key=lambda x: (x[0], x[1]))
    n_pick = 0
    for g, _, r in neg:
        if g == 2 and n_pick >= N_NEG_NORMAL:
            continue
        if g == 2:
            n_pick += 1
        rows.append(dict(r, scenario="road_accident", negative=True, intervals=[]))
    for name in ("nonweapon_package_delivery_1.mp4", "nonweapon_package_delivery_2.mp4"):
        p = ROOT / "demo_sources" / name
        if p.exists() and not any(x["video"].endswith(name) for x in rows):
            rows.append(dict(video=f"demo_sources/{name}", scenario="road_accident", negative=True, intervals=[],
                             split="dev" if int(hashlib.md5(name.encode()).hexdigest(), 16) % 2 else "test",
                             fps=_fps_dur(p)[0], duration=_fps_dur(p)[1], source="demo_sources", licence="see sources.json"))
    # demo-deadline cap: <= CAP pos / CAP neg per split, clips <= MAX_DUR s (demo negatives always kept)
    CAP, MAX_DUR = int(os.environ.get("COLL_CAP", 15)), float(os.environ.get("COLL_MAX_DUR", 70))
    keep, cnt = [], {}
    rows.sort(key=lambda r: (not r["video"].startswith(("demo_", "test_dataset")), hashlib.md5(r["video"].encode()).hexdigest()))
    for r in rows:
        demo = r["video"].startswith("demo_")
        if not demo and r.get("duration", 0) > MAX_DUR:
            continue
        k = (r["split"], r["negative"])
        if not demo and cnt.get(k, 0) >= CAP:
            continue
        cnt[k] = cnt.get(k, 0) + 1
        keep.append(r)
    rows = keep
    seen, out = set(), []
    for r in rows:
        if r["video"] in seen:
            continue
        seen.add(r["video"])
        out.append(r)
    with open(DS / "road_accident.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    pos = [r for r in out if not r["negative"]]
    print(f"road_accident.jsonl: {len(pos)} pos / {len(out) - len(pos)} neg; "
          f"dev pos {sum(r['split']=='dev' for r in pos)} test pos {sum(r['split']=='test' for r in pos)}")


def load_rows(split=None):
    rows = [json.loads(l) for l in open(DS / "road_accident.jsonl")]
    return [r for r in rows if not split or r["split"] in split]


# ------------------------------------------------------------------ tracks
def track_cache(video: str) -> Path:
    from vitasense.scenarios import observations as O
    return CACHE / f"{O.video_fingerprint(video)}.pkl.gz"


def extract():
    from vitasense.scenarios import observations as O
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    inf = None
    t00 = time.time()
    for k, r in enumerate(rows):
        vp = str(ROOT / r["video"])
        cp = track_cache(vp)
        if cp.exists():
            continue
        fp = O.video_fingerprint(vp)
        sh = list(SHARED.glob(f"obs_{fp}_v{O.OBS_CACHE_VERSION}_fps6_*.pkl.gz")) if SHARED.exists() else []
        dets, size, dur = None, None, 0.0
        if sh:
            obs = O.load_obs(sh[0], vp)
            if obs is not None and "coco" in obs.dets:
                dets, size, dur = obs.dets["coco"], obs.size, obs.duration
        if dets is None:
            if inf is None:
                inf = O._Infer("coco")
            dets, last = [], 0.0
            for t, fr in O.iter_frames(vp, SAMPLE_FPS):
                dets.extend(inf(fr, t))
                last = t
                size = (fr.shape[1], fr.shape[0])
            inf.reset()
            dur = last
        recs = [(d.t, d.box, d.cls, d.tid, d.conf) for d in dets]
        tmp = cp.with_suffix(".tmp")
        with gzip.open(tmp, "wb") as f:
            pickle.dump(dict(dets=recs, size=size, duration=dur), f)
        tmp.replace(cp)
        print(f"[{k+1}/{len(rows)}] {r['video'][-50:]} dets={len(recs)} elapsed={time.time()-t00:.0f}s", flush=True)


def load_tracks(video: str):
    cp = track_cache(video)
    if not cp.exists():
        return None
    with gzip.open(cp, "rb") as f:
        d = pickle.load(f)
    tracks = {}
    for t, box, cls, tid, conf in d["dets"]:
        if tid < 0:
            continue
        tracks.setdefault(tid, []).append((float(t), tuple(box), cls))
    # tracker class can flip (car/truck): use majority class for the whole track
    for tid, tl in tracks.items():
        cs = [c for _, _, c in tl]
        m = max(set(cs), key=cs.count)
        tracks[tid] = [(t, b, m) for t, b, _ in tl]
    W, H = d["size"] or (16, 9)
    return tracks, W / max(1, H), float(d["duration"])


# ------------------------------------------------------------------ metrics
def tiou(a, b):
    i = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    u = (a[1] - a[0]) + (b[1] - b[0]) - i
    return i / u if u > 0 else 0.0


def match(preds, gts, iou=IOU_T):
    """Greedy one-to-one by IoU. Coarse GT (XD) intervals can be tiny; a pred inside a GT also counts via IoU only."""
    used, tp = set(), 0
    for p in sorted(preds, key=lambda x: -x[2]):
        best, bj = 0.0, None
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = tiou(p, g)
            if v > best:
                best, bj = v, j
        if bj is not None and best >= iou:
            used.add(bj)
            tp += 1
    return tp, len(preds) - tp, len(gts) - tp


def lenient(preds, gts, slack=2.0):
    """Tolerant matching: prediction midpoint within a GT interval +- slack s (coarse / fragmented XD labels)."""
    hit_g, tp = set(), 0
    for a, b, _ in preds:
        m = (a + b) / 2
        js = [j for j, (g0, g1) in enumerate(gts) if g0 - slack <= m <= g1 + slack]
        if js:
            tp += 1
            hit_g.update(js)
    return tp, len(preds) - tp, len(gts) - len(hit_g)


def boot_ci(per_video, key_tp, key_fp, key_fn, n=1000, seed=0):
    import random
    rnd = random.Random(seed)
    P, R = [], []
    for _ in range(n):
        smp = [per_video[rnd.randrange(len(per_video))] for _ in per_video]
        tp = sum(x[key_tp] for x in smp); fp = sum(x[key_fp] for x in smp); fn = sum(x[key_fn] for x in smp)
        if tp + fp: P.append(tp / (tp + fp))
        if tp + fn: R.append(tp / (tp + fn))
    q = lambda v, f: sorted(v)[int(f * (len(v) - 1))] if v else float("nan")
    return (q(P, .025), q(P, .975)), (q(R, .025), q(R, .975))


def evaluate(items, preds_fn, with_ci=False):
    tp = fp = fn = 0
    fa_videos = 0
    neg_hours = 0.0
    pos_hit = 0
    n_pos = n_neg = 0
    pv, ltp, lfp, lfn = [], 0, 0, 0
    for r, (tracks, aspect, dur) in items:
        gts = [(i["start"], i["end"]) for i in r["intervals"]]
        pr = preds_fn(tracks, aspect)
        pr = [(a, b, s) for a, b, s in pr]
        t, f, n = match(pr, gts)
        lt, lf, ln = lenient(pr, gts)
        pv.append(dict(tp=t, fp=f, fn=n, ltp=lt, lfp=lf, lfn=ln))
        ltp += lt; lfp += lf; lfn += ln
        tp += t
        fp += f
        fn += n
        if r["negative"]:
            n_neg += 1
            neg_hours += dur / 3600.0
            fa_videos += int(len(pr) > 0)
        else:
            n_pos += 1
            pos_hit += int(t > 0)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    neg_fp = fp  # FP on positives also count as false alarms; report per-hour on all hours
    tot_h = sum(d for _, (_, _, d) in items) / 3600.0
    lprec = ltp / (ltp + lfp) if ltp + lfp else float("nan")
    lrec = ltp / (ltp + lfn) if ltp + lfn else float("nan")
    ci = {}
    if with_ci and pv:
        (pl, ph), (rl, rh) = boot_ci(pv, "tp", "fp", "fn")
        ci = dict(prec_ci=f"{pl:.2f}-{ph:.2f}", rec_ci=f"{rl:.2f}-{rh:.2f}")
    return dict(**ci, len_precision=lprec, len_recall=lrec, n_pos=n_pos, n_neg=n_neg, tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1,
                fa_videos=fa_videos, video_recall=pos_hit / max(1, n_pos), fa_per_hour=fp / max(1e-9, tot_h),
                neg_hours=neg_hours, hours=tot_h)


def _load_items(split):
    items, missing = [], 0
    for r in load_rows(split):
        t = load_tracks(str(ROOT / r["video"]))
        if t is None:
            missing += 1
            continue
        items.append((r, t))
    return items, missing


def eval_cmd(args):
    from vitasense.lake import collision as C
    dev, m1 = _load_items({"dev"})
    test, m2 = _load_items({"test"})
    print(f"loaded dev={len(dev)} test={len(test)} missing={m1+m2}")

    def legacy(tracks, aspect):
        return [(e["t0"] - 1.5, e["t1"] + 1.5, 1.0) for e in C.legacy_flag(tracks, aspect)]

    def make_new(p):
        def f(tracks, aspect):
            ev = C.detect_collisions(tracks, aspect, p)
            return [(m["start"], m["end"], m["score"]) for m in C.merge_events(ev)]
        return f

    grid = []
    base = C.CollisionParams()
    for thr in (0.35, 0.5, 0.65, 0.8):
        for dec in (0.35, 0.45, 0.6):
            for vm in (0.25, 0.35, 0.5):
                for appr in (0.0, 0.15, 0.3):
                    for sd in (0.0, 0.6, 0.7):
                        grid.append(C.CollisionParams(**{**base.as_dict(), "thr": thr, "decel_ratio": dec, "v_move": vm,
                                                         "approach_min": appr, "strong_decel": sd}))
    # cache candidates per params-without-thr would be faster; grid is small enough for ~100 dev videos
    best, bs = None, -1
    # fit objective on DEV only: F1 with a penalty on false-alarm videos
    for p in grid:
        m = evaluate(dev, make_new(p))
        # DEV-only objective: lenient recall subject to a false-alarm budget (<= 10/h on dev, <= 10% of negatives)
        ok = m["fa_per_hour"] <= 10 and m["fa_videos"] <= 0.1 * max(1, m["n_neg"])
        obj = (m["len_recall"] if m["len_recall"] == m["len_recall"] else 0) + (1 if ok else 0) - 0.001 * m["fa_per_hour"]
        if obj > bs:
            bs, best = obj, p
    print("fit on dev:", {k: getattr(best, k) for k in ("thr", "decel_ratio", "v_move", "approach_min", "strong_decel")}, "obj", round(bs, 3))
    out = {"params": best.as_dict(), "n_dev": len(dev), "n_test": len(test), "iou": IOU_T, "rows": []}
    variants = [("old_rule (legacy, >=4f overlap + moving)", legacy),
                ("new_rule (default params, untuned)", make_new(base)),
                ("new_rule (dev-fitted)", make_new(best))]
    for name, fn in variants:
        for sp, it in (("dev", dev), ("test", test)):
            m = evaluate(it, fn, with_ci=True)
            out["rows"].append(dict(variant=name, split=sp, **m))
    # ablations on test with fitted params
    ab = []
    for label, kw in (("no approach test", dict(approach_min=-9.0)), ("no edge/tiny filter", dict(min_area=0.0, edge_margin=-1.0)),
                      ("no ego-motion guard", dict(camera_guard=9.0)), ("no stall evidence", dict(w={**base.w, "stall": 0.0}))):
        p = C.CollisionParams(**{**best.as_dict(), **kw})
        for sp, it in (("test", test),):
            ab.append(dict(variant="ablation: " + label, split=sp, **evaluate(it, make_new(p))))
    out["ablations"] = ab
    srcs = {"UCF RoadAccidents": lambda r: "RoadAccidents" in r["video"], "XD-Violence (movies/web)": lambda r: "xd_violence" in r["video"]}
    bysrc = []
    for sname, pred in srcs.items():
        sub = [(r, t) for r, t in test if (not r["negative"] and pred(r))]
        neg = [(r, t) for r, t in test if r["negative"]]
        for name, fn in variants:
            m = evaluate(sub + neg, fn, with_ci=True)
            bysrc.append(dict(variant=name, split="test/" + sname, **m))
    out["by_source"] = bysrc
    (RES / "collision_eval.json").write_text(json.dumps(out, indent=1, default=float))
    cols = ["variant", "split", "n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "f1", "fa_videos", "fa_per_hour", "prec_ci", "rec_ci", "len_precision", "len_recall"]
    def fmt(v):
        return "-" if v is None or (isinstance(v, float) and v != v) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in out["rows"] + bysrc_rows(out) + ab:
        lines.append("| " + " | ".join(fmt(r.get(c)) for c in cols) + " |")
    md = "\n".join(lines)
    (RES / "collision_eval.md").write_text(
        f"# Road accident flag eval\n\nEvent-level, temporal IoU >= {IOU_T}; thresholds fit on dev only; "
        f"fitted params: `{json.dumps({k: getattr(best, k) for k in ('thr','decel_ratio','v_move','approach_min','strong_decel')})}`.\n\n{md}\n")
    print(md)


def bysrc_rows(out):
    return out.get("by_source", [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "extract", "eval"])
    a = ap.parse_args()
    {"build": build, "extract": extract, "eval": lambda: eval_cmd(a)}[a.cmd]()


if __name__ == "__main__":
    main()
