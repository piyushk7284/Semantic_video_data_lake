#!/usr/bin/env python
"""Tracker + detector benchmark (offline association on cached detections).

Stages (all outputs go under --work, never into the lake):
  detect   run a detector once per source and cache raw detections (npz)
  track    run every tracker on the cached detections of the SAME detector, score on MOT GT
           (HOTA/IDF1/IDsw/MOTA) or proxy metrics on our own videos; report assoc ms/frame + RSS
  detbench detector P/R on MOT GT, latency (MPS / CoreML), peak memory, small-object counts
  gating   motion-gating what-if: fraction of frames skippable and tracks missed

Examples:
  PYTHONPATH=src .venv/bin/python scripts/bench_track.py detect --model yolo11s.pt
  PYTHONPATH=src .venv/bin/python scripts/bench_track.py track  --model yolo11s.pt
"""
from __future__ import annotations

import argparse
import configparser
import json
import os
import resource
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORK = Path(os.environ.get("BENCH_WORK", "bench_work/track"))   # scratch dir for downloads/caches (git-ignored)
TARGET_FPS = 5.0           # ingest rate in lake/data_lake.py
CONF = 0.22                # tracker operating threshold used by lake ingest
MOT_SEQS = ["PETS09-S2L1", "TUD-Stadtmitte", "ADL-Rundle-6"]  # MOT15 static-camera train sequences
OWN = ["factory_press_line_camA_compilation", "parking_lot_wide_fixed_0_154s",
       "night_home_invasion_cam11", "road_intersection_thailand_fixed"]
OWN_MAX_SEC = 120          # cap per own video to keep runtime sane


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # bytes on darwin


# ---------------------------------------------------------------- sources
def mot_seq(work: Path, name: str):
    """-> (frames_iter_factory, gt dict frame->[(id,x1,y1,x2,y2)], stride, n_frames, (W,H))"""
    base = work / "mot15" / "MOT15" / "train" / name
    ini = configparser.ConfigParser()
    ini.read(base / "seqinfo.ini")
    fps = float(ini["Sequence"]["frameRate"]); n = int(ini["Sequence"]["seqLength"])
    stride = max(1, round(fps / TARGET_FPS))
    gt: dict[int, list] = {}
    for ln in (base / "gt" / "gt.txt").read_text().splitlines():
        p = ln.split(",")
        f, i, x, y, w, h, c = int(p[0]), int(p[1]), *map(float, p[2:6]), float(p[6])
        if c <= 0:
            continue
        gt.setdefault(f, []).append((i, x, y, x + w, y + h))
    frames = [f for f in range(1, n + 1) if (f - 1) % stride == 0]

    def it():
        for f in frames:
            yield f, cv2.imread(str(base / "img1" / f"{f:06d}.jpg"))
    return it, {f: gt.get(f, []) for f in frames}, stride, frames


def own_video(name: str):
    path = ROOT / "demo_sources" / f"{name}.mp4"

    def it():
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        step = max(1, round(fps / TARGET_FPS)); i = k = 0
        while True:
            ok = cap.grab()
            if not ok or i / fps > OWN_MAX_SEC:
                break
            if i % step == 0:
                ok, fr = cap.retrieve()
                if ok:
                    yield k, fr; k += 1
            i += 1
        cap.release()
    return it


# ---------------------------------------------------------------- detection cache
def load_model(weights: str):
    import torch
    from ultralytics import YOLO
    m = YOLO(weights)
    dev = os.environ.get("LAKE_YOLO_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
    return m, dev


def detect_stream(model, dev, frames_iter, classes=None, imgsz=None, conf=CONF):
    """yield (key, dets Nx6 [x1,y1,x2,y2,conf,cls], ms)"""
    for key, fr in frames_iter:
        t = time.perf_counter()
        kw = dict(verbose=False, conf=conf, device=dev)
        if imgsz:
            kw["imgsz"] = imgsz
        if classes is not None:
            kw["classes"] = classes
        r = model.predict(fr, **kw)[0]
        ms = (time.perf_counter() - t) * 1000
        b = r.boxes
        d = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]], 1) \
            if len(b) else np.zeros((0, 6), np.float32)
        yield key, d.astype(np.float32), ms


def cache_path(work, model, src):
    return work / "dets" / f"{Path(model).stem}__{src}.npz"


def cmd_detect(a):
    work = Path(a.work); (work / "dets").mkdir(parents=True, exist_ok=True)
    model, dev = load_model(a.model)
    srcs = [("mot", s) for s in MOT_SEQS] + [("own", s) for s in OWN]
    for kind, s in srcs:
        out = cache_path(work, a.model, s)
        if out.exists() and not a.force:
            continue
        if kind == "mot":
            it, _, _, _ = mot_seq(work, s); cls = [0]
        else:
            it = own_video(s); cls = None
        keys, dets, mss = [], [], []
        for k, d, ms in detect_stream(model, dev, it(), classes=cls):
            keys.append(k); dets.append(d); mss.append(ms)
        np.savez_compressed(out, keys=np.array(keys), ms=np.array(mss),
                            **{f"d{i}": d for i, d in enumerate(dets)})
        print(f"{a.model} {s}: {len(keys)} frames, {np.median(mss[3:]):.1f} ms/frame median, rss {rss_mb():.0f} MB", flush=True)


def load_dets(path):
    z = np.load(path)
    n = len(z["keys"])
    return list(z["keys"]), [z[f"d{i}"] for i in range(n)], z["ms"]


# ---------------------------------------------------------------- trackers
def make_tracker(name: str):
    """Returns (update(dets, frame)->Nx(x1,y1,x2,y2,id,...), needs_frame)"""
    if name in ("bytetrack", "botsort", "ocsort", "deepocsort_noreid", "tracktrack"):
        from ultralytics.cfg import IterableSimpleNamespace, YAML
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.track import TRACKER_MAP
        import torch
        yml = {"bytetrack": "bytetrack", "botsort": "botsort", "ocsort": "ocsort", "tracktrack": "tracktrack",
               "deepocsort_noreid": "deepocsort"}[name]
        import ultralytics
        cfg = YAML.load(Path(ultralytics.__file__).parent / "cfg" / "trackers" / f"{yml}.yaml")
        if name == "botsort":
            cfg["gmc_method"] = "none"; cfg["with_reid"] = False
        args = IterableSimpleNamespace(**cfg)
        try:
            tr = TRACKER_MAP[cfg["tracker_type"]](args, frame_rate=int(TARGET_FPS))
        except TypeError:
            tr = TRACKER_MAP[cfg["tracker_type"]](args)

        def upd(d, frame):
            h, w = frame.shape[:2]
            b = Boxes(torch.from_numpy(d) if len(d) else torch.zeros((0, 6)), (h, w))
            o = tr.update(b, frame)
            return np.asarray(o)
        return upd, True
    # boxmot family
    from boxmot import OcSort, BoostTrack, BotSort, ByteTrack
    if name == "bm_boosttrack":
        from boxmot.trackers.boosttrack.config import BoostTrackConfig
        tr = BoostTrack(BoostTrackConfig(use_embeddings=False, use_cmc=False, det_thresh=CONF))
    elif name == "bm_ocsort":
        tr = OcSort()
    elif name == "bm_bytetrack":
        tr = ByteTrack()
    else:
        raise SystemExit(f"unknown tracker {name}")

    def upd(d, frame):
        o = tr.update(d if len(d) else np.zeros((0, 6), np.float32), frame)
        return np.asarray(o)
    return upd, True


TRACKERS = ["bytetrack", "botsort", "ocsort", "tracktrack", "bm_boosttrack"]


def run_tracker(name, dets_list, frame_iter, ):
    """Associate cached dets; returns per-frame arrays [x1,y1,x2,y2,id] and assoc ms list."""
    upd, _ = make_tracker(name)
    out, ms = [], []
    for (key, fr), d in zip(frame_iter, dets_list):
        t = time.perf_counter()
        o = upd(d, fr)
        ms.append((time.perf_counter() - t) * 1000)
        out.append(o[:, :5] if len(o) else np.zeros((0, 5)))
    return out, ms


# ---------------------------------------------------------------- metrics
def iou_mat(a, b):
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def hota(gt_frames, tr_frames):
    """HOTA via TrackEval's algorithm. gt_frames/tr_frames: list (per frame) of arrays [id,x1,y1,x2,y2]."""
    from scipy.optimize import linear_sum_assignment
    gids = sorted({int(r[0]) for f in gt_frames for r in f}); tids = sorted({int(r[0]) for f in tr_frames for r in f})
    gmap = {g: i for i, g in enumerate(gids)}; tmap = {t: i for i, t in enumerate(tids)}
    G, T = len(gids), len(tids)
    alphas = np.arange(0.05, 0.99, 0.05)
    if not G or not T:
        return dict(HOTA=0, DetA=0, AssA=0, LocA=0)
    sims = []; gcount = np.zeros(G); tcount = np.zeros(T); pmc = np.zeros((G, T))
    for gf, tf in zip(gt_frames, tr_frames):
        gi = np.array([gmap[int(r[0])] for r in gf], int); ti = np.array([tmap[int(r[0])] for r in tf], int)
        s = iou_mat([r[1:5] for r in gf], [r[1:5] for r in tf]) if len(gf) and len(tf) else np.zeros((len(gf), len(tf)))
        sims.append((gi, ti, s))
        np.add.at(gcount, gi, 1); np.add.at(tcount, ti, 1)
    # global alignment (TrackEval: use alpha-independent pass at sim>=eps)
    for gi, ti, s in sims:
        if s.size:
            eps = 1e-10
            ss = np.where(s > 0, s, 0)
            den = ss.sum(0, keepdims=True) * 0 + 1  # placeholder to keep shape logic simple
            # TrackEval: sim / (sum_g sim + sum_t sim - sim)
            denom = ss.sum(1, keepdims=True) + ss.sum(0, keepdims=True) - ss
            pm = np.where(denom > eps, ss / np.maximum(denom, eps), 0)
            for a_, g in enumerate(gi):
                pmc[g, ti] += pm[a_]
    ga = pmc / np.maximum(gcount[:, None] + tcount[None, :] - pmc, 1e-9)
    res = []
    for al in alphas:
        tp = fn = fp = 0; loc = 0.0; match = np.zeros((G, T))
        for gi, ti, s in sims:
            if not s.size:
                fn += len(gi); fp += len(ti); continue
            score = ga[np.ix_(gi, ti)] * s
            score[s < al - 1e-10] = -1
            r, c = linear_sum_assignment(-score)
            ok = score[r, c] >= 0
            r, c = r[ok], c[ok]
            tp += len(r); fn += len(gi) - len(r); fp += len(ti) - len(r); loc += s[r, c].sum()
            match[gi[r], ti[c]] += 1
        ass = (match * (match / np.maximum(gcount[:, None] + tcount[None, :] - match, 1e-9))).sum() / max(tp, 1)
        deta = tp / max(tp + fn + fp, 1)
        res.append((np.sqrt(deta * ass), deta, ass, loc / max(tp, 1)))
    m = np.mean(res, 0)
    return dict(HOTA=m[0] * 100, DetA=m[1] * 100, AssA=m[2] * 100, LocA=m[3] * 100)


def motmetrics_scores(gt_frames, tr_frames):
    import motmetrics as mm
    acc = mm.MOTAccumulator(auto_id=True)
    for gf, tf in zip(gt_frames, tr_frames):
        gi = [int(r[0]) for r in gf]; ti = [int(r[0]) for r in tf]
        iou = iou_mat([r[1:5] for r in gf], [r[1:5] for r in tf]) if len(gf) and len(tf) else np.zeros((len(gf), len(ti)))
        dist = np.where(iou >= 0.5, 1 - iou, np.nan)
        acc.update(gi, ti, dist)
    s = mm.metrics.create().compute(acc, metrics=["idf1", "num_switches", "mota", "num_fragmentations",
                                                 "mostly_tracked", "num_unique_objects"], name="x")
    return {k: float(s[k].iloc[0]) for k in s.columns}


def proxy(tr_frames, keys, fps=TARGET_FPS):
    """Track statistics on own videos. relink = another track starts <=3 s after one ends, nearby."""
    tracks: dict[int, list] = {}
    for fi, f in enumerate(tr_frames):
        for r in f:
            tracks.setdefault(int(r[4]), []).append((fi, r[:4]))
    L = np.array([len(v) for v in tracks.values()]) if tracks else np.array([0])
    ends = sorted([(v[-1][0], v[-1][1], i) for i, v in tracks.items()], key=lambda x: x[0])
    starts = [(v[0][0], v[0][1], i) for i, v in tracks.items()]
    relink = 0
    used = set()
    for e_f, e_b, e_i in ends:
        cs = (e_b[:2] + e_b[2:]) / 2; h = max(e_b[3] - e_b[1], 1)
        for s_f, s_b, s_i in starts:
            if s_i == e_i or s_i in used or not (0 < s_f - e_f <= 3 * fps):
                continue
            c2 = (s_b[:2] + s_b[2:]) / 2
            if np.linalg.norm(cs - c2) < 1.0 * h:
                relink += 1; used.add(s_i); break
    maxconc = max((len(f) for f in tr_frames), default=0)
    return dict(tracks=len(tracks), mean_len_s=float(L.mean() / fps), short_frac=float((L < 5).mean()),
                relink_pairs=relink, max_concurrent=maxconc, tracks_per_conc=len(tracks) / max(maxconc, 1))


# ---------------------------------------------------------------- track cmd
def cmd_track(a):
    work = Path(a.work)
    names = a.trackers.split(",") if a.trackers else TRACKERS
    rows = []
    for name in names:
        res = {"tracker": name}
        try:
            # ---- MOT
            hs = []; ms_all = []
            agg = dict(HOTA=[], DetA=[], AssA=[], IDF1=[], IDsw=0, MOTA=[], frag=0)
            for s in MOT_SEQS:
                dpath = cache_path(work, a.model, s)
                if not dpath.exists():
                    continue
                it, gt, stride, frames = mot_seq(work, s)
                keys, dets, _ = load_dets(dpath)
                tr, ms = run_tracker(name, dets, it())
                gtf = [np.array([list(r) for r in gt[f]]).reshape(-1, 5) for f in frames]
                tr = [t[:, [4, 0, 1, 2, 3]] for t in tr]
                h = hota(gtf, tr); mm_ = motmetrics_scores(gtf, tr)
                agg["HOTA"].append(h["HOTA"]); agg["DetA"].append(h["DetA"]); agg["AssA"].append(h["AssA"])
                agg["IDF1"].append(mm_["idf1"] * 100); agg["IDsw"] += int(mm_["num_switches"])
                agg["frag"] += int(mm_["num_fragmentations"]); agg["MOTA"].append(mm_["mota"] * 100)
                ms_all += ms
                res[s] = dict(HOTA=round(h["HOTA"], 1), AssA=round(h["AssA"], 1), IDF1=round(mm_["idf1"] * 100, 1),
                              IDsw=int(mm_["num_switches"]), frag=int(mm_["num_fragmentations"]))
            res["MOT_mean"] = {k: (round(float(np.mean(v)), 1) if isinstance(v, list) else v) for k, v in agg.items()}
            res["assoc_ms_per_frame_mot"] = round(float(np.median(ms_all)), 2) if ms_all else None
            # ---- own videos
            own = {}
            for s in OWN:
                dpath = cache_path(work, a.model, s)
                if not dpath.exists():
                    continue
                keys, dets, _ = load_dets(dpath)
                tr, ms = run_tracker(name, dets, own_video(s)())
                p = proxy(tr, keys); p["assoc_ms"] = round(float(np.median(ms)), 2)
                own[s] = {k: round(v, 2) if isinstance(v, float) else v for k, v in p.items()}
            res["own"] = own
            res["rss_mb"] = round(rss_mb())
        except Exception as e:  # keep going so one broken tracker does not kill the table
            import traceback; traceback.print_exc()
            res["error"] = repr(e)
        print(json.dumps(res), flush=True)
        rows.append(res)
    Path(work / f"track_results_{Path(a.model).stem}.json").write_text(json.dumps(rows, indent=1))


# ---------------------------------------------------------------- detector bench
def prf(dets, gt_boxes, thr=0.5, conf=CONF):
    d = dets[dets[:, 4] >= conf]
    iou = iou_mat(d[:, :4], np.array([g[1:5] for g in gt_boxes]).reshape(-1, 4))
    if not iou.size:
        return 0, len(d), len(gt_boxes)
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-iou); tp = int((iou[r, c] >= thr).sum())
    return tp, len(d) - tp, len(gt_boxes) - tp


def cmd_detbench(a):
    """Latency + peak mem for each weight; P/R from cached dets on MOT GT; small-object counts on own videos."""
    import torch
    work = Path(a.work)
    out = {}
    for w in a.models.split(","):
        r = {}
        for s in MOT_SEQS:
            p = cache_path(work, w, s)
            if not p.exists():
                continue
            _, dets, _ = load_dets(p)
            it, gt, _, frames = mot_seq(work, s)
            tp = fp = fn = 0
            for f, d in zip(frames, dets):
                t_, fp_, fn_ = prf(d, gt[f]); tp += t_; fp += fp_; fn += fn_
            r[s] = dict(P=round(tp / max(tp + fp, 1) * 100, 1), R=round(tp / max(tp + fn, 1) * 100, 1))
        tp = fp = fn = 0
        for s in MOT_SEQS:
            p = cache_path(work, w, s)
            if not p.exists():
                continue
            _, dets, _ = load_dets(p); it, gt, _, frames = mot_seq(work, s)
            for f, d in zip(frames, dets):
                t_, fp_, fn_ = prf(d, gt[f]); tp += t_; fp += fp_; fn += fn_
        r["ALL"] = dict(P=round(tp / max(tp + fp, 1) * 100, 1), R=round(tp / max(tp + fn, 1) * 100, 1), tp=tp, fp=fp, fn=fn)
        # latency, single 1080p frame stream from parking-lot video, imgsz 640 as in lake
        model, dev = load_model(w)
        fr = [f for _, f in zip(range(40), (x for _, x in own_video("parking_lot_wide_fixed_0_154s")()))]
        lat = [d[2] for d in detect_stream(model, dev, [(i, f) for i, f in enumerate(fr)], imgsz=640)]
        r["lat_ms_%s" % dev] = round(float(np.median(lat[8:])), 1)
        if dev == "mps":
            r["mps_alloc_mb"] = round(torch.mps.driver_allocated_memory() / 1e6)
        r["rss_mb"] = round(rss_mb())
        out[w] = r
        print(w, json.dumps(r), flush=True)
        del model
    # small-object counts on own videos (person boxes with h<40px at 1080p etc)
    own = {}
    for s in OWN:
        row = {}
        for w in a.models.split(","):
            p = cache_path(work, w, s)
            if not p.exists():
                continue
            _, dets, _ = load_dets(p)
            allv = np.concatenate(dets) if dets else np.zeros((0, 6))
            h = allv[:, 3] - allv[:, 1]
            row[w] = dict(n=len(allv), small=int((h < 50).sum()), persons=int((allv[:, 5] == 0).sum()),
                          mean_conf=round(float(allv[:, 4].mean()), 3) if len(allv) else 0)
        own[s] = row
    out["own_counts"] = own
    # agreement of s models vs yolo11m (pseudo-GT, conf>=0.4) on own videos
    ref = [w for w in a.models.split(",") if "11m" in w]
    if ref:
        agree = {}
        for s in OWN:
            for w in a.models.split(","):
                if w == ref[0]:
                    continue
                pa, pb = cache_path(work, w, s), cache_path(work, ref[0], s)
                if not (pa.exists() and pb.exists()):
                    continue
                _, da, _ = load_dets(pa); _, db, _ = load_dets(pb)
                tp = fp = fn = 0
                for x, y in zip(da, db):
                    y = y[y[:, 4] >= 0.4]
                    t_, fp_, fn_ = prf(x, [(0, *b[:4]) for b in y]); tp += t_; fp += fp_; fn += fn_
                agree.setdefault(w, {})[s] = dict(P=round(tp / max(tp + fp, 1) * 100, 1), R=round(tp / max(tp + fn, 1) * 100, 1))
        out["vs_11m_pseudoGT"] = agree
    Path(work / "detbench.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["own_counts"], indent=1)); print(json.dumps(out.get("vs_11m_pseudoGT"), indent=1))


# ---------------------------------------------------------------- motion gating what-if
def cmd_gating(a):
    work = Path(a.work)
    res = {}
    for s in OWN:
        dpath = cache_path(work, a.model, s)
        keys, dets, _ = load_dets(dpath)
        t = time.perf_counter(); diffs = []; prev = None
        for _, fr in own_video(s)():
            g = cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            g = cv2.GaussianBlur(g, (5, 5), 0)
            diffs.append(0.0 if prev is None else float(np.mean(np.abs(g - prev)))); prev = g
        diff_cost = (time.perf_counter() - t) * 1000 / max(len(diffs), 1)
        diffs = np.array(diffs)
        # baseline tracks from full detection
        upd, _ = make_tracker("bytetrack")
        def tracks_for(proc_mask):
            upd2, _ = make_tracker("bytetrack"); seen = set(); fr0 = None
            for i, ((_, fr), d) in enumerate(zip(own_video(s)(), dets)):
                if proc_mask[i]:
                    o = upd2(d, fr)
                    seen |= {int(r[4]) for r in o}
                if i > 400:  # tracks over first 80 s is plenty for a measured number
                    break
            return seen
        n = min(len(dets), 401)
        full = np.ones(len(dets), bool)
        base = tracks_for(full)
        row = {"frames": len(dets), "diff_ms": round(diff_cost, 2), "tracks_full(first80s)": len(base)}
        for thr in (0.5, 1.0, 2.0):
            mask = (diffs >= thr)
            # force one frame per second even when static (periodic refresh)
            mask[::5] = True
            kept = tracks_for(mask)
            # events missed = objects (detections) that appear only on skipped frames: count person/vehicle
            # detections on skipped frames with no detection within 1 s window processed -> approximated by
            # the number of detections on skipped frames
            skipped = ~mask
            det_on_skipped = int(sum(len(d) for d, sk in zip(dets, skipped) if sk))
            det_total = int(sum(len(d) for d in dets))
            row[f"thr{thr}"] = dict(skip_frac=round(float(skipped.mean()), 3), tracks=len(kept),
                                    det_on_skipped_frac=round(det_on_skipped / max(det_total, 1), 3))
        res[s] = row
        print(s, json.dumps(row), flush=True)
    Path(work / "gating.json").write_text(json.dumps(res, indent=1))


def cmd_unzip(a):
    work = Path(a.work); z = work / "dl" / "MOT15.zip"; out = work / "mot15"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        names = [n for n in zf.namelist() if any(f"/train/{s}/" in n for s in MOT_SEQS)]
        zf.extractall(out, names)
    print(len(names), "files extracted")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("detect", "track", "detbench", "gating", "unzip"):
        p = sp.add_parser(n); p.add_argument("--work", default=str(DEFAULT_WORK))
        p.add_argument("--model", default="yolo11s.pt"); p.add_argument("--force", action="store_true")
        p.add_argument("--trackers", default=""); p.add_argument("--models", default="yolo11s.pt,yolo26s.pt,yolo11m.pt")
    a = ap.parse_args()
    {"detect": cmd_detect, "track": cmd_track, "detbench": cmd_detbench, "gating": cmd_gating, "unzip": cmd_unzip}[a.cmd](a)
