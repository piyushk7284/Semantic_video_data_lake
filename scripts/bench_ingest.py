#!/usr/bin/env python
"""Reproducible ingest benchmark.

    PYTHONPATH=src python scripts/bench_ingest.py VIDEO [--db DIR] [--queries person,car,fire,weapon]
                                                  [--out result.json] [--sample-fps N]

Ingests VIDEO into a fresh temp lake (or --db), prints wall seconds, x-realtime (wall/duration),
tracklet count, per-class counts, a per-stage time breakdown (thread-time: stages that run
concurrently overlap, so they can sum to more than wall) and the top results for a few queries.
"""
import argparse, collections, json, os, shutil, sys, tempfile, threading, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

STAGES = collections.defaultdict(float)
_L = threading.Lock()


def _wrap(obj, name, stage):
    fn = getattr(obj, name)

    def w(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            with _L:
                STAGES[stage] += time.perf_counter() - t
    try:
        setattr(obj, name, w)
    except Exception:
        pass


def instrument(lake):
    """Time-wrap the heavy stages without changing behaviour."""
    prof = getattr(lake, "prof", None)
    if prof is not None:  # built-in profiler of the lake (preferred)
        return
    for n, st in (("detector", "yolo_track"), ("hazard_detector", "m_fire"), ("weapon_detector", "m_weapon"),
                  ("pose_detector", "m_pose"), ("ppe_detector", "m_ppe")):
        d = getattr(lake, n, None)
        if d is not None:
            _wrap(d, "track" if n == "detector" else "predict", st)
    for n, st in (("_run_gunshot_detector", "audio_gunshot"), ("_run_intrusion_detector", "intrusion"),
                  ("embed_tracklets_batch", "clip_embed"), ("_crop_feats", "clip_cropfeats"),
                  ("finalize_ingest", "finalize"), ("_update_tracklet", "update_tracklet")):
        _wrap(lake, n, st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--db")
    ap.add_argument("--queries", default="person,car,fire,weapon")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=5)
    a = ap.parse_args()

    from blue_lakehouse.lake import service
    tmp = tempfile.mkdtemp(prefix="bench_ingest_") if not a.db else a.db
    service.configure(db_path=os.path.join(tmp, "lancedb"), crops_dir=os.path.join(tmp, "crops"))
    t0 = time.perf_counter()
    lake = service.get_lake()
    load = time.perf_counter() - t0
    instrument(lake)

    t0 = time.perf_counter()
    res = service.ingest(a.video)
    wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    if hasattr(lake, "wait_post"):
        lake.wait_post()  # background gunshot/night-intrusion tagging (video is already queryable)
    post_wall = time.perf_counter() - t1
    dur = float(res.get("duration") or 0.0)
    stages = dict(STAGES)
    prof = getattr(lake, "prof", None)
    if prof is not None:
        stages.update(prof.snapshot())
    import lancedb
    tbl = lake.db.open_table(lake.table_name)
    df = tbl.to_pandas()
    classes = df["class_name"].value_counts().to_dict()

    print(f"\nvideo={a.video} duration={dur:.1f}s (model load {load:.1f}s, excluded)")
    print(f"INGEST wall={wall:.1f}s  x-realtime={wall / max(dur, 1e-9):.3f}  tracklets={len(df)}  "
          f"(+{post_wall:.1f}s background audio/night tagging after queryable)")
    print("classes:", dict(list(classes.items())[:12]))
    print("%-18s %8s %7s" % ("stage", "sec", "%wall"))
    for k, v in sorted(stages.items(), key=lambda kv: -kv[1]):
        print("%-18s %8.1f %6.0f%%" % (k, v, 100 * v / wall))

    qres = {}
    for q in [x.strip() for x in a.queries.split(",") if x.strip()]:
        t = time.perf_counter()
        ev = service.search(q, limit=a.limit)
        qres[q] = [(round(e["start"], 1), round(e["end"], 1), e["class_name"], round(e["score"], 1)) for e in ev]
        print(f"query {q!r} ({time.perf_counter() - t:.2f}s):", qres[q])
    if a.out:
        json.dump({"video": a.video, "wall": wall, "duration": dur, "xrt": wall / max(dur, 1e-9),
                   "tracklets": len(df), "post_wall": post_wall, "classes": classes, "stages": stages, "queries": qres,
                   "db": tmp}, open(a.out, "w"), indent=1, default=str)
    if not a.db:
        print("temp db kept at", tmp)


if __name__ == "__main__":
    main()
