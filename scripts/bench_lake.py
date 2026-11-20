"""LanceDB micro-benchmark: ingest rows/s, query p50/p95, get_event_row, list_videos.

Always run on a COPY of a lake (never on demo_lancedb itself):

    cp -R demo_lancedb /tmp/lake_copy
    PYTHONPATH=src .venv/bin/python scripts/bench_lake.py --db /tmp/lake_copy --mode legacy   # old access paths, raw lancedb
    PYTHONPATH=src .venv/bin/python scripts/bench_lake.py --db /tmp/lake_copy --mode current  # SemanticVideoDataLake (migrates the copy)

`legacy` reproduces the pre-tuning code paths against the table as it was (no event_id column, full-table scans,
vector column returned by search, one tbl.add per chunk); `current` uses the tuned lake. Heavy: loads CLIP+YOLO once
(take /private/tmp/claude-501/heavy.lock first on the 8 GB machine). Prints one JSON document.
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

QUERIES = ["person", "car", "truck", "dog", "fire", "smoke", "person walking", "a person falling down", "bicycle",
           "man wearing a helmet", "white car", "person with a bag", "bus", "motorcycle", "crowd of people",
           "person near a vehicle", "cell phone", "backpack", "cat", "person running", "traffic light", "weapon",
           "person lying on the floor", "forklift", "worker in a vest"]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round((p / 100.0) * (len(xs) - 1))))]


def stats(xs):
    return {"p50_ms": round(statistics.median(xs) * 1000, 2), "p95_ms": round(pct(xs, 95) * 1000, 2),
            "mean_ms": round(statistics.mean(xs) * 1000, 2), "n": len(xs)}


def fragments(tbl) -> int:
    try:
        return int(tbl.stats()["fragment_stats"]["num_fragments"])
    except Exception:
        return -1


def synthetic_rows(tbl, n):
    """n re-keyed copies of existing rows (with vectors) to emulate ingest batches."""
    src = tbl.search().limit(2000).to_arrow().to_pylist()
    rows = []
    k = 0
    while len(rows) < n:
        for r in src:
            d = dict(r)
            d.pop("_distance", None)
            d["video_id"] = f"bench_{k // 400}.mp4"
            d["video_path"] = f"/bench/{d['video_id']}"
            d["track_id"] = int(k)
            d["start_ts"] = float(k) * 0.37
            d["end_ts"] = d["start_ts"] + 1.0
            if "event_id" in d:
                d["event_id"] = ""
            rows.append(d)
            k += 1
            if len(rows) >= n:
                break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, help="path of a COPY of the lake")
    ap.add_argument("--mode", choices=["legacy", "current"], required=True)
    ap.add_argument("--ingest-rows", type=int, default=2000)
    ap.add_argument("--chunk-rows", type=int, default=25, help="rows produced per 20 s chunk (synthetic)")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()

    import lancedb
    from vitasense.lake.data_lake import SemanticVideoDataLake
    from vitasense.lake.ids import make_event_id

    scratch = tempfile.mkdtemp(prefix="bench_lake_")
    out = {"mode": a.mode, "db": a.db}
    if a.mode == "legacy":
        embedder = SemanticVideoDataLake(db_path=str(Path(scratch) / "embed_only"), crops_dir=str(Path(scratch) / "crops"))
        db = lancedb.connect(a.db)
        tbl = db.open_table("video_tracklets")
    else:
        embedder = SemanticVideoDataLake(db_path=a.db, crops_dir=str(Path(scratch) / "crops"))
        tbl = embedder._open()
    out["rows"] = tbl.count_rows()
    out["fragments_start"] = fragments(tbl)
    out["versions_start"] = len(tbl.list_versions())
    qvecs = {q: embedder.embed_text(q) for q in QUERIES}
    vids = sorted({r["video_id"] for r in tbl.search().select(["video_id"]).limit(10_000_000).to_arrow().to_pylist()})
    out["videos"] = len(vids)
    ev_src = tbl.search().select(["video_id", "track_id", "start_ts"]).limit(10_000_000).to_arrow().to_pylist()
    step = max(1, len(ev_src) // 50)
    sample = [(r["video_id"], int(r["track_id"]), float(r["start_ts"])) for r in ev_src[::step]][:50]
    sample_ids = [make_event_id(v, t, s) for v, t, s in sample]

    # ---------------- get_event_row ----------------
    if a.mode == "legacy":
        def get_event_row_old(eid, cache={}):
            ver = tbl.version
            idx = cache.get("idx")
            if idx is None or idx[0] != ver:
                df = tbl.search().select(["video_id", "track_id", "start_ts"]).limit(10_000_000).to_pandas()
                m = {}
                for v, t, s_ in zip(df["video_id"], df["track_id"], df["start_ts"]):
                    m[make_event_id(v, t, s_)] = (str(v), int(t), float(s_))
                idx = (ver, m)
                cache["idx"] = idx
            key = idx[1].get(eid)
            vid, trk, st = key
            cols = [c for c in tbl.schema.names if c != "vector"]
            df = tbl.search().where(
                f"video_id = '{vid}' AND track_id = {trk} AND start_ts > {st - 0.005} AND start_ts < {st + 0.005}"
            ).select(cols).limit(1).to_pandas()
            return df.iloc[0].to_dict()
        fn = get_event_row_old
    else:
        fn = embedder.get_event_row
    t0 = time.perf_counter()
    fn(sample_ids[0])
    out["get_event_row_first_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    ts = []
    for eid in sample_ids:
        t0 = time.perf_counter()
        assert fn(eid) is not None
        ts.append(time.perf_counter() - t0)
    out["get_event_row_warm"] = stats(ts)

    # ---------------- list_videos ----------------
    ts = []
    for _ in range(a.reps):
        if a.mode == "legacy":
            t0 = time.perf_counter()
            df = tbl.search().select(["video_id", "video_path", "class_name", "end_ts", "thumb_path", "crop_path"]).limit(10_000_000).to_pandas()
            res = [(vid, float(g["end_ts"].max()), len(g), sorted(g["class_name"].dropna().unique().tolist())) for vid, g in df.groupby("video_id", sort=True)]
            ts.append(time.perf_counter() - t0)
        else:
            embedder._videos_memo = None  # measure the aggregation, not the memo
            t0 = time.perf_counter()
            res = embedder.list_videos()
            ts.append(time.perf_counter() - t0)
    out["list_videos"] = stats(ts)
    if a.mode == "current":
        t0 = time.perf_counter()
        embedder.list_videos()
        out["list_videos_memoised_ms"] = round((time.perf_counter() - t0) * 1000, 3)

    # ---------------- query latency ----------------
    ts = []
    for _ in range(a.reps):
        for q in QUERIES:
            for vid in [None] + vids[:2]:
                t0 = time.perf_counter()
                if a.mode == "legacy":
                    sq = tbl.search(qvecs[q]).metric("cosine").limit(40)
                    if vid:
                        sq = sq.where(f"video_id = '{vid}'", prefilter=True)
                    sq.to_pandas()
                else:
                    sq = tbl.search(qvecs[q]).metric("cosine").limit(40).select([c for c in tbl.schema.names if c != "vector"] + ["_distance"])
                    if vid:
                        sq = sq.where(f"video_id = '{vid}'", prefilter=True)
                    sq.to_pandas()
                ts.append(time.perf_counter() - t0)
    out["ann_query"] = stats(ts)
    if a.mode == "current":
        ts = []
        for q in QUERIES:
            embedder._search_cache.clear()
            t0 = time.perf_counter()
            embedder.search_lake(q, limit=12, min_relevance=0)
            ts.append(time.perf_counter() - t0)
        out["search_lake_e2e_cold"] = stats(ts)

    # ---------------- ingest (write path, synthetic rows) ----------------
    rows = synthetic_rows(tbl, a.ingest_rows)
    sdb = lancedb.connect(str(Path(scratch) / "ingest_db"))
    chunk = a.chunk_rows
    wl = None
    if a.mode == "current":  # construct before timing: model loading is not part of the write path
        wl = SemanticVideoDataLake(db_path=str(Path(scratch) / "ingest_db"), crops_dir=str(Path(scratch) / "crops"))
    t0 = time.perf_counter()
    if a.mode == "legacy":
        t = None
        for i in range(0, len(rows), chunk):
            batch = [{k: v for k, v in r.items() if k != "event_id"} for r in rows[i:i + chunk]]
            if t is None:
                t = sdb.create_table("video_tracklets", data=batch)
            else:
                t.add(batch)
        w = time.perf_counter() - t0
        out["ingest"] = {"rows": len(rows), "secs": round(w, 3), "rows_per_s": round(len(rows) / w, 1),
                         "fragments_after": fragments(t), "versions_after": len(t.list_versions())}
    else:
        buf = []
        for n_chunk, i in enumerate(range(0, len(rows), chunk), 1):
            buf.extend(rows[i:i + chunk])
            if n_chunk == 1 or n_chunk % 3 == 0:
                wl.write_records(buf)
                buf = []
        if buf:
            wl.write_records(buf)
        t_write = time.perf_counter() - t0
        wl.optimize_table()
        w = time.perf_counter() - t0
        t = wl._open()
        out["ingest"] = {"rows": len(rows), "secs": round(w, 3), "write_only_secs": round(t_write, 3),
                         "rows_per_s": round(len(rows) / w, 1), "fragments_after": fragments(t),
                         "versions_after": len(t.list_versions()), "rows_in_table": t.count_rows()}
        # re-ingest the same rows: must not create duplicates
        wl.write_records(rows[:200])
        out["reingest_duplicates"] = wl._open().count_rows() - len(rows)
    out["indices"] = [(i.name, i.index_type, list(i.columns)) for i in (tbl.list_indices() if a.mode == "current" else tbl.list_indices())]
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
