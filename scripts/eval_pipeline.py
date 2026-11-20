#!/usr/bin/env python
"""Unified eval harness: alerts / search / lake-stats / tracking / all. Event-level (temporal IoU >= 0.3).

    PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py lake-stats --db demo_lancedb
    PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py alerts --scenario fall --split dev,test
    PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py search --split test [--scenario fall] [--k 10]
    PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py tracking
    PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py all

Datasets: evals/datasets/<scenario>.jsonl, one JSON per line:
  {video, scenario, negative, intervals:[{start,end,label}], split: dev|test, fps, duration, source, licence,
   bboxes?, queries?:[{text, intervals:[[s,e]]}]}
Outputs: evals/results/alerts_<scenario>.{json,md}, search.{json,md}, lake_stats.{json,md}, tracking.{json,md}.
Heavy caches (isolated lakes/dbs, observation + verifier caches, per-video results) live in evals/results/_cache
and make every run resumable. demo_lancedb is never written (lake-stats reads a copy). Heavy runs: take
/private/tmp/claude-501/heavy.lock first. Never run while Streamlit is up.
Promotion bar (scenarios/enabled.json): >=5 positive, >=8 negative videos, 0 false-alarm videos, recall >= 0.5,
all computed on TEST with the verifier threshold fit on DEV only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")

from vitasense.evals import metrics as M  # noqa: E402

DATASETS = Path(os.environ.get("EVAL_DATASETS") or ROOT / "evals" / "datasets")
RESULTS = Path(os.environ.get("EVAL_RESULTS") or ROOT / "evals" / "results")
CACHE = Path(os.environ.get("EVAL_CACHE") or RESULTS / "_cache")   # EVAL_RESULTS/EVAL_CACHE: isolated A/B runs
MIN_POS, MIN_NEG, MIN_RECALL = 5, 8, 0.5
REFRESH = False      # --refresh: recompute candidates + verifier scores (observation and embedding caches are kept)
UNSCORED_METHODS = {"persistence", "no_verifier"}
# dataset scenario name -> scenario id (extra aliases on top of name matching in the registry)
ALIASES = {"fall": 6, "fight": 30, "night_intrusion": 19, "intrusion": 19, "fire": 11, "explosion": 38, "weapon": 27,
           "burglary_intrusion": 26, "crowd_count": 39}


# ------------------------------------------------------------------ helpers
def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6   # bytes on darwin


def jdump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def jload(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def f3(x) -> str:
    return "-" if x is None or (isinstance(x, float) and x != x) else (f"{x:.3f}" if isinstance(x, float) else str(x))


def md_table(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(f3(r.get(c)) for c in cols) + " |")
    return "\n".join(out)


def _urfall_rgb(p: Path) -> Path:
    """The UR Fall mp4s in eval_data/urfall are 640x240 tiles: LEFT half = depth map, RIGHT half = RGB (both 4:3 squashed
    to 320x240). Fed whole, the person detector fires twice per frame and every box aspect ratio is halved (breaks any
    posture rule). Evaluate on the RGB half only (the real-world input); cropped copies are cached."""
    out = CACHE / "urfall_rgb" / p.name
    if not out.exists():
        import subprocess
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-vf", "crop=iw/2:ih:iw/2:0", "-c:v", "libx264", "-crf", "17",
                        "-preset", "fast", "-an", str(tmp)], check=True)
        tmp.replace(out)
    return out


def vid_path(rec: dict) -> Path:
    p = Path(rec["video"])
    if not p.is_absolute():
        p = next((b / p for b in (ROOT, ROOT / "eval_data", DATASETS) if (b / p).exists()), ROOT / p)
    if p.exists() and "urfall" in p.parts and rec.get("tile") != "rgb":
        return _urfall_rgb(p)
    return p


MIN_HEIGHT = int(os.environ.get("VITASENSE_EVAL_MIN_HEIGHT", "300"))   # low-resolution clips are out of scope (0 = keep all)
_DIMS = ROOT / "evals" / "results" / "_cache" / "video_dims.json"


def video_height(rel: str) -> int:
    """Frame height of a dataset video (cached; 0 if unreadable/missing, which keeps the record)."""
    cache = json.loads(_DIMS.read_text()) if _DIMS.exists() else {}
    if rel not in cache:
        h = 0
        try:
            import cv2
            cap = cv2.VideoCapture(str(ROOT / rel))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cap.release()
        except Exception:
            pass
        cache[rel] = h
        _DIMS.parent.mkdir(parents=True, exist_ok=True)
        _DIMS.write_text(json.dumps(cache))
    return cache[rel]


def load_dataset(name: str | None = None, split: list[str] | None = None, min_height: int | None = None) -> list[dict]:
    mh = MIN_HEIGHT if min_height is None else min_height
    files = [DATASETS / f"{name}.jsonl"] if name else sorted(DATASETS.glob("*.jsonl"))
    recs = []
    for f in files:
        if not f.exists():
            continue
        for ln in f.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                r.setdefault("scenario", f.stem)
                r.setdefault("negative", not r.get("intervals"))
                if r.get("media") != "audio" and mh and 0 < video_height(r["video"]) < mh:
                    continue
                if not split or r.get("split", "test") in split:
                    recs.append(r)
    return recs


def stratified_cap(recs: list[dict], cap: int | None, prefer_fine: bool = True) -> list[dict]:
    """Deterministic runtime cap: per (split, positive/negative) keep at most `cap` clips, ordered by md5 of the basename
    (same hash family as the dev/test split, so it is unbiased). Non-coarse labels first, then md5 order."""
    if not cap:
        return recs
    groups: dict = {}
    for r in recs:
        groups.setdefault((r.get("split", "test"), bool(r.get("negative"))), []).append(r)
    out = []
    for g in groups.values():
        g.sort(key=lambda r: ((1 if (prefer_fine and r.get("coarse")) else 0), hashlib.md5(Path(r["video"]).name.encode()).hexdigest()))
        out += g[:cap]
    return out


def dataset_names() -> list[str]:
    return sorted(f.stem for f in DATASETS.glob("*.jsonl")) if DATASETS.exists() else []


def resolve_scenario(arg: str) -> tuple[int, str]:
    """'6' / 'fall' / 'Fall detection' -> (scenario id, dataset name)."""
    from vitasense.scenarios import SCENARIOS
    a = str(arg).strip()
    if a.isdigit():
        sid = int(a)
        for n in dataset_names():
            try:
                if _name_to_id(n, SCENARIOS) == sid:
                    return sid, n
            except KeyError:
                pass
        return sid, next((k for k, v in ALIASES.items() if v == sid), a)
    return _name_to_id(a, SCENARIOS), a


def _name_to_id(name: str, SCENARIOS) -> int:
    n = name.lower().replace("-", "_")
    if n in ALIASES:
        return ALIASES[n]
    toks = n.split("_")
    for sid, s in SCENARIOS.items():
        if all(t in s["name"].lower() for t in toks):
            return int(sid)
    raise KeyError(f"cannot map scenario name '{name}' to an id; add it to ALIASES")


def video_duration(rec: dict) -> float:
    d = rec.get("duration")
    if d:
        return float(d)
    import cv2
    cap = cv2.VideoCapture(str(vid_path(rec)))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return float(n / max(fps, 1.0))


def key(p) -> str:
    return hashlib.md5(str(p).encode()).hexdigest()[:12]


# ------------------------------------------------------------------ alerts
def run_video_candidates(sid: int, rec: dict) -> dict:
    """Run scenario `sid` on one video in an isolated db (resumable); returns {"cands":[...], "ts":..}."""
    vp = vid_path(rec)
    db = CACHE / "alerts_db" / str(sid) / key(vp)
    done = db / "eval_candidates.json"
    c = None if REFRESH else jload(done)
    if c is not None:
        return c
    from vitasense.scenarios import run_for_video
    import vitasense.alerts as _alerts
    # validation runs evaluate scenarios that are not (yet) enabled: merge_alerts() drops every alert of a non-enabled scenario
    # (alerts._suppressed), which silently turned all 'yes' verdicts into nothing (alerts_fall.md showed recall 0.00 for that reason).
    _alerts._suppressed = lambda a: False
    t0 = time.time()
    shared = CACHE / "obs_shared"              # one observation cache for all scenarios (keyed by content hash + pass set)
    shared.mkdir(parents=True, exist_ok=True)
    db.mkdir(parents=True, exist_ok=True)
    if not (db / "obs_cache").exists():
        (db / "obs_cache").symlink_to(shared)
    run_for_video(str(vp), [sid], db_dir=str(db), include_candidates=True, write=True)
    rows = []
    for fn in ("alerts.json", "audit_rejected.json"):
        for a in jload(db / fn, []) or []:
            if int(a.get("scenario_id", -1)) == sid:
                rows.append(dict(start=float(a["start"]), end=float(a["end"]), score=float(a.get("verifier_score") or 0.0),
                                 verdict=a.get("verdict"), method=a.get("verifier_method"), threshold=a.get("verifier_threshold"),
                                 reason=a.get("verifier_reason"), published=(fn == "alerts.json"), scores=a.get("verifier_scores") or {}, rule_score=a.get("rule_score"),
                                 rule_reason=a.get("rule_reason"), evidence=a.get("evidence_paths") or []))
    out = dict(video=str(rec["video"]), cands=rows, seconds=round(time.time() - t0, 1), rss_mb=round(rss_mb()))
    jdump(done, out)
    return out


def _scored(c: dict) -> bool:
    return c.get("method") not in UNSCORED_METHODS


def preds_at(cands: list[dict], thr: float | None) -> list[dict]:
    """thr None -> the pipeline's own verdict (current calibration); else scored candidates with score >= thr."""
    if thr is None:
        return [c for c in cands if c.get("published") or c.get("verdict") == "yes"]
    return [c for c in cands if _scored(c) and c["score"] >= thr]


def evaluate_split(items: list[tuple[dict, list[dict]]], thr: float | None) -> dict:
    pos = [(r, c) for r, c in items if not r.get("negative")]
    neg = [(r, c) for r, c in items if r.get("negative")]
    pairs, fa_videos, fp_in_neg = [], 0, 0
    for r, c in neg:
        n = len(preds_at(c, thr))
        fa_videos += n > 0
        fp_in_neg += n
    for r, c in pos:
        pairs.append(([(p["start"], p["end"]) for p in preds_at(c, thr)], [(i["start"], i["end"]) for i in r["intervals"]]))
    for r, c in neg:
        pairs.append(([(p["start"], p["end"]) for p in preds_at(c, thr)], []))
    prf = M.event_prf(pairs)
    total_s = sum(video_duration(r) for r, _ in items)
    pos_vid_hit = sum(1 for p, g in pairs[:len(pos)] if M.match_events(p, g)["pairs"])
    return dict(n_pos=len(pos), n_neg=len(neg), n_videos=len(items), thr=thr, **prf, fa_videos=int(fa_videos),
                fp_events_in_neg=int(fp_in_neg), fa_per_hour=M.false_alarms_per_hour(prf["fp"], total_s),
                video_recall=(pos_vid_hit / len(pos)) if pos else None, hours=total_s / 3600.0)


def fit_threshold(dev_items) -> float | None:
    """Lowest scored-candidate threshold giving 0 false-alarm negative videos on DEV (None if no dev data)."""
    if not dev_items:
        return None
    neg = [c for r, c in dev_items if r.get("negative")]
    scores = sorted({c["score"] for _, cs in dev_items for c in cs if _scored(c)})
    if not scores:
        return None
    max_neg = max((c["score"] for cs in neg for c in cs if _scored(c)), default=None)
    if max_neg is None:
        return min(scores)
    higher = [s for s in scores if s > max_neg]
    return (min(higher) if higher else round(max_neg + 1e-3, 4))


def score_dist(items) -> dict:
    d = {}
    for label, sel in (("pos", lambda r: not r.get("negative")), ("neg", lambda r: r.get("negative"))):
        best = []
        for r, cs in items:
            if sel(r):
                sc = [c["score"] for c in cs if _scored(c)]
                best.append(max(sc) if sc else 0.0)
        d[label] = dict(n=len(best), min=min(best) if best else None, p50=M.percentile(best, 50) if best else None,
                        max=max(best) if best else None, per_video_best=[round(x, 3) for x in best])
    return d


def verdict_of(test: dict | None) -> dict:
    if not test:
        return dict(promote=False, reasons=["no test data"])
    why = []
    if test["n_pos"] < MIN_POS: why.append(f"n_pos {test['n_pos']} < {MIN_POS}")
    if test["n_neg"] < MIN_NEG: why.append(f"n_neg {test['n_neg']} < {MIN_NEG}")
    if test["fa_videos"] > 0: why.append(f"{test['fa_videos']} false-alarm negative video(s)")
    if (test["recall"] or 0) < MIN_RECALL: why.append(f"recall {test['recall']:.2f} < {MIN_RECALL}")
    return dict(promote=not why, reasons=why or ["bar met"])


def cmd_alerts(a):
    global REFRESH
    REFRESH = bool(getattr(a, "refresh", False))
    if getattr(a, "raw", False):                 # calibration run: record every feature of every candidate, no early exits
        os.environ["VITASENSE_VERIFIER_RAW"] = "1"
    splits = [s for s in a.split.split(",") if s]
    names = [a.scenario] if a.scenario else dataset_names()
    if not names:
        print("no evals/datasets/*.jsonl found"); return 1
    for nm in names:
        sid, dname = resolve_scenario(nm)
        out_name = dname
        if getattr(a, "dataset", None):        # run scenario `sid` on another dataset file (e.g. 19 night intrusion on burglary_intrusion)
            dname = a.dataset
            out_name = f"{dname}__s{sid}"
        recs = load_dataset(dname)
        if getattr(a, "pos_filter", None):     # keep only positives whose video path matches the regex (negatives are kept)
            recs = [r for r in recs if r.get("negative") or re.search(a.pos_filter, r["video"])]
        if recs and not a.no_normal and dname != "normal":      # shared normal-scene negatives enlarge every scenario's negative pool
            recs += [r for r in load_dataset("normal") if r.get("negative")]
        if not recs:
            print(f"[{dname}] no records"); continue
        recs = stratified_cap(recs, getattr(a, "cap", None))
        by_split = {s: [] for s in ("dev", "test")}
        skipped = [r for r in recs if r.get("duration") and r["duration"] > a.max_duration]
        if skipped:
            print(f"[{dname}] skipping {len(skipped)} videos longer than {a.max_duration:.0f}s (cost cap)", flush=True)
        recs = [r for r in recs if r not in skipped]
        for r in recs:
            if not vid_path(r).exists():
                print(f"[{dname}] missing video {r['video']}, skipped", flush=True); continue
            if r.get("split", "test") in splits or r.get("split") == "dev":   # dev is always needed for threshold fit
                c = run_video_candidates(sid, r)
                by_split[r.get("split", "test")].append((r, c["cands"]))
                print(f"[{dname}] {r['video']} ({r.get('split')}) {len(c['cands'])} candidates", flush=True)
        thr = fit_threshold(by_split["dev"])
        res = dict(scenario=out_name, scenario_id=sid, fitted_threshold_dev=thr, splits={})
        for s in ("dev", "test"):
            its = by_split[s]
            if not its:
                continue
            res["splits"][s] = dict(current_verdict=evaluate_split(its, None), at_dev_fitted_thr=evaluate_split(its, thr) if thr is not None else None,
                                    verifier_scores=score_dist(its))
        test = res["splits"].get("test")
        op = (test["at_dev_fitted_thr"] or test["current_verdict"]) if test else None
        res["promotion_verdict"] = verdict_of(op)
        res["promotion_basis"] = "test split, dev-fitted threshold" if test and test["at_dev_fitted_thr"] else "test split, current calibration (no dev data to fit)"
        jdump(RESULTS / f"alerts_{out_name}.json", res)
        (RESULTS / f"alerts_{out_name}.md").write_text(alerts_md(res))
        print(f"[{dname}] verdict: {res['promotion_verdict']}")
    return 0


def alerts_md(res: dict) -> str:
    rows = []
    for s, d in res["splits"].items():
        for k in ("current_verdict", "at_dev_fitted_thr"):
            if d.get(k):
                rows.append(dict(split=s, operating_point=k, **d[k]))
    cols = ["split", "operating_point", "thr", "n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "f1", "fa_videos", "fa_per_hour", "video_recall"]
    out = [f"# Alerts eval: {res['scenario']} (id {res['scenario_id']})", "",
           f"Threshold fit on dev (0 false-alarm negative videos): {f3(res['fitted_threshold_dev'])}. Basis: {res['promotion_basis']}.", "",
           md_table(rows, cols), "", f"Promotion verdict: **{'PROMOTE' if res['promotion_verdict']['promote'] else 'NOT YET'}** ({'; '.join(res['promotion_verdict']['reasons'])})", "",
           "Verifier best-score per video:", ""]
    for s, d in res["splits"].items():
        for lab in ("pos", "neg"):
            v = d["verifier_scores"][lab]
            out.append(f"- {s}/{lab}: n={v['n']} min={f3(v['min'])} p50={f3(v['p50'])} max={f3(v['max'])}")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ search
def cmd_search(a):
    from vitasense.lake import service
    from vitasense.lake.ids import make_video_id
    splits = [s for s in a.split.split(",") if s]
    names = [a.scenario] if a.scenario else dataset_names()
    sys.path.insert(0, str(DATASETS))
    from queries_templates import template_queries
    recs = []
    for n in names:
        for r in load_dataset(resolve_scenario(n)[1] if a.scenario else n, splits):
            r["_tmpl"] = not r.get("queries")
            if r["_tmpl"]:
                r["queries"] = template_queries(r)
            if r["queries"]:
                recs.append(r)
    if not recs:
        print("no records with queries"); return 1
    service.configure(db_path=str(CACHE / "search_db"), crops_dir=str(CACHE / "search_crops"))
    cache_f = CACHE / "search_results.json"
    cache = jload(cache_f, {})
    per_q, lat, ingest_rss = [], [], 0.0
    for r in recs:
        vp = vid_path(r)
        if not vp.exists():
            print(f"missing {r['video']}"); continue
        vid = make_video_id(str(vp))
        if not service.indexed_stages(str(vp))["primary"]:
            t0 = time.time(); service.ingest_primary(str(vp))
            print(f"ingested {vp.name} in {time.time()-t0:.0f}s rss {rss_mb():.0f}MB", flush=True)
        for q in r["queries"]:
            ck = f"v3|{vid}|{q['text']}|{a.k}|{a.min_rel}|{a.min_dur}|lf{os.environ.get('VITASENSE_LABEL_FILTER', '1')}|pk{os.environ.get('VITASENSE_LABEL_PACK', 'all')}|{getattr(a, 'label_pack', None) or ''}"
            if ck not in cache:
                t0 = time.perf_counter()
                ev = service.search(q["text"], video_id=vid, min_rel=a.min_rel, limit=a.k, min_dur=a.min_dur, label_pack=getattr(a, "label_pack", None))
                cache[ck] = dict(ms=(time.perf_counter() - t0) * 1000,
                                 segs=[dict(start=e["start"], end=e["end"], pstart=e.get("play_start"), pend=e.get("play_end"), cls=e.get("class_name"), score=e.get("score")) for e in ev])
                jdump(cache_f, cache)
            c = cache[ck]
            segs = [(s["start"], s["end"]) for s in c["segs"]]
            gts = [tuple(i) for i in q["intervals"]]
            frag = M.fragmentation(segs, gts)
            tgt = query_target(q["text"], r["_tmpl"])
            per_q.append(dict(video=r["video"], query=q["text"], coarse=bool(r.get("coarse")), template=r["_tmpl"], target=tgt, n_results=len(segs), p_at_1=M.precision_at_k(segs, gts, 1),
                              p_at_5=M.precision_at_k(segs, gts, 5), p_at_k=M.precision_at_k(segs, gts, a.k),
                              recall=M.event_recall(segs, gts), frag_mean=frag["mean"] if frag["mean"] else None,
                              durations=[e - s for s, e in segs], disp=[(x["pend"] - x["pstart"]) for x in c["segs"] if x.get("pend") is not None], ms=c["ms"]))
            lat.append(c["ms"])
    groups = search_groups(per_q)
    durs = [d for q in per_q for d in q["durations"]]
    ddurs = [d for q in per_q for d in q["disp"]]
    summ = dict(n_queries=len(per_q), k=a.k, min_rel=a.min_rel, splits=splits,
                p_at_1=M.mean_over(q["p_at_1"] for q in per_q), p_at_5=M.mean_over(q["p_at_5"] for q in per_q),
                p_at_k=M.mean_over(q["p_at_k"] for q in per_q), recall=M.mean_over(q["recall"] for q in per_q),
                fragmentation_mean=M.mean_over(q["frag_mean"] for q in per_q),
                fragmentation_median=M.percentile([q["frag_mean"] for q in per_q if q["frag_mean"]], 50) if any(q["frag_mean"] for q in per_q) else None,
                duration=M.duration_stats(durs), display_duration=M.duration_stats(ddurs), latency_ms_p50=M.percentile(lat, 50) if lat else None,
                latency_ms_p95=M.percentile(lat, 95) if lat else None, peak_rss_mb=round(rss_mb()), groups=groups)
    for q in per_q:
        q.pop("durations"); q.pop("disp")
    jdump(RESULTS / "search.json", dict(summary=summ, per_query=per_q))
    s = summ
    md = ["# Search eval", "", f"{s['n_queries']} queries, k={s['k']}, min_relevance={s['min_rel']}, splits={','.join(splits)}", "",
          md_table([dict(metric=k, value=s[k]) for k in ("p_at_1", "p_at_5", "p_at_k", "recall", "fragmentation_mean", "fragmentation_median",
                                                       "latency_ms_p50", "latency_ms_p95", "peak_rss_mb")], ["metric", "value"]), "",
          "## Report splits (headline = non-coarse queries whose target is an indexable lake class)", "",
          md_table([dict(group=k, **v) for k, v in groups.items()], ["group", "n", "p_at_1", "p_at_5", "p_at_k", "recall"]), "",
          "Clip durations (s): " + ", ".join(f"{k}={f3(v)}" for k, v in s["duration"].items()), "", "Display durations after pad/min-length (s): " + ", ".join(f"{k}={f3(v)}" for k, v in s["display_duration"].items()), "", "## Per query", "",
          md_table(per_q, ["video", "query", "n_results", "p_at_1", "p_at_5", "recall", "frag_mean"]), ""]
    (RESULTS / "search.md").write_text("\n".join(md))
    print(json.dumps(summ, indent=1, default=float))
    return 0


# ------------------------------------------------------------------ search report splits
LAKE_KW = {"person": r"\b(person|people|man|men|woman|women|pedestrians?|crowd|worker|child|boy|girl|driver|rider|passenger|someone|he|she)\b",
           "car": r"\b(cars?|vehicles?|trucks?|vans?|buses|bus|suv|taxi|motorcycles?|motorbikes?|bicycles?|bike)\b"}


def query_target(text: str, template: bool) -> str:
    """Target class a query needs from the lake: person / car / not_lake (fall = pose event; text-only = no indexable class named)."""
    t = text.lower()
    if re.search(r"\bfall(s|ing|en)?\b|\bfell\b|\bcollaps", t):
        return "not_lake"
    for k, rx in LAKE_KW.items():
        if re.search(rx, t):
            return k
    return "not_lake"


def search_groups(per_q: list) -> dict:
    """Headline split: (a) non-coarse + lake-class target, (b) all (old numbers). Plus diagnostic subsets."""
    def agg(qs):
        r = dict(n=len(qs))
        for m in ("p_at_1", "p_at_5", "p_at_k", "recall"):
            r[m] = M.mean_over(q[m] for q in qs) if qs else None
        return r
    lake = lambda q: q["target"] != "not_lake"
    sets = {
        "headline: non-coarse + lake-class target": [q for q in per_q if not q["coarse"] and lake(q)],
        "all queries (old definition)": per_q,
        "  non-coarse + lake-class: UCA/NL": [q for q in per_q if not q["coarse"] and lake(q) and not q["template"]],
        "  non-coarse + lake-class: template": [q for q in per_q if not q["coarse"] and lake(q) and q["template"]],
        "coarse + lake-class target": [q for q in per_q if q["coarse"] and lake(q)],
        "target not an indexable lake class (fall / text-only)": [q for q in per_q if not lake(q)],
        "  of which fall": [q for q in per_q if not lake(q) and re.search(r"fall|fell|collaps", q["query"].lower())],
        "  of which text-only": [q for q in per_q if not lake(q) and not re.search(r"fall|fell|collaps", q["query"].lower())],
    }
    return {k: agg(v) for k, v in sets.items()}


# ------------------------------------------------------------------ lake-stats
def cmd_lake_stats(a):
    import numpy as np
    import lancedb
    src = Path(a.db)
    dst = CACHE / "lake_stats_copy" / src.name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src / "video_tracklets.lance", dst / "video_tracklets.lance")
    t = lancedb.connect(str(dst)).open_table("video_tracklets")
    df = t.to_arrow().select(["track_id", "class_name", "bbox", "duration_sec", "video_id"]).to_pandas()
    d = df["duration_sec"].astype(float).to_numpy()
    area = np.array([max(0.0, (b[2] - b[0])) * max(0.0, (b[3] - b[1])) if b is not None and len(b) >= 4 else np.nan for b in df["bbox"]])
    df["area"] = area
    res = dict(db=str(src), rows=int(len(df)), overall=M.duration_stats(d.tolist()), per_class=[], per_track_id_range=[],
               small_box_area_thr=a.small_area)
    for c, g in df.groupby("class_name"):
        st = M.duration_stats(g["duration_sec"].tolist())
        sm = g[g["area"] < a.small_area]
        res["per_class"].append(dict(cls=c, n=int(len(g)), median_s=st["p50"], share_lt_2s=st["share_lt_short"], share_zero=st["share_zero"],
                                     n_small_box=int(len(sm)), small_share=len(sm) / len(g),
                                     small_median_s=M.percentile(sm["duration_sec"].tolist(), 50) if len(sm) else None))
    res["per_class"].sort(key=lambda r: -r["n"])
    edges = [(0, 10), (10, 100), (100, 1000), (1000, 20000), (20000, 10**9)]
    for lo, hi in edges:
        g = df[(df["track_id"] >= lo) & (df["track_id"] < hi)]
        if len(g):
            st = M.duration_stats(g["duration_sec"].tolist())
            res["per_track_id_range"].append(dict(range=f"{lo}-{hi}", n=int(len(g)), median_s=st["p50"], share_lt_2s=st["share_lt_short"], share_zero=st["share_zero"]))
    sm = df[df["area"] < a.small_area]
    res["small_box_class_histogram"] = {k: int(v) for k, v in sm["class_name"].value_counts().head(20).items()}
    res["class_histogram"] = {k: int(v) for k, v in df["class_name"].value_counts().head(30).items()}
    jdump(RESULTS / "lake_stats.json", res)
    o = res["overall"]
    md = [f"# Lake stats ({src.name}, read-only copy)", "",
          f"rows={res['rows']}  median={f3(o['p50'])}s  p25={f3(o['p25'])}s  p75={f3(o['p75'])}s  share<2s={f3(o['share_lt_short'])}  share==0s={f3(o['share_zero'])}", "",
          "## Per class (top 20)", "", md_table(res["per_class"][:20], ["cls", "n", "median_s", "share_lt_2s", "share_zero", "n_small_box", "small_share", "small_median_s"]), "",
          "## Per track-id range", "", md_table(res["per_track_id_range"], ["range", "n", "median_s", "share_lt_2s", "share_zero"]), "",
          f"## Small-box (normalised area < {a.small_area}) class histogram", "", json.dumps(res["small_box_class_histogram"]), ""]
    (RESULTS / "lake_stats.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


# ------------------------------------------------------------------ tracking
def load_mot_gt(b) -> dict:
    """bboxes: path to MOT gt.txt (frame,id,x,y,w,h,conf,...) or list of [frame,id,x,y,w,h] -> {frame:[(id,x1,y1,x2,y2)]}"""
    rows = []
    if isinstance(b, str):
        p = Path(b) if Path(b).is_absolute() else ROOT / b
        rows = [ln.split(",") for ln in p.read_text().splitlines() if ln.strip()]
    else:
        rows = b
    gt: dict[int, list] = {}
    for p in rows:
        if len(p) > 6 and float(p[6]) <= 0:
            continue
        if len(p) == 9 and int(float(p[7])) != 1:     # MOT17 (9 cols, col 7 = class; 1 = pedestrian). MOT15 has 10 cols whose col 7 is x3d (was wrongly read as class -> empty gt)
            continue
        f, i, x, y, w, h = int(float(p[0])), int(float(p[1])), *map(float, p[2:6])
        gt.setdefault(f, []).append((i, x, y, x + w, y + h))
    return gt


def cmd_tracking(a):
    import cv2
    import numpy as np
    import bench_track as B
    recs = [r for r in load_dataset(None, [s for s in a.split.split(",") if s]) if r.get("bboxes")]
    seen = set(); recs = [r for r in recs if not (r["video"] in seen or seen.add(r["video"]))]   # crowd_count and dwell records share videos
    if not recs:
        print("no records with bboxes (MOT ground truth) yet"); jdump(RESULTS / "tracking.json", dict(sequences=[], note="no bboxes in datasets"))
        return 0
    model, dev = B.load_model(a.model)
    out = []
    for r in recs:
        vp = vid_path(r)
        gt = load_mot_gt(r["bboxes"])
        cap = cv2.VideoCapture(str(vp)); fps = cap.get(cv2.CAP_PROP_FPS) or r.get("fps") or 25.0
        step = max(1, round(fps / B.TARGET_FPS)); frames, i = [], 0
        while True:
            ok = cap.grab()
            if not ok: break
            i += 1                                    # MOT frames are 1-based
            if (i - 1) % step == 0:
                ok, fr = cap.retrieve()
                if ok: frames.append((i, fr))
        cap.release()
        run_idx = list(range(len(frames)))
        if os.environ.get("VITASENSE_MOTION_GATE", "0") not in ("0", "", "false"):   # same gate as ingest; skipped frames carry tracks
            from vitasense.detectors.motion_gate import MotionGate
            g = MotionGate(); run_idx = [k for k, (fi, fr) in enumerate(frames) if g.update(fr, (fi - 1) / fps)]
        sub = [frames[k] for k in run_idx]
        dets = [d for _, d, _ in B.detect_stream(model, dev, iter(sub), classes=[0])]
        tr_sub, _ = B.run_tracker("bytetrack", dets, iter(sub))
        tr, j, last = [], -1, np.zeros((0, 5))
        for k in range(len(frames)):
            if j + 1 < len(run_idx) and run_idx[j + 1] == k:
                j += 1; last = tr_sub[j]
            tr.append(last)
        trf = [t[:, [4, 0, 1, 2, 3]] for t in tr]
        gtf = [np.array([list(x) for x in gt.get(f, [])]).reshape(-1, 5) for f, _ in frames]
        s = M.mot_scores(gtf, trf)
        out.append(dict(video=r["video"], split=r.get("split"), frames=len(frames), detected=len(run_idx), **s))
        print(out[-1], flush=True)
    jdump(RESULTS / "tracking.json", dict(model=a.model, tracker="bytetrack", sequences=out))
    (RESULTS / "tracking.md").write_text("# Tracking eval\n\n" + md_table(out, ["video", "split", "frames", "detected", "idf1", "id_switches", "mota"]) + "\n")
    return 0


def cmd_all(a):
    rc = cmd_lake_stats(argparse.Namespace(db=a.db, small_area=0.005))
    rc |= cmd_alerts(argparse.Namespace(scenario=None, split="dev,test", no_normal=False, max_duration=300.0)) if dataset_names() else 0
    rc |= cmd_search(argparse.Namespace(scenario=None, split="dev,test", k=10, min_rel=50.0)) if dataset_names() else 0
    rc |= cmd_tracking(argparse.Namespace(split="dev,test", model="yolo11s.pt"))
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("alerts"); p.add_argument("--scenario"); p.add_argument("--no-normal", action="store_true", help="do not add normal.jsonl negatives"); p.add_argument("--split", default="dev,test")
    p.add_argument("--raw", action="store_true", help="calibration run (VITASENSE_VERIFIER_RAW=1): full feature rows, decisions simulated by eval_fit.py")
    p.add_argument("--dataset", help="dataset file to evaluate the scenario on (default: the scenario's own)")
    p.add_argument("--pos-filter", dest="pos_filter", help="regex on the video path: keep only matching positives")
    p.add_argument("--cap", type=int, default=None, help="max clips per (split, pos/neg) group, deterministic md5 order, non-coarse first")
    p.add_argument("--refresh", action="store_true", help="recompute candidates/verifier scores (keeps observation + embedding caches)")
    p.add_argument("--max-duration", dest="max_duration", type=float, default=300.0, help="skip videos longer than this many seconds (cost cap; documented in the results)"); p.set_defaults(f=cmd_alerts)
    p = sub.add_parser("search"); p.add_argument("--scenario"); p.add_argument("--split", default="dev,test")
    p.add_argument("--k", type=int, default=10); p.add_argument("--min-rel", dest="min_rel", type=float, default=50.0); p.add_argument("--min-dur", dest="min_dur", type=float, default=1.0); p.add_argument("--label-pack", dest="label_pack", default=None); p.set_defaults(f=cmd_search)
    p = sub.add_parser("lake-stats"); p.add_argument("--db", default="demo_lancedb"); p.add_argument("--small-area", type=float, default=0.005); p.set_defaults(f=cmd_lake_stats)
    p = sub.add_parser("tracking"); p.add_argument("--split", default="dev,test"); p.add_argument("--model", default="yolo11s.pt"); p.set_defaults(f=cmd_tracking)
    p = sub.add_parser("all"); p.add_argument("--db", default="demo_lancedb"); p.set_defaults(f=cmd_all)
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    sys.exit(a.f(a) or 0)


if __name__ == "__main__":
    main()
