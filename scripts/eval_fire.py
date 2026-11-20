#!/usr/bin/env python
"""Fire / smoke / explosion flagging eval: temporal-cue redesign vs the YOLO-only baseline. DEV fits, TEST reports.

    PYTHONPATH=src .venv/bin/python scripts/eval_fire.py extract [--cap-pos 30] [--cap-neg 40] [--max-duration 300]
    PYTHONPATH=src .venv/bin/python scripts/eval_fire.py fit [--write]

extract: one cheap decode per video (detectors/fire_cues.cue_series, 4 fps, 160 px) + both specialist YOLO weights on every
         2nd sample (firedetect-11s.pt and fire_smoke_yolov8n.pt, imgsz 640). Cached per video in evals/results/_cache/fire.
         Take /private/tmp/claude-501/heavy.lock first; never run with Streamlit up.
fit:     simulates fire_events / explosion_events offline, grid-searches thresholds on DEV only (max dev event recall at 0
         false-alarm negative videos), reports DEV and TEST, coarse and non-coarse positives separately
         (event-level IoU >= 0.3, precision / recall / false alarms per hour), writes evals/results/fire_cues_fit.{json,md}.
Samples: fire.jsonl + explosion.jsonl positives (capped, stratified, non-coarse first, md5 order) and negatives from
         normal.jsonl + the Bilkent hard negatives (car lights, empty rooms) in fire.jsonl.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")
import eval_pipeline as E  # noqa: E402
from vitasense.detectors import fire_cues as FC  # noqa: E402
from vitasense.evals import metrics as M  # noqa: E402

CACHE = E.CACHE / "fire"
WEIGHTS = {"fd11s": "firedetect-11s.pt", "fdn8": "fire_smoke_yolov8n.pt"}
MIN_POS, MIN_NEG, MIN_RECALL = 5, 8, 0.5


def sample(cap_pos: int, cap_neg: int, max_dur: float):
    fire, expl, normal = (E.load_dataset(n) for n in ("fire", "explosion", "normal"))
    hard_neg = [r for r in fire if r.get("negative")]
    ok = lambda rs: [r for r in rs if E.vid_path(r).exists()]
    # negatives are analysed for their first max_dur seconds (fixed window, never dropped); a positive whose event starts
    # after the window cannot be scored and is dropped
    inwin = lambda rs: [r for r in rs if all(i["start"] < max_dur for i in r["intervals"])]
    negs = ok(E.stratified_cap(ok([r for r in normal if r.get("negative")]), cap_neg)) + ok(hard_neg)
    pos_f = ok(inwin(E.stratified_cap([r for r in fire if not r.get("negative")], cap_pos * 4)))   # all fire positives are few
    pos_e = ok(inwin(E.stratified_cap([r for r in expl if not r.get("negative")], cap_pos)))
    return dict(fire=pos_f, explosion=pos_e, neg=negs)


def extract_video(rec: dict, models: dict, max_dur: float) -> dict:
    vp = E.vid_path(rec)
    f = CACHE / (E.key(vp) + ".json")
    c = E.jload(f)
    if c:
        return c
    t0 = time.time()
    series, frames = FC.cue_series(str(vp), max_seconds=max_dur, keep_frames_every=2)
    dets = {k: [] for k in models}
    for k, m in models.items():
        for i in range(0, len(frames), 8):
            batch = frames[i:i + 8]
            try:
                res = m.predict([fr for _, fr in batch], conf=0.25, verbose=False, imgsz=640, device=DEV)
            except Exception:
                res = m.predict([fr for _, fr in batch], conf=0.25, verbose=False, imgsz=640, device="cpu")
            for (t, _), r in zip(batch, res):
                for b in r.boxes:
                    x1, y1, x2, y2 = (float(v) for v in b.xyxyn[0])
                    dets[k].append(dict(t=round(t, 2), conf=float(b.conf[0]), cls=r.names[int(b.cls[0])].lower(),
                                        area=(x2 - x1) * (y2 - y1)))
    out = dict(video=str(rec["video"]), series=[{k: round(v, 5) for k, v in s.items()} for s in series], dets=dets,
               span=series[-1]["t"] if series else 0.0, seconds=round(time.time() - t0, 1))
    E.jdump(f, out)
    return out


DEV = "cpu"


def cmd_demo(a):
    """Every demo_sources clip (full length up to --max-duration): current rule vs the fitted redesign. The only true
    fire is locker_room_fire_315s.mp4 (from ~15 s); every event elsewhere is a false alarm (car lights, lamps ...)."""
    global DEV
    from vitasense.scenarios.observations import _device, _yolo
    DEV = _device()
    models = {k: _yolo(w) for k, w in WEIGHTS.items()}
    best = json.loads((E.RESULTS / "fire_cues_fit.json").read_text())["fire"]["best"]
    base = dict(weights="fd11s", yolo_conf=0.4, min_hits=3, min_dur=0.0, min_density=0.0, cut_corr=-2.0, max_red_ratio=9.0,
                need_motion_colour=False, min_cue=0.0)
    rows = ["| clip | fire hits fd11s / fdn8 | current rule events | redesign events |", "|---|---|---|---|"]
    for vp in sorted((ROOT / "demo_sources").glob("*.mp4")):
        c = extract_video(dict(video=str(vp)), models, a.max_duration)
        nb, nr = preds("fire", c, base), preds("fire", c, best)
        fmt = lambda ev: f"{len(ev)} " + ", ".join(f"{e['start']:.0f}-{e['end']:.0f}s" for e in ev[:4])
        rows.append(f"| {vp.name} | {sum(d['conf'] >= .4 for d in c['dets']['fd11s'])} / {sum(d['conf'] >= .4 for d in c['dets']['fdn8'])} | {fmt(nb)} | {fmt(nr)} |")
        print(rows[-1], flush=True)
    (E.RESULTS / "fire_demo.md").write_text("# Demo clips: current fire rule vs cue redesign\n\nlocker_room_fire_315s.mp4 is the only real fire (from ~15 s). Everything else is a false alarm.\n\n" + "\n".join(rows) + "\n")


def cmd_cues(a):
    """Model-free: recompute only the cue series (after a fire_cues change) and keep the cached YOLO detections."""
    S = sample(a.cap_pos, a.cap_neg, a.max_duration)
    allr = {E.key(E.vid_path(r)): r for g in S.values() for r in g}
    for i, r in enumerate(allr.values()):
        f = CACHE / (E.key(E.vid_path(r)) + ".json")
        c = E.jload(f)
        if not c:
            continue
        series, _ = FC.cue_series(str(E.vid_path(r)), max_seconds=a.max_duration)
        c["series"] = [{k: round(v, 5) for k, v in s.items()} for s in series]
        c["span"] = series[-1]["t"] if series else 0.0
        E.jdump(f, c)
        if i % 25 == 0:
            print(i, len(allr), flush=True)


def cmd_extract(a):
    global DEV
    from vitasense.scenarios.observations import _device, _yolo
    DEV = _device()
    models = {k: _yolo(w) for k, w in WEIGHTS.items()}
    S = sample(a.cap_pos, a.cap_neg, a.max_duration)
    allr = {E.key(E.vid_path(r)): r for g in S.values() for r in g if a.split in ("both", r["split"])}
    print({k: len(v) for k, v in S.items()}, "unique", len(allr), flush=True)
    for i, r in enumerate(allr.values()):
        c = extract_video(r, models, a.max_duration)
        print(f"[{i + 1}/{len(allr)}] {r['video'][-50:]} span={c['span']:.0f}s {c['seconds']}s", flush=True)
    if a.split == "both":
        E.jdump(CACHE / "_sample.json", {k: [r["video"] for r in v] for k, v in S.items()})


# ------------------------------------------------------------------ fit
def load(S) -> dict:
    out = {}
    for g in S.values():
        for r in g:
            c = E.jload(CACHE / (E.key(E.vid_path(r)) + ".json"))
            if c:
                out[r["video"]] = c
    return out


def preds(kind: str, c: dict, p: dict) -> list[dict]:
    if kind == "explosion":
        return FC.explosion_events(c["series"], p, c["dets"][p.get("weights", "fd11s")])
    w = p.get("weights", "fd11s")
    if w == "both":          # fd11s trigger, confirmed by fdn8 (conf2 / agree_s)
        return FC.fire_events(c["series"], c["dets"]["fd11s"], p, c["dets"]["fdn8"])
    return FC.fire_events(c["series"], c["dets"][w], p)


def boot_recall(per, n=500, seed=0):
    """95% bootstrap CI of event recall, resampling positive videos. per: [(tp, n_pred, n_gt)]."""
    import random
    if not per:
        return 0.0, 0.0
    rnd, rs = random.Random(seed), []
    for _ in range(n):
        smp = [per[rnd.randrange(len(per))] for _ in per]
        g = sum(x[2] for x in smp)
        rs.append(sum(x[0] for x in smp) / g if g else 0.0)
    rs.sort()
    return rs[int(0.025 * n)], rs[int(0.975 * n) - 1]


def split_eval(recs: list, cache: dict, kind: str, p: dict, negs: list) -> dict:
    pairs, fa, fp_neg, hrs = [], 0, 0, 0.0
    for r in negs:
        c = cache.get(r["video"])
        if not c:
            continue
        n = len(preds(kind, c, p))
        fa += n > 0
        fp_neg += n
        hrs += c["span"] / 3600
    pos_hit = 0
    for r in recs:
        c = cache.get(r["video"])
        if not c:
            continue
        pr = [(e["start"], e["end"]) for e in preds(kind, c, p)]
        gt = [(i["start"], i["end"]) for i in r["intervals"]]
        pairs.append((pr, gt))
        pos_hit += bool(M.match_events(pr, gt)["pairs"])
    prf = M.event_prf(pairs)
    per = [(len(M.match_events(pr, gt)["pairs"]), len(pr), len(gt)) for pr, gt in pairs]
    lo, hi = boot_recall(per)
    n_neg = sum(1 for r in negs if r["video"] in cache)
    return dict(n_pos=len(pairs), n_neg=n_neg, tp=prf["tp"], fp=prf["fp"], fn=prf["fn"], precision=prf["precision"],
                recall=prf["recall"], recall_ci=f"{lo:.2f}-{hi:.2f}", video_recall=pos_hit / len(pairs) if pairs else None, fa_videos=fa,
                fp_events_neg=fp_neg, neg_hours=round(hrs, 3), fa_per_hour=round(fp_neg / hrs, 2) if hrs else None)


def grid(kind: str):
    if kind == "explosion":
        for j, b, t, nf, mc, mfo, w in itertools.product([20, 35, 50, 70], [0.01, 0.03, 0.06, 0.12], [3.0, 6.0],
                                                         [0.0, 0.002, 0.01], [0.0, 0.6, 0.85], [0, 1, 3], ["fd11s", "fdn8"]):
            yield dict(flash_jump=j, bright_frac=b, tail=t, need_fire=nf, min_corr=mc, min_follow=mfo, weights=w, follow_conf=0.4)
        return
    for w, yc, yc2, mh, md, dn, cc, rr, nm in itertools.product(
            ["fd11s", "fdn8", "both"], [0.4, 0.5, 0.6], [0.3, 0.5], [3, 5], [0.0, 2.0, 4.0, 7.0, 10.0], [0.0, 0.25, 0.5], [-2.0, 0.5, 0.7], [0.5, 0.8], [False, True]):
        if w != "both" and yc2 != 0.3:
            continue
        yield dict(weights=w, yolo_conf=yc, yolo_conf2=yc2, min_hits=mh, min_dur=md, min_density=dn, cut_corr=cc, max_red_ratio=rr,
                   need_motion_colour=nm, min_motion=0.001, min_flicker=0.1, min_cue=0.0, agree_s=1.0)


def md_rows(rows):
    cols = ["variant", "split", "positives", "n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "recall_ci", "fa_videos", "fa_per_hour"]
    o = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        o.append("| " + " | ".join(E.f3(r.get(c)) if not isinstance(r.get(c), str) else r[c] for c in cols) + " |")
    return "\n".join(o)


def cmd_fit(a):
    S = json.loads((CACHE / "_sample.json").read_text()) if (CACHE / "_sample.json").exists() else None
    recs = sample(a.cap_pos, a.cap_neg, a.max_duration)
    cache = load(recs)
    report, rows = {}, []
    BASE = dict(weights="fd11s", yolo_conf=0.4, min_hits=3, min_dur=0.0, min_density=0.0, cut_corr=-2.0, max_red_ratio=9.0, need_motion_colour=False, min_cue=0.0)
    for kind, pos_all in (("fire", recs["fire"]), ("explosion", recs["explosion"])):
        negs = recs["neg"]
        sp = lambda rs, s: [r for r in rs if r["split"] == s]
        dev_pos, dev_neg = sp(pos_all, "dev"), sp(negs, "dev")
        best, key = None, None
        for p in grid(kind):
            d = split_eval(dev_pos, cache, kind, p, dev_neg)
            if d["fa_videos"] > 0:
                continue
            k = (d["recall"], d["precision"])
            if key is None or k > key:
                best, key = p, k
        report[kind] = dict(best=best, baseline=BASE if kind == "fire" else None)
        variants = [("current rule (no cues, fd11s conf0.4 hits>=3)", BASE)] if kind == "fire" else \
            [("flash only (no same-shot, no fire-follow)", dict(flash_jump=35, bright_frac=0.04, tail=3.0, need_fire=0.0, min_corr=0.0))]
        if kind == "fire":
            variants.append(("current rule, fdn8 weights", {**BASE, "weights": "fdn8"}))
        if best:
            variants.append(("redesign (cues + persistence, dev-fit)", best))
            if kind == "fire":
                variants += [("ablation: redesign without shot-cut reset", {**best, "cut_corr": -2.0}),
                             ("ablation: redesign without lamp/colour gates", {**best, "max_red_ratio": 9.0, "need_motion_colour": False})]
            else:
                variants += [("ablation: redesign without same-shot test", {**best, "min_corr": 0.0}),
                             ("ablation: redesign without detector follow-up", {**best, "min_follow": 0}),
                             ("ablation: redesign without fire-follow test", {**best, "need_fire": 0.0})]
        for name, p in variants:
            for s in ("dev", "test"):
                for lab, sel in (("all", lambda r: True), ("non-coarse", lambda r: not r.get("coarse")), ("coarse", lambda r: bool(r.get("coarse")))):
                    pp = [r for r in sp(pos_all, s) if sel(r)]
                    if not pp and lab != "all":
                        continue
                    d = split_eval(pp, cache, kind, p, sp(negs, s))
                    rows.append(dict(kind=kind, variant=name, split=s, positives=lab, **d))
                    report.setdefault(kind, {}).setdefault("results", []).append(dict(variant=name, split=s, positives=lab, params=p, **d))
        # promotion verdict: redesign on test, non-coarse + coarse combined
        t = [x for x in rows if x["kind"] == kind and x["variant"].startswith("redesign") and x["split"] == "test" and x["positives"] == "all"]
        if t:
            t = t[0]
            why = [m for ok, m in ((t["n_pos"] >= MIN_POS, f"n_pos {t['n_pos']} < {MIN_POS}"), (t["n_neg"] >= MIN_NEG, f"n_neg {t['n_neg']} < {MIN_NEG}"),
                                   (t["fa_videos"] == 0, f"{t['fa_videos']} false-alarm negative video(s)"),
                                   ((t["recall"] or 0) >= MIN_RECALL, f"recall {t['recall']:.2f} < {MIN_RECALL}")) if not ok]
            nc = [x for x in rows if x["kind"] == kind and x["variant"].startswith("redesign") and x["split"] == "test" and x["positives"] == "non-coarse"]
            report[kind]["promotion"] = dict(promote=not why, reasons=why or ["bar met"], non_coarse_test_n_pos=nc[0]["n_pos"] if nc else 0)
    E.jdump(E.RESULTS / "fire_cues_fit.json", report)
    md = ["# Fire / smoke / explosion cue redesign: dev-fit, test-report", "",
          "Generated by `scripts/eval_fire.py fit`. Event-level IoU >= 0.3; thresholds fit on DEV only (max recall at 0 false-alarm negative videos). `coarse` positives are whole-clip labels (any detection covering >= 30% scores a hit).", ""]
    for kind in ("fire", "explosion"):
        md += [f"## {kind}", "", md_rows([r for r in rows if r["kind"] == kind]), "",
               f"Fitted params: `{json.dumps(report[kind].get('best'))}`", f"Promotion: `{json.dumps(report[kind].get('promotion'))}`", ""]
    (E.RESULTS / "fire_cues_fit.md").write_text("\n".join(md))
    print("\n".join(md))
    if a.write and report["fire"].get("best"):
        (E.RESULTS / "fire_params.json").write_text(json.dumps({k: report[k].get("best") for k in report}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("extract", cmd_extract), ("fit", cmd_fit), ("cues", cmd_cues), ("demo", cmd_demo)):
        p = sub.add_parser(n)
        p.add_argument("--cap-pos", type=int, default=70); p.add_argument("--cap-neg", type=int, default=100)
        p.add_argument("--max-duration", type=float, default=300.0); p.add_argument("--write", action="store_true"); p.add_argument("--split", default="both", choices=["both", "dev", "test"]); p.set_defaults(f=f)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
