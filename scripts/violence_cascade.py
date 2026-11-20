#!/usr/bin/env python
"""Cascade stage 2 (S3D / Kinetics-400 on candidate windows only) for fight (30) / aggression (53). Fit on DEV, report on TEST.

    PYTHONPATH=src scripts/heavy.sh .venv/bin/python scripts/violence_cascade.py extract   # S3D cue for every candidate event (cached)
    PYTHONPATH=src .venv/bin/python scripts/violence_cascade.py eval                       # pose-only vs pose+cascade (+ audio fusion)
Outputs: evals/results/violence_cascade.{json,md}; cache evals/results/_cache/violence/cascade.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_pipeline as E  # noqa: E402
import violence_lib as L  # noqa: E402
from eval_violence import fight_records  # noqa: E402
from vitasense.evals import metrics as M  # noqa: E402
from vitasense.scenarios import rules_violence as V  # noqa: E402
from vitasense.scenarios import violence_cascade as C  # noqa: E402

CACHE = L.CACHE / "cascade.json"
COLS = ["n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour", "video_recall"]


def candidate_events():
    """tier -> split -> [(rec, [events])] with dev events from out-of-fold probabilities, test events from the shipped model."""
    model = V.load_model()
    recs = fight_records()
    dev = L.build([r for r in recs if r.get("split") == "dev"], "fight_dev")
    test = L.build([r for r in recs if r.get("split") == "test"], "fight_test")
    oofp = L.oof(dev)
    out = {}
    for tier in ("fight", "aggression"):
        dec = {**V.DEFAULTS[tier], **model.d.get("decode", {}).get(tier, {})}
        for sp, wins in (("dev", dev), ("test", test)):
            rows = []
            for k, w in wins.items():
                p = oofp[k] if sp == "dev" and k in oofp else (model.predict(w[2]) if len(w[1]) else np.zeros(0))
                evs = []
                for s, e, pk in V.decode(w[1], p, dec, w[5]):
                    ts = [t for t in w[1] if s <= t <= e]
                    pt = float(w[1][int(np.argmax([p[list(w[1]).index(t)] for t in ts]))]) + 1.0 if ts else None
                    evs.append(dict(start=float(s), end=float(e), score=float(pk), peak_t=pt))
                rows.append((w[0], evs, float(w[5])))
            out[(tier, sp)] = rows
    return out


def cmd_extract(_):
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    t0, n = time.time(), 0
    for (tier, sp), rows in candidate_events().items():
        for rec, evs, dur in rows:
            vp = str(E.vid_path(rec))
            for ev in evs:
                key = f"{rec['video']}|{ev['start']:.2f}|{ev['end']:.2f}"
                if key in cache:
                    continue
                ws = C.sub_windows(ev["start"], ev["end"], ev["peak_t"], dur)
                cache[key] = C.score_windows(vp, ws)
                n += 1
                if n % 10 == 0:
                    CACHE.write_text(json.dumps(cache))
                    print(f"[{time.time() - t0:.0f}s] {n} events scored", flush=True)
    CACHE.write_text(json.dumps(cache))
    C.unload()
    print(f"done: {n} new events in {time.time() - t0:.0f}s, {len(cache)} cached")


_AUD = {}


def audio_cue(rec, a, b):
    """Strongest 'loud fight' sound group (shout/scream/grunt/impact) relative to the clip median inside [a, b]; 0 if no audio track."""
    from violence_audio_extract import path_for
    from vitasense.scenarios import violence_av as AV
    k = rec["video"]
    if k not in _AUD:
        p = path_for(k)
        z = np.load(p) if p.exists() else None
        if z is None or not len(z["centres"]):
            _AUD[k] = None
        else:
            S = AV.group_series(z["P"].astype(np.float32))
            _AUD[k] = (z["centres"], {g: (S[g], float(np.median(S[g]))) for g in ("shout", "scream", "grunt", "impact")})
    if _AUD[k] is None:
        return 0.0
    c, S = _AUD[k]
    sel = (c >= a) & (c <= b)
    if not sel.any():
        return 0.0
    return float(max(max(s_[sel].max() - m, 0.0) for s_, m in S.values()))


def _labelled(rows, cache):
    """flat list of dicts: video, start, end, p, cue, y (event matches a GT interval at IoU>=0.3)."""
    out = []
    for rec, evs, _dur in rows:
        gt = [] if rec.get("negative") else [(i["start"], i["end"]) for i in rec["intervals"]]
        mm = M.match_events([(e["start"], e["end"]) for e in evs], gt)
        hit = {p[0] for p in mm["pairs"]} if mm["pairs"] and isinstance(mm["pairs"][0], (tuple, list)) else set()
        for i, e in enumerate(evs):
            sc = cache.get(f"{rec['video']}|{e['start']:.2f}|{e['end']:.2f}", [])
            out.append(dict(rec=rec, e=e, p=e["score"], cue=C.event_cue(sc), aud=audio_cue(rec, e["start"], e["end"]), y=int(i in hit)))
    return out


def _items(rows, keep):
    """items for summarise(): every video (also those without events), events filtered by keep(event_dict)."""
    return [(rec, [dict(start=e["start"], end=e["end"], score=e["score"], method="rule_only", published=True) for e in evs if keep(rec, e)])
            for rec, evs, _ in rows]


VARIANTS = {   # name -> feature function of a labelled candidate
    "pose model alone": None,
    "pose + S3D cascade": lambda d: [d["p"], d["cue"], np.log(d["cue"] + 1e-3)],
    "pose + audio cue": lambda d: [d["p"], d["aud"], np.log(d["aud"] + 1e-3)],
    "pose + S3D + audio": lambda d: [d["p"], d["cue"], np.log(d["cue"] + 1e-3), d["aud"], np.log(d["aud"] + 1e-3)],
}


def cmd_eval(_):
    from sklearn.linear_model import LogisticRegression
    cache = json.loads(CACHE.read_text())
    cand = candidate_events()
    res, rows_out = {}, []
    for tier in ("fight", "aggression"):
        dev, test = cand[(tier, "dev")], cand[(tier, "test")]
        ld, lt = _labelled(dev, cache), _labelled(test, cache)
        y = np.array([d["y"] for d in ld])
        print(f"{tier}: dev candidates {len(ld)} (matched {int(y.sum())}); test candidates {len(lt)}")
        for name, fx in VARIANTS.items():
            score = {}
            if fx is not None:
                clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit([fx(d) for d in ld], y)
                for d in ld + lt:
                    score[(d["rec"]["video"], d["e"]["start"], d["e"]["end"])] = float(clf.predict_proba([fx(d)])[0, 1])
            best = (None, 0.0)
            if fx is not None:    # threshold on DEV candidates: same objective as the pose model's operating point
                for thr in [round(x, 2) for x in np.arange(0.1, 0.96, 0.05)]:
                    m = E.evaluate_split(_items(dev, lambda r, e, t=thr: score[(r["video"], e["start"], e["end"])] >= t), None)
                    sc = L.f_beta(m, 0.5 if tier == "fight" else 1.0) - (0.004 if tier == "fight" else 0.001) * m["fa_videos"]
                    if best[0] is None or sc > best[0]:
                        best = (sc, thr)
            thr = best[1]
            keep = (lambda r, e: True) if fx is None else (lambda r, e: score[(r["video"], e["start"], e["end"])] >= thr)
            for sp, rr in (("dev", dev), ("test", test)):
                m = L.summarise(_items(rr, keep))
                label = f"{tier}: {name}" + (f" (thr {thr})" if fx else "")
                res[f"{label}|{sp}"] = m
                rows_out.append(dict(split=sp + ("(in-sample)" if sp == "dev" else ""), impl=label, **{k: m[k] for k in COLS}))
            if fx is not None:
                json.dump(dict(coef=clf.coef_[0].tolist(), intercept=float(clf.intercept_[0]), thr=thr),
                          open(L.CACHE / f"cascade_head_{tier}_{name.replace(' ', '_').replace('+', 'and')}.json", "w"))
    E.jdump(E.RESULTS / "violence_cascade.json", res)
    md = ["# Fight / aggression: pose model alone vs + S3D cascade vs + audio cue (event-level confirmation)", "",
          "Candidates = pose-model events (dev: out-of-fold). S3D (Kinetics-400, 8.3 M params, MPS) scores up to 3 x 2.5 s windows per candidate; "
          "audio cue = strongest shout/scream/grunt/impact AudioSet group above the clip median inside the event; the head is a logistic "
          "regression on (pose p, cues) fit on DEV candidates, threshold picked on DEV; test is held out. Hi-res clips only (all fight clips have audio; "
          "the 12 test negatives without audio get cue 0).", "", E.md_table(rows_out, ["split", "impl"] + COLS), ""]
    for k, v in res.items():
        if k.endswith("|test"):
            md.append(f"{k} 95% CI: " + json.dumps(v["ci95"]))
    (E.RESULTS / "violence_cascade.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "eval"])
    a = ap.parse_args()
    {"extract": cmd_extract, "eval": cmd_eval}[a.cmd](a)
