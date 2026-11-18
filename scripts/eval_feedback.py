#!/usr/bin/env python
"""Offline check of the per-camera feedback loop (scenarios/feedback.py) on the demo videos.

    PYTHONPATH=src scripts/heavy.sh .venv/bin/python scripts/eval_feedback.py

For each demo source the learned fall rule is run at a LOW threshold so it also produces its false alarms; candidates are labelled
by overlap with hand-checked fall intervals. Every false alarm F is then used as a stored 'Not correct' example and we measure,
over the remaining candidates of the same source, how many true events would be rejected (cosine >= NEG_SIM) and how many other
false alarms. The full cosine table is written so NEG_SIM can be chosen with a margin. Writes evals/results/feedback_eval.{md,json}.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vitasense.scenarios import detect, prepare_observations, feedback as FB, verifier as V  # noqa: E402

SOURCES = {   # video -> hand-checked true fall intervals (s)
    "vitasense_uploads/fall_demo_home.mp4": [(9, 12.5), (27, 32), (52, 55.5), (70, 73.5)],
    "vitasense_uploads/fall_demo_home_single.mp4": None,   # filled from fall_events.json (single true fall)
}
THR = 0.3


def overlap(a, b):
    return min(a[1], b[1]) - max(a[0], b[0]) > 0


def main():
    rows, out = [], {}
    for rel, truth in SOURCES.items():
        vp = ROOT / rel
        if not vp.exists():
            continue
        cfg = {"sample_fps": 6.0, "threshold": THR}
        prepare_observations(str(vp), cfg, cache_dir=str(ROOT / "demo_lancedb_stitched" / "obs_cache"), passes={"coco", "pose"})
        cands = detect(6, str(vp), None, cfg, include_candidates=True)
        if truth is None:
            hi = [c for c in cands if float(c.score) >= 0.8]
            truth = [(c.start_ts, c.end_ts) for c in hi][:1]
        with tempfile.TemporaryDirectory() as ev:
            sigs = []
            for c in cands:
                paths = V.extract_evidence(c, ev, V.TOP_K, V.CROP_PAD)
                sigs.append(FB.signature(V.EmbCache(None).get(paths)) if paths else None)
        lab = [any(overlap((c.start_ts, c.end_ts), t) for t in truth) for c in cands]
        n_true, n_fa = sum(lab), sum(not x for x in lab)
        S = np.array([[float(np.dot(a, b)) if a is not None and b is not None else np.nan for b in sigs] for a in sigs])
        tr, fa = [i for i, x in enumerate(lab) if x], [i for i, x in enumerate(lab) if not x]
        out[rel] = dict(n_true=n_true, n_fa=n_fa, cands=[(round(c.start_ts, 1), round(c.end_ts, 1), round(float(c.score), 2), l) for c, l in zip(cands, lab)],
                        fa_to_true_max=float(np.nanmax(S[np.ix_(fa, tr)])) if fa and tr else None,
                        fa_to_fa_max=float(np.nanmax([S[i, j] for i in fa for j in fa if i != j])) if len(fa) > 1 else None,
                        true_to_true_min=float(np.nanmin([S[i, j] for i in tr for j in tr if i != j])) if len(tr) > 1 else None,
                        sim_fa_true=[[round(float(S[i, j]), 3) for j in tr] for i in fa])
        rows.append((rel, n_true, n_fa, out[rel]["fa_to_true_max"], out[rel]["fa_to_fa_max"], out[rel]["true_to_true_min"]))
    # end-to-end through the verifier: store the UI signature of each false alarm as 'Not correct' (own temp state dir), re-verify
    import os
    os.environ["VITASENSE_STATE_DIR"] = tempfile.mkdtemp(prefix="fb_eval_")
    V._cal = lambda sid: {"mode": "specialist", "threshold": THR}       # accept every candidate on its own so only feedback decides
    e2e = []
    for rel, truth in SOURCES.items():
        vp = ROOT / rel
        if not vp.exists():
            continue
        cfg = {"sample_fps": 6.0, "threshold": THR}
        cands = detect(6, str(vp), None, cfg, include_candidates=True)
        tr = truth if truth is not None else [(c.start_ts, c.end_ts) for c in cands if float(c.score) >= 0.8][:1]
        lab = [any(overlap((c.start_ts, c.end_ts), t) for t in tr) for c in cands]
        with tempfile.TemporaryDirectory() as ev:
            before = [V.verify_candidate(c, ev).verdict for c in cands]
            for c, l in zip(cands, lab):
                if not l:
                    FB.add(vp.name, 6, FB.event_signature(str(vp), c.start_ts - 0.5, c.end_ts + 0.5, c.box, 6), "neg", c.start_ts - 0.5, c.end_ts + 0.5)
            after = [V.verify_candidate(c, ev) for c in cands]
        e2e.append((vp.name, sum(l and b == "yes" for l, b in zip(lab, before)), sum(l and a.verdict == "yes" for l, a in zip(lab, after)), sum(l for l in lab),
                    sum((not l) and b == "yes" for l, b in zip(lab, before)), sum((not l) and a.verdict == "yes" for l, a in zip(lab, after)), sum(not l for l in lab)))
    V.unload()
    (ROOT / "evals/results/feedback_eval.json").write_text(json.dumps(out, indent=1, default=float))
    md = ["# Per-camera feedback: how close are false alarms to true events? (fall rule at low threshold, demo clips)", "",
          f"NEG_SIM = {FB.NEG_SIM}, POS_SIM = {FB.POS_SIM}. Cosine of event signatures (mean OpenCLIP embedding of the evidence crops).", "",
          "| video | true events | false alarms | max cos(FA, true) | max cos(FA, other FA) | min cos(true, true) |", "|---|---|---|---|---|---|"]
    f = lambda x: "-" if x is None else f"{x:.3f}"
    for r in rows:
        md.append(f"| {r[0].split('/')[-1]} | {r[1]} | {r[2]} | {f(r[3])} | {f(r[4])} | {f(r[5])} |")
    md += ["", "## End to end through the verifier (false alarms stored as 'Not correct' via the UI recipe, then every candidate re-verified)", "",
           "| video | true events kept before | after | of | false alarms accepted before | after | of |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} |" for r in e2e]
    md += ["", "A stored false alarm removes a later candidate only when cos >= NEG_SIM, so NEG_SIM must sit above `max cos(FA, true)` "
           "(true events survive) and should sit below the cosine of a repeat of the same false alarm."]
    (ROOT / "evals/results/feedback_eval.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    for rel, o in out.items():
        print(rel, o["cands"])


if __name__ == "__main__":
    main()
