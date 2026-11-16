"""Evaluate the audio tagger (cry / glass) on ESC-50 5 s clips.

  PYTHONPATH=src python scripts/eval_audio.py --esc-dir <dir with wav + meta.csv> [--out evals/audio_esc50.json]

Positives: crying_baby -> cry, glass_breaking -> glass. Every other ESC-50 class is a negative.
Reports per-class precision/recall/F1 at the configured thresholds, a threshold sweep, and the
false-alarm rate on the named confuser classes.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from blue_lakehouse.detectors import audio_events as ae  # noqa: E402

POS = {"cry": "crying_baby", "glass": "glass_breaking"}
IDX = [22, 23, 24, 441, 442, 443, 469, 470]
CONFUSERS = ["door_wood_knock", "clapping", "footsteps", "dog", "mouse_click", "can_opening", "door_wood_creaks",
             "keyboard_typing", "laughing", "cat", "siren", "sneezing"]


def main():
    import librosa
    ap = argparse.ArgumentParser()
    ap.add_argument("--esc-dir", required=True)
    ap.add_argument("--out", default="evals/audio_esc50.json")
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(os.path.join(a.esc_dir, "meta.csv"))) if os.path.exists(os.path.join(a.esc_dir, "wav", r["filename"]))]
    cache = {}
    if a.cache and os.path.exists(a.cache):
        cache = json.load(open(a.cache))
    t0 = time.time()
    scores = {}   # fname -> {cls: max window score}
    events = {}
    for r in rows:
        f = r["filename"]
        y, _ = librosa.load(os.path.join(a.esc_dir, "wav", f), sr=16000, mono=True)
        if f not in cache:
            centres, P = ae.window_probs(y, 16000)
            cache[f] = {str(i): [round(float(v), 4) for v in P[:, i]] for i in IDX}
        P = np.stack([np.array(cache[f][str(i)]) for i in IDX], 1)
        full = np.zeros((len(P), 527)); full[:, IDX] = P
        sc = {c: list(v) for c, v in ae.class_scores(full).items()}
        scores[f] = {c: max(v) for c, v in sc.items()}
        events[f] = {c: ae.events_from_scores(np.array([1.0 + 0.5 * i for i in range(len(sc[c]))]), np.array(sc[c]), ae.CLASSES[c]["thr"], ae.CLASSES[c]["min_len"]) for c in sc}
    if a.cache:
        json.dump(cache, open(a.cache, "w"))
    cat = {r["filename"]: r["category"] for r in rows}
    rep = {"n_clips": len(rows), "secs_per_clip": round((time.time() - t0) / len(rows), 3), "classes": {}}
    for c, pos_cat in POS.items():
        thr0 = ae.CLASSES[c]["thr"]
        n_pos = sum(v == pos_cat for v in cat.values())
        def metrics(thr):
            tp = sum(1 for f in rows_f if cat[f] == pos_cat and scores[f][c] >= thr)
            fp = sum(1 for f in rows_f if cat[f] != pos_cat and scores[f][c] >= thr)
            fn = n_pos - tp
            n_neg = len(rows_f) - n_pos
            p = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / n_pos if n_pos else 0.0
            return dict(thr=thr, tp=tp, fp=fp, fn=fn, precision=round(p, 3), recall=round(rc, 3),
                        f1=round(2 * p * rc / (p + rc), 3) if p + rc else 0.0, fa_rate=round(fp / n_neg, 4))
        rows_f = list(cat)
        m = metrics(thr0)
        m["sweep"] = [metrics(t) for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]
        fa = {}
        for k in CONFUSERS:
            fs = [f for f in rows_f if cat[f] == k]
            if fs:
                fp_f = [f for f in fs if scores[f][c] >= thr0]
                fa[k] = f"{len(fp_f)}/{len(fs)}"
        m["confuser_fa"] = fa
        m["false_alarm_clips"] = sorted(((cat[f], f, round(scores[f][c], 2)) for f in rows_f if cat[f] != pos_cat and scores[f][c] >= thr0), key=lambda x: -x[2])[:20]
        m["n_pos"], m["n_neg"] = n_pos, len(rows_f) - n_pos
        # event-level (what the pipeline emits)
        m["event_level"] = {
            "pos_clips_with_event": sum(1 for f in rows_f if cat[f] == pos_cat and events[f][c]),
            "neg_clips_with_event": sum(1 for f in rows_f if cat[f] != pos_cat and events[f][c])}
        rep["classes"][c] = m
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)
    for c, m in rep["classes"].items():
        print(c, {k: m[k] for k in ("thr", "tp", "fp", "fn", "precision", "recall", "f1", "fa_rate", "n_pos", "n_neg")})
        print("  confusers", m["confuser_fa"])
        print("  worst FA", m["false_alarm_clips"][:8])
        for s in m["sweep"]:
            print("  ", s)


if __name__ == "__main__":
    main()
