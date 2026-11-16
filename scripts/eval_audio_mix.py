"""SYNTHETIC full-video audio test (logic/timing check only; cannot promote a scenario).

Takes the audio of a fixed-camera video as the noise bed, inserts ESC-50 events (crying_baby,
glass_breaking, plus confusers) at known times and SNRs, runs the same compute_events() path the
pipeline uses, and reports onset error, detection, and false alarms on the bed alone.

  PYTHONPATH=src python scripts/eval_audio_mix.py --esc-dir DIR --video demo_sources/x.mp4 [--mux out.mp4]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from blue_lakehouse.detectors import audio_events as ae  # noqa: E402

SR = 16000
CONF = ["door_wood_knock", "clapping", "footsteps", "dog", "mouse_click", "can_opening", "keyboard_typing", "laughing"]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def active(x):  # RMS over the non-silent part (ESC clips are zero padded)
    m = np.abs(x) > 0.02 * np.max(np.abs(x) + 1e-9)
    return rms(x[m]) if m.any() else rms(x)


def main():
    import librosa
    ap = argparse.ArgumentParser()
    ap.add_argument("--esc-dir", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--snr", type=float, nargs="+", default=[20, 10, 5])
    ap.add_argument("--n", type=int, default=10, help="events per class per SNR")
    ap.add_argument("--out", default="evals/audio_mix_%s.json")
    a = ap.parse_args()
    bed, _ = ae.load_audio(a.video)
    if bed is None:
        sys.exit("video has no audio track")
    bed = bed[: SR * 120]
    rows = list(csv.DictReader(open(os.path.join(a.esc_dir, "meta.csv"))))
    have = lambda r: os.path.exists(os.path.join(a.esc_dir, "wav", r["filename"]))
    pick = lambda cat, n: [r for r in rows if r["category"] == cat and have(r)][:n]
    res = {"video": a.video, "bed_s": len(bed) / SR, "bed_events": ae.compute_events(bed, SR), "snr": {}}
    for snr in a.snr:
        y = bed.copy()
        plan, t = [], 4.0                          # (class_label, esc_category, start_s, dur)
        jobs = [("cry", "crying_baby")] * a.n + [("glass", "glass_breaking")] * a.n + [(None, c) for c in CONF for _ in range(2)]
        rng = np.random.default_rng(0)
        rng.shuffle(jobs)
        used = {}
        for lab, cat in jobs:
            i = used.get(cat, 0)
            r = pick(cat, 40)[i]
            used[cat] = i + 1
            x, _ = librosa.load(os.path.join(a.esc_dir, "wav", r["filename"]), sr=SR)
            nz = np.nonzero(np.abs(x) > 0.02 * np.max(np.abs(x)))[0]
            on, off = nz[0] / SR, nz[-1] / SR       # actual sound extent inside the 5 s clip
            if t + 5 > len(y) / SR - 2:
                break
            seg = x * (rms(bed[int(t * SR):int((t + 5) * SR)]) * 10 ** (snr / 20) / active(x))
            y[int(t * SR):int(t * SR) + len(seg)] += seg
            plan.append(dict(label=lab, esc=cat, file=r["filename"], start=round(t + on, 2), end=round(t + off, 2)))
            t += 6.0
        if snr == a.snr[0] and False:
            pass
        ev = ae.compute_events(y, SR)
        per = {}
        for c in ("cry", "glass"):
            gt = [p for p in plan if p["label"] == c]
            hit, errs = 0, []
            for g in gt:
                m = [e for e in ev[c] if e["start"] < g["end"] + 0.5 and e["end"] > g["start"] - 0.5]
                if m:
                    hit += 1
                    errs.append(round(min(m, key=lambda e: abs(e["start"] - g["start"]))["start"] - g["start"], 2))
            others = [p for p in plan if p["label"] != c]
            fa = [e for e in ev[c] if not any(e["start"] < p["end"] + 0.5 and e["end"] > p["start"] - 0.5 for p in gt)]
            fa_on_conf = [(p["esc"], p["start"]) for p in others if p["label"] is None and any(e["start"] < p["end"] + 0.5 and e["end"] > p["start"] - 0.5 for e in ev[c])]
            per[c] = dict(n_gt=len(gt), detected=hit, onset_err_median_s=float(np.median(np.abs(errs))) if errs else None,
                          onset_errs=errs, false_events=len(fa), false_on_confusers=fa_on_conf, false_spans=[(e["start"], e["end"], e["conf"]) for e in fa][:10])
        res["snr"][str(snr)] = per
        if a.out and snr == a.snr[0] and a.__dict__.get("mux"):
            pass
        print("SNR", snr, json.dumps({c: {k: v for k, v in d.items() if k not in ("onset_errs", "false_spans")} for c, d in per.items()}))
    out = a.out % os.path.splitext(os.path.basename(a.video))[0] if "%s" in a.out else a.out
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print("bed-only events:", res["bed_events"])


if __name__ == "__main__":
    main()
