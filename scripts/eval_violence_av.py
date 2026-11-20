#!/usr/bin/env python
"""Audio-visual fusion for fight (30) / aggression (53): train on DEV, report on TEST (hi-res, videos with an audio track).

    PYTHONPATH=src scripts/heavy.sh .venv/bin/python scripts/violence_audio_extract.py      # AudioSet probs cache (once)
    PYTHONPATH=src .venv/bin/python scripts/eval_violence_av.py train                        # fits dev -> violence_av_model.json
    PYTHONPATH=src .venv/bin/python scripts/eval_violence_av.py eval                         # pose-only vs pose+audio, same videos
Outputs: evals/results/violence_av.{json,md}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_pipeline as E  # noqa: E402
import violence_lib as L  # noqa: E402
from eval_violence import fight_records  # noqa: E402
from violence_audio_extract import path_for  # noqa: E402
from vitasense.scenarios import rules_violence as V  # noqa: E402
from vitasense.scenarios.rules_fall_ml import TreeModel as TM  # noqa: E402
from vitasense.scenarios import violence_av as AV  # noqa: E402

COLS = ["n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour", "video_recall"]


def load_audio(rec):
    p = path_for(rec["video"])
    if not p.exists():
        return None
    z = np.load(p)
    return (z["centres"], z["P"].astype(np.float32)) if len(z["centres"]) else None


def av_windows(split, tag):
    """video -> (rec, starts, X_av, y, ign, dur) for videos that have an audio track."""
    recs = [r for r in fight_records() if r.get("split") == split]
    base = L.build(recs, tag)
    out = {}
    for k, w in base.items():
        a = load_audio(w[0])
        if a is None or not len(w[1]):
            continue
        out[k] = (w[0], w[1], np.hstack([w[2], AV.audio_window_features(*a, w[1])]), w[3], w[4], w[5])
    return out, base


def cmd_train(_):
    wins, _base = av_windows("dev", "fight_dev")
    npos = sum(int(w[3].sum()) for w in wins.values())
    print(f"dev videos with audio {len(wins)} (pos {sum(not w[0].get('negative') for w in wins.values())}); positive windows {npos}")
    op = L.oof(wins)
    dec, md = {}, {}
    for tier in ("fight", "aggression"):
        dec[tier], md[tier] = L.pick(wins, op, tier)
        m = md[tier]
        print(f"{tier}: dev OOF {dec[tier]}  P={m['precision']:.3f} R={m['recall']:.3f} FA videos {m['fa_videos']}/{m['n_neg']}")
    X, y, _ = L.stack(wins)
    gb = L.fit_gb(X, y)
    model = TM.export(gb, AV.FEATURES, dict(decode=dec, trained_on="dev split, videos with an audio track (XD-Violence)",
                                                    n_windows=int(len(y)), n_pos_windows=int(y.sum()),
                                                    dev_oof={t: dict(precision=md[t]["precision"], recall=md[t]["recall"], fa_videos=md[t]["fa_videos"], n_neg=md[t]["n_neg"]) for t in md}))
    AV.MODEL_PATH.write_text(json.dumps(model, separators=(",", ":")))
    print(f"wrote {AV.MODEL_PATH} ({AV.MODEL_PATH.stat().st_size / 1024:.0f} KB)")
    imp = sorted(zip(AV.FEATURES, gb.feature_importances_), key=lambda x: -x[1])[:14]
    print("top features:", ", ".join(f"{k} {v:.3f}" for k, v in imp))
    # same-videos pose-only baseline retrained on exactly the same dev videos (apples to apples)
    Xp = X[:, :len(V.FEATURES)]
    gp = L.fit_gb(Xp, y)
    modelp = TM.export(gp, V.FEATURES, dict(decode=dec))
    (L.CACHE / "pose_only_audiosubset.json").write_text(json.dumps(modelp, separators=(",", ":")))


def cmd_eval(_):
    AV.load_model.cache_clear()
    am = AV.load_model()
    pm = TM(json.loads((L.CACHE / "pose_only_audiosubset.json").read_text()))
    pm.cols = None
    shipped = V.load_model()
    res, rows = {}, []
    for sp in ("dev", "test"):
        wins, base = av_windows(sp, f"fight_{sp}")
        for tier in ("fight", "aggression"):
            for name, model, fx in (("pose-only (shipped model)", shipped, lambda w: w[2][:, :len(V.FEATURES)]),
                                    ("pose-only (retrained, same dev videos)", pm, lambda w: w[2][:, :len(V.FEATURES)]),
                                    ("pose + audio (AudioSet)", am, lambda w: w[2])):
                dec = {**V.DEFAULTS[tier], **(am.d["decode"][tier] if model is not shipped else shipped.d["decode"][tier])}
                items = [(w[0], L.events(w, model.predict(fx(w)), dec)) for w in wins.values()]
                m = L.summarise(items)
                res[f"{tier}|{name}|{sp}"] = m
                rows.append(dict(split=sp + ("(in-sample)" if sp == "dev" else ""), impl=f"{tier}: {name}", **{k: m[k] for k in COLS}))
    E.jdump(E.RESULTS / "violence_av.json", res)
    md = ["# Fight / aggression: pose-only vs pose + audio (AudioSet tagger), videos with an audio track", "",
          "Dev = in-sample for the learned models; test is held out. Operating points picked from dev out-of-fold scores. "
          "Hi-res clips only; XD-Violence positives and normals (all have audio).", "", E.md_table(rows, ["split", "impl"] + COLS), ""]
    for k, v in res.items():
        if k.endswith("|test"):
            md.append(f"{k} 95% CI: " + json.dumps(v["ci95"]))
    (E.RESULTS / "violence_av.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    a = ap.parse_args()
    {"train": cmd_train, "eval": cmd_eval}[a.cmd](a)
