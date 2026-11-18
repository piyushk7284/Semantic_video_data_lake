#!/usr/bin/env python
"""Temporal decode tuning (smoothing window, hysteresis ratio, gap merge, min length) for fight / aggression.
Grid is searched on DEV out-of-fold probabilities only (same objective as violence_lib.pick); the chosen decode is then reported on TEST.
    PYTHONPATH=src .venv/bin/python scripts/violence_tune.py
Writes evals/results/violence_tune.{json,md}; --write stores the chosen decode into violence_model.json (model weights unchanged)."""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_pipeline as E  # noqa: E402
import violence_lib as L  # noqa: E402
from eval_violence import fight_records  # noqa: E402
from vitasense.scenarios import rules_violence as V  # noqa: E402

COLS = ["n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos", "fa_per_hour", "video_recall"]


def objective(tier, m):
    return L.f_beta(m, 0.5 if tier == "fight" else 1.0) - (0.004 if tier == "fight" else 0.001) * m["fa_videos"]


def main(write=False):
    recs = fight_records()
    dev = L.build([r for r in recs if r.get("split") == "dev"], "fight_dev")
    test = L.build([r for r in recs if r.get("split") == "test"], "fight_test")
    oofp = L.oof(dev)
    model = V.load_model()
    res, rows, chosen = {}, [], {}
    for tier in ("fight", "aggression"):
        base = {**V.DEFAULTS[tier], **model.d.get("decode", {}).get(tier, {})}
        best = None
        for hi, ratio, smooth, gap, ml in itertools.product([round(x, 2) for x in np.arange(0.2, 0.9, 0.05)], (0.5, 0.7, 0.85), (1, 3, 5), (1.0, 2.0, 4.0),
                                                           (2.0, 3.0, 4.0) if tier == "fight" else (1.0, 2.0)):
            dec = {**base, "hi": hi, "lo": round(ratio * hi, 3), "smooth": smooth, "gap": gap, "min_len": ml}
            m = E.evaluate_split([(w[0], L.events(w, oofp[k], dec)) for k, w in dev.items() if k in oofp], None)
            sc = objective(tier, m)
            if best is None or sc > best[0]:
                best = (sc, dec, m)
        chosen[tier] = best[1]
        for name, dec in ((f"{tier}: shipped decode", base), (f"{tier}: tuned decode (dev OOF)", best[1])):
            for sp, wins in (("dev(OOF)", dev), ("test", test)):
                items = [(w[0], L.events(w, oofp[k] if sp.startswith("dev") else model.predict(w[2]), dec)) for k, w in wins.items() if len(w[1]) and (k in oofp or not sp.startswith("dev"))]
                m = L.summarise(items)
                res[f"{name}|{sp}"] = m
                rows.append(dict(split=sp, impl=name, **{k: m[k] for k in COLS}))
        print(tier, "chosen", best[1])
    E.jdump(E.RESULTS / "violence_tune.json", dict(chosen=chosen, res=res))
    md = ["# Fight / aggression: temporal decode tuning (smoothing, hysteresis, gap, min length)", "",
          "Grid searched on DEV out-of-fold probabilities; the model weights are unchanged. Test is held out.", "", E.md_table(rows, ["split", "impl"] + COLS), "", f"chosen: `{json.dumps(chosen)}`"]
    (E.RESULTS / "violence_tune.md").write_text("\n".join(md))
    print("\n".join(md))
    if write:
        d = json.loads(V.MODEL_PATH.read_text())
        d.setdefault("decode", {}).update(chosen)
        V.MODEL_PATH.write_text(json.dumps(d, separators=(",", ":")))


if __name__ == "__main__":
    main("--write" in sys.argv)
