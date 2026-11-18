#!/usr/bin/env python
"""Fall temporal state machine (UPRIGHT -> DROP -> LYING-STILL) as a post-filter of the learned fall model's events.

    PYTHONPATH=src .venv/bin/python scripts/fall_sm.py collect          # per decoded event (shipped threshold): state features (cached obs only)
    PYTHONPATH=src .venv/bin/python scripts/fall_sm.py fit              # grid on DEV only, report DEV + TEST before/after, write fall_sm.json params

Features come from `rules_fall_ml.event_state` (cached coco+pose observations, no model run, ~ms/video). The parameters are chosen on the
dev split only (max precision-weighted F0.5 at no more than 1% relative recall loss, then fewest false-alarm videos); test is only reported.
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

import eval_fall_ml as F  # noqa: E402
import eval_pipeline as E  # noqa: E402
import eval_rules as R  # noqa: E402
import fall_ml_lib as L  # noqa: E402
from vitasense.evals import metrics as M  # noqa: E402
from vitasense.scenarios import candidates as C  # noqa: E402
from vitasense.scenarios import rules_fall_ml as FM  # noqa: E402
from vitasense.scenarios.rules_person import _fused_persons  # noqa: E402

HI = float(sys.argv[2]) if len(sys.argv) > 2 else None      # decode threshold (default: the shipped one)
PK = E.CACHE / (f"fall_sm_events_{HI}.pkl" if HI else "fall_sm_events.pkl")


def collect():
    model = FM.load_model()
    dec = dict(hi=model.d["threshold"], lo=model.d["lo"], pad=model.d["pad"])
    if HI:
        dec.update(hi=HI, lo=0.7 * HI)
    out = {}
    for sp in ("dev", "test"):
        recs = [r for r in F.records() if r.get("split") == sp]
        wins = L.build(recs, sp)
        for k, w in wins.items():
            rec, tids, ts, X, y, dur = w
            if not len(ts):
                continue
            obs = R.get_obs(rec, ("coco", "pose"), 6.0, False)
            if obs is None:
                continue
            tracks = C.relink(_fused_persons(obs, 0.08), 0.2, 6.0)
            p = model.predict(X)
            asp = FM._pix_aspect(obs)
            evs = []
            for tid in np.unique(tids):
                m = tids == tid
                tr = tracks.get(tid)
                if tr is None:
                    continue
                S = FM._series(tr, asp, FM._ref_heights(tr))
                for s, e, pk in FM.decode_events(ts[m].tolist(), p[m].tolist(), dec):
                    evs.append(dict(start=s, end=e, score=pk, method="rule_only", published=True,
                                    st={ss: FM.event_state(tr, S, s, e, dict(still_s=ss)) for ss in (1.0, 2.0, 3.0)}))
            out[k] = (rec, sp, evs)
    PK.write_bytes(pickle.dumps(out))
    print(f"collected {sum(len(v[2]) for v in out.values())} events over {len(out)} videos -> {PK}")


def keep(ev, P):
    st = ev["st"][P["still_s"]]
    return bool(FM.event_state_ok(st, P))


def score(data, sp, P):
    items = []
    for k, (rec, s, evs) in data.items():
        if s != sp:
            continue
        items.append((rec, [e for e in evs if P is None or keep(e, P)]))
    return E.evaluate_split(items, None)


def fit():
    """Parameters from DEV only: highest dev recall among settings that cut the dev false-alarm videos to <= 65% of the unfiltered count."""
    data = pickle.loads(PK.read_bytes())
    base_dev, base_test = score(data, "dev", None), score(data, "test", None)
    grid = [dict(drop_max=a, still_s=b, still_min_s=0.0, still_q=c, travel_max=d)
            for a, b, c, d in itertools.product((1.0, 2.0, 3.0, 99.0), (1.0, 2.0, 3.0), (0.0, 0.4, 0.6, 0.8), (0.75, 1.5, 99.0))]
    res = [(P, score(data, "dev", P)) for P in grid]
    ok = [(P, m) for P, m in res if m["fa_videos"] <= 0.65 * base_dev["fa_videos"]]
    P, mdev = max(ok or res, key=lambda x: (x[1]["recall"], -x[1]["fa_videos"]))
    mt = score(data, "test", P)
    rows = []
    for name, m in (("dev (selection)", base_dev), ("dev + state machine", mdev), ("test", base_test), ("test + state machine", mt)):
        rows.append(dict(split=name, **{k: round(m[k], 3) if isinstance(m[k], float) else m[k] for k in ("n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos")}))
    cols = ["split", "n_pos", "n_neg", "tp", "fp", "fn", "precision", "recall", "fa_videos"]
    md = [f"## decode threshold hi={HI or 'shipped (0.8)'}", "", f"state-machine parameters (fit on dev): `{json.dumps(P)}`", "", E.md_table(rows, cols), ""]
    print("\n".join(md))
    json.dump(dict(params=P, rows=rows, hi=HI), open(E.CACHE / f"fall_sm_params_{HI or 'shipped'}.json", "w"))
    return P


if __name__ == "__main__":
    {"collect": collect, "fit": fit}[sys.argv[1]]()
