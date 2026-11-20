#!/usr/bin/env python
"""Evaluate / fit the query router (scenarios/router.py) on evals/router/queries.jsonl.

    PYTHONPATH=src .venv/bin/python scripts/eval_router.py [--fit] [--write]

--fit grid-searches the semantic thresholds on the DEV queries only; --write stores them in scenarios/answers.json ('router', with provenance). The
report (also evals/results/router_eval.md) gives dev and TEST accuracy: routed correctly, wrongly routed, and generic queries wrongly routed.
"""
import argparse, itertools, json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vitasense.scenarios import router as R

ap = argparse.ArgumentParser()
ap.add_argument("--fit", action="store_true")
ap.add_argument("--write", action="store_true")
a = ap.parse_args()
rows = [json.loads(l) for l in open(ROOT / "evals/router/queries.jsonl")]
for r in rows:
    r["lex"] = R.lexical(r["q"])
    r["lex_id"] = r["lex"].id if r["lex"] else None
    r["sem"] = R.semantic_scores(r["q"])


def predict(r, cfg):
    return r["lex_id"] or R.decide(r["sem"], cfg)


def score(rs, cfg):
    pos = [r for r in rs if r["expect"] is not None]
    neg = [r for r in rs if r["expect"] is None]
    ok = sum(predict(r, cfg) == r["expect"] for r in pos)
    wrong = sum(predict(r, cfg) not in (None, r["expect"]) for r in pos)
    miss = sum(predict(r, cfg) is None for r in pos)
    fp = sum(predict(r, cfg) is not None for r in neg)
    return dict(n_pos=len(pos), correct=ok, wrong_route=wrong, missed=miss, n_neg=len(neg), false_route=fp)


cfg = dict(R.load()["router"])
if a.fit:
    dev = [r for r in rows if r["split"] == "dev"]
    best = None
    for smin, mg, m2 in itertools.product([x / 100 for x in range(60, 96, 2)], [x / 100 for x in range(-4, 16, 1)], [x / 100 for x in range(0, 9, 1)]):
        c = {"semantic_min": smin, "semantic_margin_generic": mg, "semantic_margin_second": m2}
        s = score(dev, c)
        # a wrongly routed generic query hides real results (worse than a missed route that still returns lake results): weigh it double
        obj = s["correct"] - 2 * s["wrong_route"] - 2 * s["false_route"]
        key = (obj, -abs(mg), -smin)
        if best is None or key > best[0]:
            best = (key, c)
    cfg.update(best[1])
    print("fit on dev:", best[1])
    if a.write:
        d = json.loads(R.ANSWERS_PATH.read_text())
        d["router"].update(best[1])
        d["router"]["fit"] = "scripts/eval_router.py on evals/router/queries.jsonl dev split; objective correct - 2*wrong_route - 2*false_route"
        R.ANSWERS_PATH.write_text(json.dumps(d, indent=2) + "\n")
lines = ["# Query router evaluation", "", f"thresholds: {json.dumps({k: v for k, v in cfg.items() if k.startswith('semantic')})}", "",
         "| split | stage | queries routed correctly | wrongly routed | missed (-> lake search) | generic queries wrongly routed |", "|---|---|---|---|---|---|"]
for sp in ("dev", "test"):
    rs = [r for r in rows if r["split"] == sp]
    lex_only = score(rs, {**cfg, "semantic_min": 9.0})
    full = score(rs, cfg)
    for nm, s in (("lexical only", lex_only), ("lexical + semantic", full)):
        lines.append(f"| {sp} | {nm} | {s['correct']}/{s['n_pos']} | {s['wrong_route']} | {s['missed']} | {s['false_route']}/{s['n_neg']} |")
lines += ["", "Errors on the TEST split:"]
for r in rows:
    if r["split"] == "test" and predict(r, cfg) != r["expect"]:
        lines.append(f"- `{r['q']}`: expected {r['expect']}, got {predict(r, cfg)}")
txt = "\n".join(lines)
print(txt)
(ROOT / "evals/results").mkdir(exist_ok=True)
(ROOT / "evals/results/router_eval.md").write_text(txt + "\n")
