#!/usr/bin/env python
"""Evaluate person-safety rules (6 fall, 10 collapse, 41 PPE, 43 forklift risk) on labelled clips.

Stages (run ONE at a time; each loads at most one YOLO model, VLM stage loads only the VLM):
  obs     build cached detector observations for every clip (coco / pose / ppe / forklift), timing each pass
  rules   run the rules on cached observations, print per-clip candidate counts + precision/recall vs labels
  sheets  write contact sheets of every candidate into evals/validation/sheets/<id>/ (for visual review)
  vlm     verify a few candidates per clip with the VLM (Qwen3-VL-4B, short prompt, scale 0.75)

    PYTHONPATH=src .venv/bin/python scripts/eval_person_scenarios.py obs --ids 6,10
    PYTHONPATH=src .venv/bin/python scripts/eval_person_scenarios.py rules --ids 6,10,41,43
Labels live in evals/validation/person_labels.json: {"<id>": {"pos": [clip...], "neg": [clip...]}} (paths relative to repo).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blue_lakehouse.scenarios import observations as O  # noqa: E402
from blue_lakehouse.scenarios import rules_person as RP  # noqa: E402,F401  (registers the 'forklift' pass)

VAL = ROOT / "evals" / "validation"
CACHE = VAL / "_cache"
LABELS = VAL / "person_labels.json"
PASSES = {6: ("coco", "pose"), 10: ("coco", "pose"), 41: ("coco", "ppe"), 43: ("coco", "forklift")}
RULES = {6: RP.rule_fall, 10: RP.rule_fall, 41: RP.rule_ppe, 43: RP.rule_forklift}
_FPS = 2.0


def labels() -> dict:
    return json.loads(LABELS.read_text()) if LABELS.exists() else {}


def cache_file(video: Path, kind: str) -> Path:
    return CACHE / f"{O.video_fingerprint(str(video))}_{kind}_fps{_FPS:g}.pkl.gz"


def build_obs(video: Path, kinds, timings: dict | None = None):
    """VideoObs with cached passes; computes (and times) only the missing ones."""
    import gzip
    import pickle
    obs = O.new_obs(str(video), _FPS)
    for k in kinds:
        cf = cache_file(video, k)
        if cf.exists():
            with gzip.open(cf, "rb") as f:
                obs.dets[k] = pickle.load(f)
            obs.done.add(k)
            continue
        t0 = time.time()
        O.run_model_pass(obs, k)
        dt = time.time() - t0
        if timings is not None:
            timings.setdefault(k, []).append((str(video.name), round(dt, 2), round(obs.duration, 1)))
        CACHE.mkdir(parents=True, exist_ok=True)
        with gzip.open(cf, "wb") as f:
            pickle.dump(obs.dets[k], f)
        O._MODEL_CACHE.clear()   # one model resident at a time
    return obs


def clips(ids):
    L = labels()
    seen = {}
    for sid in ids:
        for role in ("pos", "neg"):
            for c in L.get(str(sid), {}).get(role, []):
                seen.setdefault(c, set()).add(sid)
    return seen, L


def stage_obs(ids):
    cl, _ = clips(ids)
    timings: dict = {}
    for vid, sids in sorted(cl.items()):
        p = ROOT / vid
        if not p.exists():
            print("MISSING", vid)
            continue
        kinds = sorted({k for s in sids for k in PASSES[s]})
        build_obs(p, kinds, timings)
        print("obs", vid, kinds, flush=True)
    out = {k: dict(n=len(v), infer_s=round(sum(x[1] for x in v), 1), video_s=round(sum(x[2] for x in v), 1),
                   x_realtime=round(sum(x[1] for x in v) / max(sum(x[2] for x in v), 1e-6), 3)) for k, v in timings.items()}
    print(json.dumps(out, indent=1))
    if out:
        VAL.mkdir(parents=True, exist_ok=True)
        old = json.loads((VAL / "person_pass_timing.json").read_text()) if (VAL / "person_pass_timing.json").exists() else {}
        old.update(out)
        (VAL / "person_pass_timing.json").write_text(json.dumps(old, indent=1))


def run_rules(ids, cfgs=None):
    cl, L = clips(ids)
    res = {}
    for sid in ids:
        rows = []
        for role in ("pos", "neg"):
            for vid in L.get(str(sid), {}).get(role, []):
                p = ROOT / vid
                if not p.exists():
                    continue
                obs = build_obs(p, PASSES[sid])
                cands = RULES[sid](obs, (cfgs or {}).get(sid, {}), sid)
                rows.append(dict(clip=vid, role=role, n=len(cands), cands=[c.to_dict() for c in cands]))
        res[sid] = rows
    return res


def stage_rules(ids, save=True):
    res = run_rules(ids)
    for sid, rows in res.items():
        pos = [r for r in rows if r["role"] == "pos"]
        neg = [r for r in rows if r["role"] == "neg"]
        tp = sum(r["n"] > 0 for r in pos)
        fa = sum(r["n"] > 0 for r in neg)
        print(f"\n=== scenario {sid}: pos clips detected {tp}/{len(pos)}, neg clips with candidates {fa}/{len(neg)}")
        for r in rows:
            print(f"  [{r['role']}] {r['n']:2d}  {r['clip']}")
            for c in r["cands"][:2]:
                print(f"        {c['start_ts']:.1f}-{c['end_ts']:.1f}s  {c['reason'][:120]}")
        if save:
            (VAL / f"person_rules_{sid}.json").write_text(json.dumps(rows, indent=1, default=str))


def stage_sheets(ids, per_clip=2):
    import importlib
    V = importlib.import_module("blue_lakehouse.scenarios.verify")
    from blue_lakehouse.scenarios.schema import Candidate
    for sid in ids:
        f = VAL / f"person_rules_{sid}.json"
        if not f.exists():
            continue
        out = VAL / "sheets" / str(sid)
        out.mkdir(parents=True, exist_ok=True)
        for r in json.loads(f.read_text()):
            for k, cd in enumerate(r["cands"][:per_clip]):
                c = Candidate(**{kk: cd[kk] for kk in ("scenario_id", "video_path", "start_ts", "end_ts", "score", "reason", "evidence_ts", "box", "track_ids", "meta")})
                sheet, _ = V.make_contact_sheet(c, str(out))
                print(r["role"], r["clip"], k, sheet)


def stage_vlm(ids, per_clip=1):
    import importlib
    V = importlib.import_module("blue_lakehouse.scenarios.verify")
    from blue_lakehouse.scenarios.schema import Candidate
    cli = V.AgentQueryVLMClient()
    out = []
    for sid in ids:
        f = VAL / f"person_rules_{sid}.json"
        for r in json.loads(f.read_text()):
            for k, cd in enumerate(r["cands"][:per_clip]):
                c = Candidate(**{kk: cd[kk] for kk in ("scenario_id", "video_path", "start_ts", "end_ts", "score", "reason", "evidence_ts", "box", "track_ids", "meta")})
                t0 = time.time()
                v = V.verify(c, cli, out_dir=str(VAL / "sheets" / str(sid)))
                out.append(dict(sid=sid, clip=r["clip"], role=r["role"], cand=k, verdict=v.verdict, conf=v.confidence,
                                reason=v.reason, sheet=v.sheet_path, s=round(time.time() - t0, 1)))
                print(out[-1], flush=True)
        (VAL / f"person_vlm_{sid}.json").write_text(json.dumps([o for o in out if o["sid"] == sid], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["obs", "rules", "sheets", "vlm"])
    ap.add_argument("--ids", default="6,10,41,43")
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",")]
    {"obs": stage_obs, "rules": stage_rules, "sheets": stage_sheets, "vlm": stage_vlm}[a.stage](ids)
