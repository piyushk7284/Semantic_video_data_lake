#!/usr/bin/env python
"""Honest scenario evaluation on whatever footage exists in the repo.

Phase 1: run each scenario's candidate rule on mapped clips (pos = clip plausibly contains it,
         neg = benign control). Phase 2: free detector models, load the VLM, verify top candidates.
There is NO ground-truth labelling: results are "did the rule fire / what did the VLM say", not
precision/recall. Scenarios without mapped footage are reported as "no test footage".

    PYTHONPATH=src .venv/bin/python scripts/eval_scenarios.py [--no-vlm] [--max-seconds 90] [--only 6,11]
"""
import argparse, gc, json, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blue_lakehouse import scenarios as S  # noqa: E402
from blue_lakehouse.scenarios import observations as O  # noqa: E402

SV, HQ, DEMO, TD = "sample_videos", "demo_videos_hq", "sample_videos_demo", "test_dataset"
# scenario id -> [(relative clip path, role, caveat)]
POS = {
    11: [(f"{SV}/chemical-fire-smoke.mp4", "pos", ""), (f"{SV}/sudden-flame-ignition.mp4", "pos", "")],
    45: [(f"{SV}/fire-and-smoke-forest.mp4", "pos", "forest fire, not a construction site")],
    38: [(f"{DEMO}/02_warehouse_fire_outbreak_clear.mp4", "pos", "warehouse fire, not a firework/explosion")],
    16: [(f"{HQ}/child-balcony-risk.mp4", "pos", ""), (f"{DEMO}/03_child_unattended_balcony_window_clear.mp4", "pos", "")],
    17: [(f"{HQ}/pet-activity-monitoring.mp4", "pos", "normal pet activity, not necessarily distress")],
    18: [(f"{HQ}/elderly-wandering-night.mp4", "pos", ""), (f"{DEMO}/01_night_wandering_and_activity_1080p.mp4", "pos", "")],
    19: [(f"{HQ}/night-intruder.mp4", "pos", ""), (f"{HQ}/night-mode-intrusion.mp4", "pos", "")],
    26: [(f"{HQ}/restricted-zone-intrusion.mp4", "pos", "no ROI configured"), (f"{DEMO}/04_perimeter_fence_intrusion_1080p.mp4", "pos", "no ROI configured")],
    27: [(f"{DEMO}/08_weapon_robbery_and_stealing_1080p.mp4", "pos", "")],
    28: [(f"{HQ}/retail-aisle-loitering.mp4", "pos", ""), (f"{SV}/lobby-loitering-anomaly.mp4", "pos", "")],
    29: [(f"{SV}/1080p_abandoned_package_4min.mp4", "pos", ""), (f"{DEMO}/05_abandoned_package_and_loitering_1080p.mp4", "pos", "")],
    30: [(f"{SV}/1080p_street_fight_4min.mp4", "pos", "")],
    31: [(f"{HQ}/parking_lot_perimeter_cctv_1080p.mp4", "pos", "plates probably too small at 1080p wide-angle")],
    32: [(f"{HQ}/highway_traffic_monitoring_1080p.mp4", "pos", "no ground-truth speeders; uncalibrated")],
    33: [(f"{HQ}/highway_traffic_monitoring_1080p.mp4", "pos", "no known wrong-way event")],
    34: [(f"{HQ}/parking_lot_perimeter_cctv_1080p.mp4", "pos", "")],
    35: [(f"{HQ}/traffic_intersection_dense_1080p.mp4", "pos", "")],
    36: [(f"{DEMO}/06_gunshot_shooting_cctv_clear.mp4", "pos", "")],
    39: [(f"{HQ}/street_pedestrians_1080p.mp4", "pos", "11s clip")],
    20: [(f"{SV}/classroom.mp4", "pos", "")],
    23: [(f"{SV}/classroom.mp4", "pos", "")],
    41: [(f"{HQ}/worker-zone-detection.mp4", "pos", "unknown whether workers lack PPE")],
    25: [(f"{HQ}/worker-zone-detection.mp4", "pos", "unknown whether workers lack PPE")],
    42: [(f"{HQ}/worker-zone-detection.mp4", "pos", "")],
    43: [(f"{HQ}/worker-zone-detection.mp4", "pos", "no forklift confirmed")],
}
NEG = {  # benign control (should NOT fire / VLM should say no)
    6: f"{HQ}/street_pedestrians_1080p.mp4", 10: f"{HQ}/street_pedestrians_1080p.mp4",
    11: f"{HQ}/street_pedestrians_1080p.mp4", 27: f"{SV}/classroom.mp4", 29: f"{HQ}/highway_traffic_monitoring_1080p.mp4",
    28: f"{HQ}/street_pedestrians_1080p.mp4", 41: f"{SV}/classroom.mp4", 19: f"{HQ}/street_pedestrians_1080p.mp4",
}
# demo_dataset/<tag>__<source>_N.mp4 (dataset agent) -> scenarios
TAG_MAP = {"forklift_accident": [43, 42], "forklift_overload": [43], "night_intrusion": [19, 26],
           "gunshot_audio_candidate": [36], "highway_traffic": [35, 32, 33]}


def add_demo_dataset():
    d = ROOT / "demo_dataset"
    man = d / "manifest.json"
    if man.exists():
        try:
            m = json.load(open(man))
            items = m if isinstance(m, list) else (m.get("clips") or m.get("videos") or list(m.values()))
            for it in items:
                if not isinstance(it, dict):
                    continue
                f = it.get("path") or it.get("file") or it.get("filename")
                ids = it.get("scenario_numbers") or it.get("scenario_ids") or it.get("scenarios") or it.get("scenario_id") or it.get("scenario")
                ids = [ids] if isinstance(ids, (int, str)) else (ids or [])
                for sid in ids:
                    sid = int(sid) if str(sid).isdigit() else None
                    p = (d / f) if f and not Path(f).is_absolute() else Path(f or "")
                    if sid and p.exists():
                        POS.setdefault(sid, []).append((str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p), "pos", "from demo_dataset manifest"))
        except Exception as e:
            print("manifest unreadable:", e)
    if man.exists():
        return
    for p in sorted(d.glob("*.mp4")):
        tag = p.name.split("__")[0]
        for sid in TAG_MAP.get(tag, []):
            ent = (f"demo_dataset/{p.name}", "pos", "demo_dataset (filename tag)")
            if ent not in POS.setdefault(sid, []):
                POS[sid].append(ent)


def short(c):
    return dict(start=c.start_ts, end=c.end_ts, score=c.score, reason=c.reason, evidence_ts=c.evidence_ts, meta={k: v for k, v in c.meta.items() if k != "boxes"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=90)
    ap.add_argument("--only", default="")
    ap.add_argument("--verify-top", type=int, default=2)
    ap.add_argument("--vlm-model", default=None)
    a = ap.parse_args()
    add_demo_dataset()
    only = {int(x) for x in a.only.split(",") if x}
    listing = {s["id"]: s for s in S.list_scenarios()}
    jobs = []
    for sid in sorted(listing):
        if only and sid not in only:
            continue
        for clip, role, cav in POS.get(sid, []):
            jobs.append((sid, clip, role, cav))
        if sid in NEG and sid in POS:
            jobs.append((sid, NEG[sid], "neg", "benign control"))
    jobs = [j for j in jobs if (ROOT / j[1]).exists()]
    jobs.sort(key=lambda j: j[1])      # group by clip so the observation cache is reused
    rows, cands_by_row = [], []
    cfg = {"max_seconds": a.max_seconds, "evidence_dir": str(ROOT / "evals" / "scenario_evidence"), "max_candidates": 5}
    for sid, clip, role, cav in jobs:
        row = dict(scenario_id=sid, name=listing[sid]["name"], status=listing[sid]["status"], clip=clip, role=role, caveat=cav)
        t0 = time.time()
        try:
            cs = S.detect(sid, str(ROOT / clip), [], cfg)
            row.update(n_candidates=len(cs), candidates=[short(c) for c in cs[:3]], detect_sec=round(time.time() - t0, 1))
        except Exception as e:
            cs = []
            row.update(n_candidates=0, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-600:])
        print(f"[{sid:>2}] {role:3} {Path(clip).name[:48]:48} cands={row['n_candidates']} {row.get('error','')}", flush=True)
        rows.append(row); cands_by_row.append(cs)

    if not a.no_vlm:
        O.free_models(); gc.collect()
        try:
            client = S.AgentQueryVLMClient(model_id=a.vlm_model)
            client._v().load_model()
            vname = client._v().model_id
        except Exception as e:
            client, vname = None, f"unavailable ({e})"
        print("VLM:", vname, flush=True)
        for row, cs in zip(rows, cands_by_row):
            row["vlm_model"] = vname
            if client is None or not cs:
                continue
            row["verifications"] = []
            for c in cs[: a.verify_top]:
                t0 = time.time()
                v = S.verify(c, client, cfg)
                d = v.to_dict(); d["sec"] = round(time.time() - t0, 1); d["candidate_start"] = c.start_ts
                row["verifications"].append(d)
                print(f"   verify s{row['scenario_id']} {Path(row['clip']).name[:30]} t={c.start_ts}: {v.verdict} {v.confidence:.2f} {v.reason[:70]}", flush=True)

    no_footage = [dict(scenario_id=s, name=listing[s]["name"], status=listing[s]["status"], result="no test footage")
                  for s in sorted(listing) if s not in POS and (not only or s in only)]
    out = dict(generated=time.strftime("%Y-%m-%d %H:%M"), max_seconds=a.max_seconds, rows=rows, no_test_footage=no_footage,
               caveat="No ground-truth labels. 'pos' = clip plausibly contains the scenario (not frame-annotated); results are rule-fire / VLM-verdict counts, not precision/recall.")
    (ROOT / "evals").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "evals" / "scenario_report.json", "w"), indent=1, default=str)
    write_md(out)


def write_md(out):
    L = ["# Scenario detection + VLM verification report", "", f"Generated {out['generated']} (first {out['max_seconds']:.0f}s of each clip).", "",
         f"> {out['caveat']}", "",
         "| # | Scenario | Status | Clip | Role | Cands | Top candidate | VLM verdicts | Evidence |", "|--|--|--|--|--|--|--|--|--|"]
    for r in out["rows"]:
        top = r["candidates"][0] if r.get("candidates") else None
        topt = f"{top['start']}-{top['end']}s s={top['score']}: {top['reason'][:60]}" if top else ("ERROR " + r["error"][:60] if r.get("error") else "-")
        vs = "; ".join(f"{v['verdict']}({v['confidence']:.1f}) {v['reason'][:50]}" for v in r.get("verifications", [])) or "-"
        ev = ", ".join(Path(p).name for v in r.get("verifications", [])[:1] for p in [v.get("sheet_path", "")] if p) or "-"
        cav = f" ({r['caveat']})" if r["caveat"] else ""
        L.append(f"| {r['scenario_id']} | {r['name']} | {r['status']} | {Path(r['clip']).name}{cav} | {r['role']} | {r['n_candidates']} | {topt} | {vs} | {ev} |")
    pos = [r for r in out["rows"] if r["role"] == "pos"]; neg = [r for r in out["rows"] if r["role"] == "neg"]
    fired = sum(1 for r in pos if r["n_candidates"]); fneg = sum(1 for r in neg if r["n_candidates"])
    yes = lambda rs: sum(1 for r in rs if any(v["verdict"] == "yes" for v in r.get("verifications", [])))
    L += ["", "## Summary", f"- Positive-mapped runs: {len(pos)}; rule produced >=1 candidate on {fired}; VLM said yes on a candidate in {yes(pos)}.",
          f"- Benign-control runs: {len(neg)}; rule produced candidates on {fneg} (false-alarm candidates); VLM said yes on {yes(neg)}.",
          "- Evidence sheets: evals/scenario_evidence/ (contact sheets and frames).", "", "## No test footage"]
    L += [f"- {n['scenario_id']} {n['name']} [{n['status']}]" for n in out["no_test_footage"]]
    (ROOT / "evals" / "scenario_report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
