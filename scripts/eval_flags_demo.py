"""End-to-end check of the weapon FLAG tier on the demo_sources clips through the real pipeline (run_for_video, isolated db).
weapon_* clips should be flagged (possible/probable), nonweapon_* clips must NOT be.  Writes evals/results/flags_weapon_demo.json.
    scripts/heavy.sh env PYTHONPATH=src .venv/bin/python scripts/eval_flags_demo.py"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")
from vitasense.scenarios import run_for_video  # noqa: E402

db = ROOT / "evals" / "results" / "_cache" / "flags_demo_db"
out = {}
for p in sorted((ROOT / "demo_sources").glob("*weapon_*.mp4")):
    alerts = run_for_video(str(p), [27], db_dir=str(db), write=True)
    flags = json.loads((db / "flags.json").read_text()) if (db / "flags.json").exists() else []
    rej = json.loads((db / "audit_rejected.json").read_text()) if (db / "audit_rejected.json").exists() else []
    mine = [f for f in flags if f["video_id"] == p.name]
    out[p.name] = dict(expect="flag" if p.name.startswith("weapon_") else "none", alerts=len(alerts),
                       flags=[dict(t=[f["start"], f["end"]], tier=f.get("flag_tier"), clip=round(f["verifier_score"], 3), label=f.get("label")) for f in mine],
                       rejected_scores=[round(r["verifier_score"], 3) for r in rej if r["video_id"] == p.name])
    print(p.name, out[p.name], flush=True)
(ROOT / "evals" / "results" / "flags_weapon_demo.json").write_text(json.dumps(out, indent=1))
bad = [k for k, v in out.items() if v["expect"] == "none" and (v["flags"] or v["alerts"])]
print("nonweapon clips flagged:", bad)
