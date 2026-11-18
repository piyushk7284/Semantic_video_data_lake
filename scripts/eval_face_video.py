"""End-to-end face-identity check on a demo video with the REAL pipeline (stranger_check.run_check).

  python scripts/eval_face_video.py CASE            CASE in evals/face_cases.json: {video, gallery: {person: [photos]}, truth: [[t0, t1, label, who]]}
Builds a throw-away gallery + db dir (the real alerts/galleries are untouched), runs the check, scores each track against the
time-segment truth (label known:<who> | stranger | any), writes evals/results/face_video_<case>.json and a face contact sheet."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(case: str):
    cases = json.loads((ROOT / "evals" / "face_cases.json").read_text())
    c = cases[case]
    tmp = Path(tempfile.mkdtemp(prefix="facecase_"))
    import os
    os.environ["VITASENSE_GALLERY_DIR"] = str(tmp / "galleries")
    from vitasense.lake import gallery as G
    from vitasense.scenarios import stranger_check as SC
    G.create_gallery("g")
    for who, photos in c["gallery"].items():
        for p in photos:
            r = G.add_photo("g", who, cv2.imread(str(ROOT / p)))
            print("enrol", who, p, r)
    vid = str(ROOT / c["video"])
    db = tmp / "db"; db.mkdir()
    run = SC.run_check(vid, Path(vid).name, "g", db_dir=str(db), cache_dir=str(db / "obs_cache"))
    rows = []
    for t in run["tracks"]:
        mid = (t["start"] + t["end"]) / 2
        tr = next((x for x in c["truth"] if x[0] <= mid < x[1]), None)
        rows.append({**{k: t[k] for k in ("track_id", "start", "end", "label", "person", "score", "best_face", "n_good", "n_frames")},
                     "prob": t.get("prob"), "agg_face": t.get("agg_face"), "truth": tr[2:] if tr else None})
    out = ROOT / "evals" / "results" / f"face_video_{case}.json"
    out.write_text(json.dumps(dict(case=case, summary={k: run[k] for k in ("n_tracks", "n_known", "n_stranger", "n_unresolved")}, tracks=rows), indent=1, default=float))
    for r in rows:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    print("evidence:", tmp)


if __name__ == "__main__":
    main(sys.argv[1])
