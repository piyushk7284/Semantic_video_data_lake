"""Known-person identification matrix on public videos with the real pipeline.

Gallery = ONE clean portrait per enrolled person (all people enrolled together). Each video contains exactly the people listed in
`present`; every other enrolled person is a negative for that video. Reports, per (video, person): recognised (known track) or not,
and every `known` track naming someone who is not in the video (= false match). Strangers (unenrolled people in the videos) must
end `stranger` or `unresolved`, never `known`.
  python scripts/eval_face_matrix.py        -> evals/results/face_matrix.json / .md
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
D = "eval_data/face_demo2/"
PEOPLE = {"Hannah Cloke": "eval_data/face_demo/hannah_cloke_photo.jpg", "Akos Hadhazy": D + "hadhazy_2017.jpg",
          "Raquel Pennington": D + "pennington_b.jpg", "John Malkovich": D + "malkovich_kviff.jpg"}
VIDEOS = [  # (path, present, note)
    ("eval_data/face_demo/face_demo_interview.mp4", ["Hannah Cloke"], "indoor interview (host + guest), then another speaker"),
    (D + "hadhazy_p3.webm", ["Akos Hadhazy"], "outdoor handheld, bystanders"),
    (D + "hadhazy_p1.webm", ["Akos Hadhazy"], "outdoor handheld, bystanders"),
    (D + "hadhazy_p2.webm", ["Akos Hadhazy"], "outdoor handheld, bystanders"),
    (D + "pennington_media.webm", ["Raquel Pennington"], "studio press backdrop"),
    (D + "malkovich_play.webm", ["John Malkovich"], "stage play 360p, other actors"),
    ("eval_data/face_demo/kende.webm", [], "nobody enrolled (negative video)"),
]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="facematrix_"))
    os.environ["VITASENSE_GALLERY_DIR"] = str(tmp / "g")
    from vitasense.lake import gallery as G
    from vitasense.scenarios import rules_stranger as R, stranger_check as SC
    G.create_gallery("all")
    for who, ph in PEOPLE.items():
        G.add_photo("all", who, cv2.imread(str(ROOT / ph)))
    out = []
    for vp, present, note in VIDEOS:
        p = ROOT / vp
        if not p.exists():
            print("missing", vp)
            continue
        obs = SC._obs(str(p), None)
        _, rows = R.evaluate_tracks(obs, {"gallery": "all"})
        tracks = [dict(track_id=tid, start=round(tr[0].t, 1), end=round(tr[-1].t, 1), label=d.label, person=d.person if d.label.startswith("known") else None,
                       best=d.best_face, agg=d.agg_face, prob=d.prob, n_good=d.n_good) for tid, tr, recs, d in rows]
        known = [t for t in tracks if t["label"] == "known"]
        got = sorted({t["person"] for t in known})
        out.append(dict(video=vp, note=note, present=present, recognised=[w for w in present if w in got],
                        missed=[w for w in present if w not in got], false_match=[t for t in known if t["person"] not in present],
                        n_tracks=len(tracks), n_known=len(known), n_stranger=sum(t["label"] == "stranger" for t in tracks),
                        n_unresolved=sum(t["label"] == "unresolved" for t in tracks), tracks=tracks))
        print(vp, "present", present, "recognised", out[-1]["recognised"], "false", [(t["person"], t["start"], t["agg"]) for t in out[-1]["false_match"]],
              "tracks", len(tracks), flush=True)
    pos = sum(len(v["present"]) for v in out)
    hit = sum(len(v["recognised"]) for v in out)
    neg_pairs = sum(len(PEOPLE) - len(v["present"]) for v in out)
    fm = sum(len(v["false_match"]) for v in out)
    summ = dict(positives=pos, recognised=hit, negative_pairs=neg_pairs, false_match_tracks=fm, videos=len(out))
    (ROOT / "evals" / "results" / "face_matrix.json").write_text(json.dumps(dict(summary=summ, videos=out), indent=1, default=float))
    L = ["# Known-person identification on public videos (real pipeline)\n", f"Gallery: one portrait per person ({', '.join(PEOPLE)}). {summ}\n",
         "| video | present | recognised | missed | false `known` tracks | tracks (known/stranger/unresolved) |\n|---|---|---|---|---|---|"]
    for v in out:
        L.append(f"| {Path(v['video']).name} | {', '.join(v['present']) or '-'} | {', '.join(v['recognised']) or '-'} | {', '.join(v['missed']) or '-'} | {len(v['false_match'])} | {v['n_known']}/{v['n_stranger']}/{v['n_unresolved']} |")
    (ROOT / "evals" / "results" / "face_matrix.md").write_text("\n".join(L) + "\n")
    print(summ)


if __name__ == "__main__":
    main()
