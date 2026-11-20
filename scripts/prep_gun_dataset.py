#!/usr/bin/env python
"""Frame benchmark from the Gun Action Recognition Dataset (CC BY-NC; ~/Downloads/Gun_Action_Recognition_Dataset).

    PYTHONPATH=src .venv/bin/python scripts/prep_gun_dataset.py [--root DIR] [--out eval_data/gun_action]

Per clip: COCO label.json has one gun box per labelled frame (image_id = 1-based frame number). We sample frames evenly over the
labelled span (positives) and from No_Gun clips (negatives), write JPEGs and eval_data/gun_action/manifest.jsonl:
  {img, cls: handgun|machine_gun|none, group, cam, clip, frame, t, w, h, boxes: [[x1,y1,x2,y2]...], split: dev|test}
Split is by SCENE GROUP (name prefix before _C, e.g. PAH3, PCH5, N7): every 3rd group (sorted) is test, so no scene is in both.
Model-free (OpenCV only)."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import cv2

CLASSES = {"Handgun": ("handgun", 10), "Machine_Gun": ("machine_gun", 6), "No_Gun": ("none", 8)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "Downloads/Gun_Action_Recognition_Dataset"))
    ap.add_argument("--out", default="eval_data/gun_action")
    ap.add_argument("--min-h", type=int, default=300)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    clips = []
    for folder, (cls, n) in CLASSES.items():
        for d in sorted((root / folder).iterdir()):
            if (d / "video.mp4").exists():
                clips.append((folder, cls, n, d))
    groups = {}
    for folder, cls, n, d in clips:
        groups.setdefault((folder, re.split(r"_C\d", d.name)[0]), None)
    test_groups = set()
    for folder in CLASSES:
        gs = sorted(g for f, g in groups if f == folder)
        test_groups |= {(folder, g) for i, g in enumerate(gs) if i % 3 == 1}
    rows = []
    for folder, cls, n, d in clips:
        group = re.split(r"_C\d", d.name)[0]
        split = "test" if (folder, group) in test_groups else "dev"
        cap = cv2.VideoCapture(str(d / "video.mp4"))
        W, H, N = int(cap.get(3)), int(cap.get(4)), int(cap.get(7))
        fps = cap.get(5) or 30.0
        if H < a.min_h:
            cap.release(); continue
        boxes = {}
        lp = d / "label.json"
        if lp.exists():
            for x in json.load(open(lp))["annotations"]:
                bx, by, bw, bh = x["bbox"]
                boxes.setdefault(x["image_id"], []).append([bx, by, bx + bw, by + bh])
        if cls == "none":
            frames = [int(N * (i + 0.5) / n) + 1 for i in range(n)]
        else:
            fr = sorted(boxes)
            if not fr:
                cap.release(); continue
            frames = [fr[int(len(fr) * (i + 0.5) / n)] for i in range(n)]
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1)
            ok, im = cap.read()
            if not ok:
                continue
            name = f"{folder[:3]}_{d.name}_{f:04d}.jpg"
            cv2.imwrite(str(out / "img" / name), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append(dict(img=f"img/{name}", cls=cls, group=group, clip=d.name, frame=f, t=round((f - 1) / fps, 3), w=W, h=H,
                             boxes=boxes.get(f, []) if cls != "none" else [], split=split))
        cap.release()
    with open(out / "manifest.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    from collections import Counter
    print(len(rows), "frames", Counter((r["cls"], r["split"]) for r in rows))


if __name__ == "__main__":
    main()
