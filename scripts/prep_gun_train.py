#!/usr/bin/env python
"""CROP-BASED YOLO training set (native-resolution 640x640 windows) from the Gun Action Recognition Dataset (single class 'gun': handgun + machine gun) + hard negatives.

    PYTHONPATH=src .venv/bin/python scripts/prep_gun_train.py [--out eval_data/gun_train]

Scene-group split (same groups as prep_gun_dataset.py): TEST groups are never touched; of the remaining DEV groups every 4th is VAL
(early stopping + threshold selection), the rest TRAIN. Images are resized to <= 1280 px wide. No_Gun clips and our own non-weapon
videos (demo_sources/nonweapon_*, sample_videos/*) supply empty-label negatives (train only; val negatives from No_Gun val groups)."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import cv2

R = Path.home() / "Downloads/Gun_Action_Recognition_Dataset"
N_PER = {"Handgun": 16, "Machine_Gun": 6, "No_Gun": 10}
N_VAL = {"Handgun": 5, "Machine_Gun": 3, "No_Gun": 12}


def groups_split():
    split = {}
    for folder in N_PER:
        gs = sorted({re.split(r"_C\d", d.name)[0] for d in (R / folder).iterdir() if (d / "video.mp4").exists()})
        for i, g in enumerate(gs):
            split[(folder, g)] = "test" if i % 3 == 1 else None
        dev = [g for g in gs if split[(folder, g)] is None]
        for j, g in enumerate(dev):
            split[(folder, g)] = "val" if j % 4 == 0 else "train"
    return split


import random
RNG = random.Random(7)
WINS = (640, 800, 960, 1280)      # window side in native px -> resized to 640: gun scale 1.0 .. 0.5 (full-frame test mode at 1280 is ~0.67)


def save(out, sp, name, im, boxes, n_crops=1, win=None, positive=False):
    """n_crops windows of side `win` (default random from WINS, clamped to the frame) resized to 640. Positive: window contains a gun box."""
    h, w = im.shape[:2]
    for k in range(n_crops):
        s = min(win or RNG.choice(WINS), h, w)
        if positive and boxes:
            g = RNG.choice(boxes); gx1, gy1, gx2, gy2 = g
            lo_x, hi_x = max(0, gx2 - s), min(w - s, gx1); lo_y, hi_y = max(0, gy2 - s), min(h - s, gy1)
            if hi_x < lo_x or hi_y < lo_y:
                continue
            x0 = int(RNG.uniform(lo_x, hi_x)); y0 = int(RNG.uniform(lo_y, hi_y))
        else:
            x0 = RNG.randint(0, w - s); y0 = RNG.randint(0, h - s)
        crop = cv2.resize(im[y0:y0 + s, x0:x0 + s], (640, 640), interpolation=cv2.INTER_AREA)
        k_ = 640 / s; lines = []
        for x1, y1, x2, y2 in boxes:
            a1, b1, a2, b2 = max(x1, x0), max(y1, y0), min(x2, x0 + s), min(y2, y0 + s)
            if a2 <= a1 or b2 <= b1 or (a2 - a1) * (b2 - b1) < 0.6 * (x2 - x1) * (y2 - y1):
                continue
            cx1, cy1, cx2, cy2 = (a1 - x0) * k_ / 640, (b1 - y0) * k_ / 640, (a2 - x0) * k_ / 640, (b2 - y0) * k_ / 640
            if cx2 - cx1 > 0.004 and cy2 - cy1 > 0.004:
                lines.append(f"0 {(cx1+cx2)/2:.5f} {(cy1+cy2)/2:.5f} {cx2-cx1:.5f} {cy2-cy1:.5f}")
        cv2.imwrite(str(out / "images" / sp / f"{name}_{k}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (out / "labels" / sp / f"{name}_{k}.txt").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="eval_data/gun_train"); a = ap.parse_args()
    out = Path(a.out)
    for sp in ("train", "val"):
        (out / "images" / sp).mkdir(parents=True, exist_ok=True); (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
    split = groups_split(); cnt = {}
    for folder in N_PER:
        for d in sorted((R / folder).iterdir()):
            v = d / "video.mp4"
            if not v.exists():
                continue
            g = re.split(r"_C\d", d.name)[0]; sp = split[(folder, g)]
            if sp == "test":
                continue
            cap = cv2.VideoCapture(str(v)); N, H = int(cap.get(7)), int(cap.get(4))
            if H < 300:
                continue
            boxes = {}
            if (d / "label.json").exists():
                for x in json.load(open(d / "label.json"))["annotations"]:
                    bx, by, bw, bh = x["bbox"]; boxes.setdefault(x["image_id"], []).append([bx, by, bx + bw, by + bh])
            n = (N_PER if sp == "train" else N_VAL)[folder]
            fr = sorted(boxes) if folder != "No_Gun" else [int(N * (i + 0.37) / n) + 1 for i in range(n)]
            if folder != "No_Gun":
                fr = [fr[int(len(fr) * (i + 0.5) / n)] for i in range(n)] if fr else []
            for f in fr:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1); ok, im = cap.read()
                if ok:
                    pos = folder != "No_Gun"
                    save(out, sp, f"{folder[:3]}_{d.name}_{f:04d}", im, boxes.get(f, []) if pos else [], n_crops=(2 if sp == "train" else 1) if pos else 1, win=None if sp == "train" else 960, positive=pos)
                    cnt[(folder, sp)] = cnt.get((folder, sp), 0) + 1
            cap.release()
    # our own non-weapon footage: hard negatives (people, vehicles, tools) for TRAIN
    vids = sorted(Path("demo_sources").glob("nonweapon_*.mp4")) + sorted(Path("sample_videos").glob("*.mp4"))
    skip = ("weapon", "gun", "fight", "violence")
    for v in vids:
        if any(s in v.name.lower() for s in skip):
            continue
        cap = cv2.VideoCapture(str(v)); N, H = int(cap.get(7)), int(cap.get(4))
        if H < 300 or N < 30:
            cap.release(); continue
        for i in range(8):
            f = int(N * (i + 0.5) / 8); cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
            if ok:
                save(out, "train", f"own_{v.stem[:40]}_{f:06d}", im, [], n_crops=2); cnt[("own", "train")] = cnt.get(("own", "train"), 0) + 1
        cap.release()
    (out / "gun.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: gun\n")
    print(cnt)


if __name__ == "__main__":
    main()
