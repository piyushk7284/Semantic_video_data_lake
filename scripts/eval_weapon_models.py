#!/usr/bin/env python
"""Weapon (firearm) detector survey: many pretrained YOLO firearm detectors x 3 inference modes, on a few real positives and
a bank of surveillance negatives.  All detections are cached (conf >= 0.05) so every threshold/metric analysis is offline.

    scripts/heavy.sh env PYTHONPATH=src .venv/bin/python scripts/eval_weapon_models.py run --model subh_firearm_n --set pos
    PYTHONPATH=src .venv/bin/python scripts/eval_weapon_models.py report            # -> evals/results/weapon_models.{md,json}
    PYTHONPATH=src .venv/bin/python scripts/eval_weapon_models.py viz --model X --mode tiled --video cctv_gun_1 [--conf .2]

Modes
  full   : pillarbox/letterbox bars cropped away, frame normalised to <= 720 px tall, one pass at imgsz 1280
  tiled  : SAHI-style 384 px tiles (stride 288, ~25 % overlap) each run at the model's tile imgsz (640), class-wise NMS merge
  person : COCO person boxes (yolo11m on the same tiles, cached per video) -> square crop around each person (1.5x, >=96 px)
           upscaled to imgsz 640 -> firearm model on the crop

Weights live in $WEAPON_DL (scratch download dir) or weights/ ; see CANDS.  Cache: $WEAPON_CACHE (default scratchpad).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")
SCRATCH = Path("/private/tmp/claude-501/-Users-piyushkumar-Desktop-work-video-lakehouse-git-repos-mvp/"
               "be6a9449-34ad-4e09-bffe-9e158c851904/scratchpad")
DL = Path(os.environ.get("WEAPON_DL", SCRATCH / "dl"))
CACHE = Path(os.environ.get("WEAPON_CACHE", SCRATCH / "wcache"))
OUT_MD = ROOT / "evals" / "results" / "weapon_models.md"
OUT_JSON = ROOT / "evals" / "results" / "weapon_models.json"
CONF0 = 0.05           # cache floor
TILE, STRIDE = 384, 288
DEV = os.environ.get("WEAPON_DEV", "mps")

# name -> (file, gun class names (lower), tile imgsz, repo / note)
CANDS = {
    "baseline_ours":    (ROOT / "weights/weapon_yolov8_cctv.pt", {"weapon"}, 640, "our current weights (cive202/weapon-detection-yolov8-cctv)"),
    "subh_firearm_n":   (DL / "subh_firearm_n.pt", {"gun"}, 640, "Subh775/Firearm_Detection_Yolov8n (AGPL)"),
    "subh_threat_n":    (DL / "subh_threat_n.pt", {"gun"}, 640, "Subh775/Threat-Detection-YOLOv8n == akhil0238/Weapon_Detection (MIT)"),
    "cosgun_11n":       (DL / "cosgun_gunknife_11n.pt", {"gun"}, 640, "cosgun99/gun-knife-yolo11n (MIT)"),
    "zcket_gun":        (DL / "zcket_gun.pt", {"0"}, 640, "Zcket/gun_dtct best.pt (MIT)"),
    "zcket_bg1k":       (DL / "zcket_gun_bg1k.pt", {"0"}, 640, "Zcket/gun_dtct yolov8_background1k_best.pt (MIT)"),
    "fatima_guns":      (DL / "fatima_weapon.pt", {"guns"}, 640, "FatimaNoorAI/weapon-detection"),
    "hadi_pistol":      (DL / "hadi_weapon.pt", {"pistol"}, 640, "Hadi959/weapon-detection-yolov8"),
    "shumas_pistol":    (DL / "pistol_shumas.pt", {"pistol"}, 640, "ShumasChohan/Pistol-Detection"),
    "kallakiran_gun":   (DL / "kallakiran_gun.pt", {"gun"}, 640, "KALLAKIRAN/gundetection (Apache-2.0)"),
    "rishp9_mark2":     (DL / "rishp9_mark2.pt", {"weapon"}, 640, "rishp9/CCTV-Threat-Detection-Models weapon-detection-model-mark2"),
    "izzy_v8m":         (DL / "izzy_best.pt", {"gun", "rifle"}, 640, "Izzy-Oliver1961/weapon-detector-yolov8 (MIT, 4 cls)"),
    "sai9391_v8m":      (DL / "sai9391_v8m.pt", {"gun"}, 640, "Sai9391/Weapon-detection-yolov8m (MIT)"),
    "wuhp_guns11m":     (DL / "wuhp_guns100_11m.pt", {"gun"}, 640, "wuhp/guns-100-11m"),
    "shanta_gun_l":     (DL / "shanta_gun.pt", {"weapon"}, 640, "Shantanukadam/weapon_detection gun.pt (155 MB)"),
    "haider_26x":       (DL / "haider_26x.pt", {"firearm"}, 1024, "HaiderKhan6410/weapon-yolo26x (118 MB, imgsz 1024)"),
    "mace_v8m":         (SCRATCH / "dl_gh/mace_v8m.pt", {"gun"}, 640, "macedoti13/Real-Time-Gun-Detection-YOLOv8 yolov8m (classes armed/unarmed/gun; CCTV-oriented)"),
    "mace_v8s":         (SCRATCH / "dl_gh/mace_v8s.pt", {"gun"}, 640, "macedoti13/Real-Time-Gun-Detection-YOLOv8 yolov8s"),
    "putbullet_11":     (SCRATCH / "dl_gh/putbullet_best.pt", {"gun"}, 640, "putbullet/firearms-detection-system best.pt (YOLO11m?, trained 416)"),
    "sameel_11n":       (SCRATCH / "dl_gh/sameel_11.pt", {"gun"}, 640, "sameelkhan20/GunDetectionYOLO11 best.pt"),
    "puyz_g2":          (SCRATCH / "dl_gh/puyz_g2.pt", {"weapon"}, 640, "Puyz/weapon-knife-detection best_g2.pt"),
    "samet_pistol":     (SCRATCH / "dl_gh/samet_pistol.pt", {"tabanca"}, 640, "Samet-Berkay-Taskin/Real-Time-Pistol-Detection-Yolov8"),
    "libre9p2s":        (SCRATCH / "dl_ext/libreyolo9p2s_thieves.pt", {"gun", "rifle"}, 640, "lag25/libreyolo9p2-s-thieves-gun-knife-mask (YOLOv9-P2-s, 96 MB)"),
    "rfdetr_nano":      (SCRATCH / "dl_ext/rfdetr_threat_best_total.pth", {"gun"}, 640, "Subh775/Threat-Detection-RFDETR (RF-DETR nano, 120 MB)"),
}
PERSON_W = ROOT / "yolo11m.pt"


def P(*a):
    print(*a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------ videos
def V(name, path, kind, fps, t0=0.0, t1=30.0, win=None, roi=None, note=""):
    return dict(name=name, path=path, kind=kind, fps=fps, t0=t0, t1=t1, win=win, roi=roi, note=note)


VIDEOS = [
    # primary positives. roi = manually measured shooter/hand region in ORIGINAL frame px; win = action window (s)
    V("cctv_gun_1", "vitasense_uploads/cctv_gun_1.mp4", "pos", 10, 0, 4, (0, 4), [600, 60, 760, 235], "user-verified, night, gun ~15-20 px"),
    V("cctv_gun_2", "vitasense_uploads/cctv_gun_2.mp4", "pos", 10, 0, 3, (0, 3), [600, 60, 760, 235], "user-verified, night, gun ~15-20 px"),
    V("nashville_church_hall", "demo_sources/weapon_nashville_church_hall_rifle.mp4", "pos", 5, 0, 15, (8.8, 12.8), [140, 110, 360, 360], "rifle, indoor hall, ~60 px"),
    V("nashville_lobby", "demo_sources/weapon_nashville_lobby_rifle.mp4", "pos", 5, 0, 12, (1.2, 7.0), None, "rifle, lobby, 100-250 px (win: person-overlap rule)"),
    V("store_robbery", "demo_sources/weapon_store_counter_handgun_robbery.mp4", "pos", 5, 0, 12, (0.0, 7.0), None, "handgun, store counter 360p (win: person-overlap rule)"),
]
FILM_POS = ["Deadpool.2.2018___0-04-46_0-05-01_label_B2-0-0", "Sin.City.2005___0-29-34_0-29-56_label_B2-0-0",
            "Sin.City.2005___0-32-00_0-32-16_label_B2-0-0", "Saving.Private.Ryan.1998___02-25-42_02-26-03_label_B2-0-0",
            "Tropa.de.Elite.2.2010___01-33-01_01-33-30_label_B2-0-0", "Desperado.1995___00-38-36_00-39-21_label_B1-B2-0"]
_xd = {json.loads(l)["video"]: json.loads(l) for l in (ROOT / "evals/datasets/weapon.jsonl").read_text().splitlines() if l.strip()}
for _f in FILM_POS:
    _p = f"eval_data/xd_violence/{_f}.mp4"
    if _p in _xd:   # film clips, coarse 'shooting' windows: reported separately (many have no visible gun every frame)
        _iv = _xd[_p]["intervals"]
        VIDEOS.append(V("film_" + _f.split("___")[0][:12] + "_" + _f.split("___")[1][:8], _p, "film", 4, 0, 25, (_iv[0]["start"], _iv[-1]["end"]), None, "film 'shooting' (coarse)"))
NEG = [
    "demo_sources/nonweapon_indoor_fall_staged.mp4", "demo_sources/nonweapon_night_intrusion_sapol_1.mp4",
    "demo_sources/nonweapon_package_delivery_1.mp4", "demo_sources/nonweapon_package_delivery_2.mp4",
    "demo_sources/nonweapon_parking_lot.mp4", "demo_sources/nonweapon_retail_occupancy.mp4",
    "demo_sources/nonweapon_stranger_near_vehicle.mp4", "demo_sources/nonweapon_workers_tools_1.mp4",
    "demo_sources/nonweapon_workers_tools_3.mp4", "demo_sources/night-intruder.mp4",
    "demo_sources/night_home_invasion_cam11.mp4", "demo_sources/dogs_cctv_yard.mp4",
    "demo_videos_hq/elderly-wandering-night.mp4", "demo_videos_hq/night_infrared_perimeter_cctv_1080p.mp4",
    "demo_videos_hq/parking_lot_perimeter_cctv_1080p.mp4", "demo_videos_hq/street_pedestrians_1080p.mp4",
    "demo_videos_hq/restricted-zone-intrusion.mp4", "demo_videos_hq/retail-aisle-loitering.mp4",
    "demo_videos_hq/supermarket_checkout_retail_1080p.mp4", "demo_videos_hq/classroom.mp4",
    "demo_videos_hq/child-balcony-risk.mp4", "demo_videos_hq/worker-zone-detection.mp4",
    "eval_data/avenue/avenue_train_01.mp4", "eval_data/avenue/avenue_train_05.mp4",
    "eval_data/xd_violence/Bad.Boys.1995___00-10-00_00-11-52_label_A.mp4",
    "eval_data/xd_violence/Desperado.1995___00-19-00_00-20-31_label_A.mp4",
    "eval_data/xd_violence/Tropa.de.Elite.2.2010___01-33-31_01-34-20_label_A.mp4",
    "eval_data/xd_violence/Shoplifters.2018___00-17-30_00-19-10_label_A.mp4",
]
for _p in NEG:
    _n = Path(_p).stem
    VIDEOS.append(V("neg_" + _n.replace("nonweapon_", "")[:22].replace("_label_A", "") + "_" + hashlib.md5(_p.encode()).hexdigest()[:3], _p, "neg", 2, 0, 30, None, None,
                    "film (no violence)" if "xd_violence" in _p else "surveillance"))
BYNAME = {v["name"]: v for v in VIDEOS}
SETS = {"pos": [v["name"] for v in VIDEOS if v["kind"] == "pos"],
        "film": [v["name"] for v in VIDEOS if v["kind"] == "film"],
        "neg": [v["name"] for v in VIDEOS if v["kind"] == "neg"],
        "negs": [v["name"] for v in VIDEOS if v["kind"] == "neg"][::2],       # every 2nd negative (screening)
        "all": [v["name"] for v in VIDEOS]}


# ------------------------------------------------------------------ frames
def content_rect(cap, n=8):
    """Bounding box of non-black content (pillar/letterbox removed), from n sampled frames."""
    import cv2
    import numpy as np
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cm = rm = None
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(tot * (i + 0.5) / n) if tot else i * 30)
        ok, f = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        c, r = g.max(axis=0), g.max(axis=1)
        cm = c if cm is None else np.maximum(cm, c)
        rm = r if rm is None else np.maximum(rm, r)
    if cm is None:
        return 0, 0, 1, 1
    xs, ys = np.where(cm > 24)[0], np.where(rm > 24)[0]
    h, w = len(rm), len(cm)
    x0, x1 = (int(xs[0]), int(xs[-1]) + 1) if len(xs) else (0, w)
    y0, y1 = (int(ys[0]), int(ys[-1]) + 1) if len(ys) else (0, h)
    if x1 - x0 < 0.4 * w or y1 - y0 < 0.4 * h:
        return 0, 0, w, h
    return x0, y0, x1, y1


def iter_frames(v, maxh=720):
    """yield (t, bgr content image <= maxh tall, (x0, y0, scale)) at v['fps'] from t0..t1."""
    import cv2
    cap = cv2.VideoCapture(str(ROOT / v["path"]))
    x0, y0, x1, y1 = content_rect(cap)
    nat = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(nat / v["fps"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(v["t0"] * nat))
    i = int(v["t0"] * nat)
    while True:
        ok, f = cap.read()
        if not ok or i / nat > v["t1"]:
            break
        if (i - int(v["t0"] * nat)) % step == 0:
            c = f[y0:y1, x0:x1]
            s = min(1.0, maxh / c.shape[0])
            if s < 1:
                c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            yield round(i / nat, 3), c, (x0, y0, s)
        i += 1
    cap.release()


def tile_grid(w, h, tile=TILE, stride=STRIDE):
    def pos(L):
        if L <= tile:
            return [0]
        n = -(-(L - tile) // stride) + 1
        return [round(i * (L - tile) / (n - 1)) for i in range(n)]
    return [(x, y, min(tile, w), min(tile, h)) for y in pos(h) for x in pos(w)]


# ------------------------------------------------------------------ inference
class Runner:
    def __init__(self, weights, device=DEV):
        self.ext = None
        if str(weights).endswith(".pth"):      # RF-DETR (needs `pip install rfdetr`, run from a scratch venv: WEAPON_PY)
            self.ext = "rfdetr"
            from rfdetr import RFDETRNano
            self.m = RFDETRNano(pretrain_weights=str(weights), device=device)
            self.names = {0: "bg", 1: "gun", 2: "explosive", 3: "grenade", 4: "knife"}
        elif "libreyolo" in str(weights):      # LibreYOLO9-P2 (needs `pip install libreyolo`)
            self.ext = "libre"
            from libreyolo import LibreYOLO
            self.m = LibreYOLO(str(weights), device=device)
            self.names = {int(k): str(v) for k, v in dict(enumerate(self.m.names) if isinstance(self.m.names, (list, tuple)) else self.m.names).items()}
        else:
            from ultralytics import YOLO
            self.m = YOLO(str(weights))
            self.names = {int(k): str(v) for k, v in self.m.names.items()}
        self.dev = device

    def _ext_one(self, img, imgsz, conf):
        import cv2
        if self.ext == "rfdetr":
            det = self.m.predict(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), threshold=conf)
            return [(*map(float, xy), float(c), int(k)) for xy, c, k in zip(det.xyxy, det.confidence, det.class_id)]
        r = self.m(img, conf=conf, imgsz=imgsz)
        b = r["boxes"] if isinstance(r, dict) else r.boxes
        xyxy = b["xyxy"] if isinstance(b, dict) else b.xyxy
        cf = r["scores"] if isinstance(r, dict) and "scores" in r else (b["conf"] if isinstance(b, dict) else b.conf)
        cl = r["classes"] if isinstance(r, dict) and "classes" in r else (b["cls"] if isinstance(b, dict) else b.cls)
        return [(*map(float, xy), float(c), int(k)) for xy, c, k in zip(xyxy, cf, cl)]

    def predict(self, imgs, imgsz, conf=CONF0, iou=0.6):
        """list of bgr imgs -> per image list of (x1,y1,x2,y2,conf,cls)."""
        if not imgs:
            return []
        if self.ext:
            return [self._ext_one(im, imgsz, conf) for im in imgs]
        out = []
        for i in range(0, len(imgs), 12):
            rs = self.m.predict(imgs[i:i + 12], imgsz=imgsz, conf=conf, iou=iou, device=self.dev, verbose=False, half=False)
            for r in rs:
                b = r.boxes
                out.append([] if b is None or len(b) == 0 else
                            [(*map(float, xy), float(c), int(k)) for xy, c, k in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy())])
        return out


def nms_merge(dets, iou=0.5):
    """class-wise NMS over [(x1,y1,x2,y2,conf,cls)]."""
    import torch
    import torchvision
    if len(dets) < 2:
        return dets
    t = torch.tensor(dets)
    keep = torchvision.ops.batched_nms(t[:, :4], t[:, 4], t[:, 5].long(), iou)
    return [dets[i] for i in keep.tolist()]


def run_tiles(runner, img, imgsz, keep_cls=None):
    H, W = img.shape[:2]
    grid = tile_grid(W, H)
    res = runner.predict([img[y:y + h, x:x + w] for x, y, w, h in grid], imgsz)
    d = []
    for (x, y, w, h), rr in zip(grid, res):
        d += [(a + x, b + y, c + x, e + y, cf, k) for a, b, c, e, cf, k in rr if keep_cls is None or k in keep_cls]
    return nms_merge(d)


def person_boxes(video):
    """cached COCO person boxes per sampled frame (normalised-content coords): [[t, [[x1,y1,x2,y2,conf],..]],..]"""
    f = CACHE / "persons" / f"{video['name']}.json"
    if f.exists():
        return json.loads(f.read_text())
    r = Runner(PERSON_W)
    out = []
    for t, img, _ in iter_frames(video):
        d = run_tiles(r, img, 640, keep_cls={0})
        out.append([t, [[round(a, 1), round(b, 1), round(c, 1), round(e, 1), round(cf, 3)] for a, b, c, e, cf, _ in d if cf >= 0.2]])
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    del r
    return out


def person_crop(img, box, scale=1.5, minside=96):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box[:4]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max(max(x2 - x1, y2 - y1) * scale, minside)
    a, b = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    c, d = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
    return a, b, img[b:d, a:c]


def to_orig(d, o):
    x0, y0, s = o
    return [round(d[0] / s + x0, 1), round(d[1] / s + y0, 1), round(d[2] / s + x0, 1), round(d[3] / s + y0, 1), round(d[4], 3), d[5]]


def run_one(model, mode, video, runner, cands=CANDS):
    """-> {frames:[[t,[dets in ORIGINAL frame px]],..], sec, n_infer}  (dets: x1,y1,x2,y2,conf,cls)"""
    spec = cands[model]
    tile_sz = spec[2]
    persons = person_boxes(video) if mode == "person" else None
    frames, n_inf, t_inf = [], 0, 0.0
    for fi, (t, img, o) in enumerate(iter_frames(video)):
        t1 = time.perf_counter()
        if mode == "full":
            d = nms_merge(runner.predict([img], 1280)[0]); n_inf += 1
        elif mode == "tiled":
            d = run_tiles(runner, img, tile_sz); n_inf += len(tile_grid(img.shape[1], img.shape[0]))
        else:
            pb = sorted(persons[fi][1], key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:10]
            crops = [person_crop(img, b) for b in pb]
            res = runner.predict([c[2] for c in crops], tile_sz)
            d = []
            for (a, b, _), rr in zip(crops, res):
                d += [(p + a, q + b, r + a, s + b, cf, k) for p, q, r, s, cf, k in rr]
            d = nms_merge(d); n_inf += len(crops)
        t_inf += time.perf_counter() - t1
        frames.append([t, [to_orig(x, o) for x in d]])
    return {"frames": frames, "sec": round(t_inf, 2), "n_infer": n_inf, "n_frames": len(frames)}


def cmd_run(a):
    models = a.model.split(",") if a.model != "all" else list(CANDS)
    vids = [BYNAME[n] for n in (SETS[a.set] if a.set in SETS else a.set.split(","))]
    modes = a.mode.split(",")
    for m in models:
        spec = CANDS[m]
        if not Path(spec[0]).exists():
            P("missing", spec[0]); continue
        todo = [(mo, v) for mo in modes for v in vids if a.refresh or not (CACHE / "dets" / f"{m}__{mo}__{v['name']}.json").exists()]
        if not todo:
            continue
        r = Runner(spec[0])
        P(f"[{m}] classes={r.names} todo={len(todo)}")
        meta_f = CACHE / "meta" / f"{m}.json"
        meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
        for mo, v in todo:
            t0 = time.time()
            res = run_one(m, mo, v, r)
            res["names"] = r.names
            f = CACHE / "dets" / f"{m}__{mo}__{v['name']}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(res))
            P(f"  {mo:6s} {v['name']:34s} frames={res['n_frames']:4d} infer={res['n_infer']:5d} {res['sec']:6.1f}s "
              f"({res['n_infer'] / max(res['sec'], 1e-6):5.1f}/s)")
        meta.update({"rss_mb_peak_proc": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 0), "device": DEV})
        meta_f.parent.mkdir(parents=True, exist_ok=True)
        meta_f.write_text(json.dumps(meta))
        del r


# ------------------------------------------------------------------ analysis
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def load_dets(model, mode, vname):
    f = CACHE / "dets" / f"{model}__{mode}__{vname}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    gun = {int(k) for k, v in d["names"].items() if str(v).lower() in CANDS[model][1]}
    d["frames"] = [[t, [x for x in ds if x[5] in gun]] for t, ds in d["frames"]]
    return d


def static_flags(frames, min_s=1.5, thr=0.7):
    """mark each det True if it belongs to an IoU>thr chain (linked frame-to-frame, gap<=1 frame) lasting >= min_s.
    Person overlap is evaluated by the caller (a static box on a person is not 'no person overlap')."""
    tracks = []   # [last_box, first_t, last_t, [(fi,di)]]
    for fi, (t, ds) in enumerate(frames):
        used = set()
        for tr in tracks:
            if fi - tr["lastfi"] > 2:
                continue
            best, bi = 0, None
            for di, d in enumerate(ds):
                if di in used:
                    continue
                s = iou(tr["box"], d)
                if s > best:
                    best, bi = s, di
            if best > thr:
                used.add(bi); tr["box"] = ds[bi]; tr["last"] = t; tr["lastfi"] = fi; tr["mem"].append((fi, bi))
        for di, d in enumerate(ds):
            if di not in used:
                tracks.append({"box": d, "first": t, "last": t, "lastfi": fi, "mem": [(fi, di)]})
    flags = {}
    for tr in tracks:
        st = (tr["last"] - tr["first"]) >= min_s
        for m in tr["mem"]:
            flags[m] = st
    return flags


def center_in(d, r):
    cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
    return r[0] <= cx <= r[2] and r[1] <= cy <= r[3]


def box_in_persons(d, pbs, pad=0.25):
    for p in pbs:
        w, h = p[2] - p[0], p[3] - p[1]
        if p[0] - pad * w <= (d[0] + d[2]) / 2 <= p[2] + pad * w and p[1] - pad * h <= (d[1] + d[3]) / 2 <= p[3] + pad * h:
            return True
    return False


def persons_orig(vname):
    """person boxes per sampled frame in ORIGINAL px (need content offsets -> recompute once per video)."""
    v = BYNAME[vname]
    pb = person_boxes(v)
    out = []
    it = iter_frames(v)
    for (t, _, o), (_, bs) in zip(it, pb):
        out.append([t, [to_orig(b + [0], o)[:4] for b in bs]])
    return out


_PO = {}


def analyse(model, mode, v, conf):
    """per-video analysis at a confidence threshold. -> dict"""
    d = load_dets(model, mode, v["name"])
    if d is None:
        return None
    fr = [[t, [x for x in ds if x[4] >= conf]] for t, ds in d["frames"]]
    st = static_flags(fr)
    n_det = sum(len(ds) for _, ds in fr)
    out = {"frames": len(fr), "dets": n_det, "sec": d["sec"], "n_infer": d["n_infer"], "static": 0, "moving": 0, "frames_with_det": 0}
    po = None
    if v["kind"] != "neg" and (v["roi"] is None):
        po = _PO.get(v["name"]) or _PO.setdefault(v["name"], persons_orig(v["name"]))
    hits, hit_frames, best = 0, set(), 0.0
    stat_boxes = 0
    for fi, (t, ds) in enumerate(fr):
        if ds:
            out["frames_with_det"] += 1
        for di, x in enumerate(ds):
            is_static = st.get((fi, di), False)
            # static false box = static chain with no person overlap (person boxes only exist for pos/film; negatives: assume none)
            if is_static:
                out["static"] += 1
            else:
                out["moving"] += 1
            if v["win"] and v["win"][0] <= t <= v["win"][1]:
                if v["roi"]:
                    ok = center_in(x, v["roi"]) and max(x[2] - x[0], x[3] - x[1]) <= 90   # gun/hand-sized, not a car-sized box
                else:
                    ok = box_in_persons(x, po[fi][1])
                    pmax = max([max(p[2] - p[0], p[3] - p[1]) for p in po[fi][1]] or [0])
                    ok = ok and max(x[2] - x[0], x[3] - x[1]) <= 1.2 * pmax   # not larger than the biggest person
                if ok and not is_static:
                    hits += 1; hit_frames.add(fi); best = max(best, x[4])
    out["hit_dets"] = hits
    out["hit_frames"] = len(hit_frames)
    out["hit_best_conf"] = round(best, 3)
    if v["win"]:
        out["win_frames"] = sum(1 for t, _ in fr if v["win"][0] <= t <= v["win"][1])
    return out


def cmd_bench(a):
    """speed + peak RSS of one model in its own process (use `scripts/heavy.sh --exclusive`)."""
    import cv2
    import numpy as np
    models = a.model.split(",")
    for m in models:
        r = Runner(CANDS[m][0])
        v = BYNAME["cctv_gun_1"]
        t, img, _ = next(iter_frames(v))
        grid = tile_grid(img.shape[1], img.shape[0])
        tiles = [img[y:y + h, x:x + w] for x, y, w, h in grid]
        crop = [cv2.resize(img[60:240, 560:780], (220, 180))]
        sz = CANDS[m][2]
        r.predict(tiles[:2], sz)                                   # warm-up (MPS shader compile)
        out = {"device": DEV, "tiles_per_frame": len(tiles), "imgsz_tile": sz}
        for key, fn in (("full1280", lambda: r.predict([img], 1280)), ("tiles", lambda: r.predict(tiles, sz)), ("crop", lambda: r.predict(crop, sz))):
            ts = []
            for _ in range(6):
                t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
            out[key + "_ms"] = round(1000 * float(np.median(ts)), 1)
        out["ms_per_tile"] = round(out["tiles_ms"] / len(tiles), 1)
        out["tile_fps"] = round(1000 / out["ms_per_tile"], 1)
        out["tiled_frame_fps"] = round(1000 / out["tiles_ms"], 2)
        out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
        out["weights_mb"] = round(Path(CANDS[m][0]).stat().st_size / 1e6, 1)
        f = CACHE / "bench" / f"{m}.json"
        f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(out))
        print(m, json.dumps(out), flush=True)
        del r


def _agg(m, mode, conf):
    """aggregate one (model, mode, conf) over every cached video."""
    res = {}
    for v in VIDEOS:
        r = analyse(m, mode, v, conf)
        if r:
            res[v["name"]] = r
    return res


def _summ(res):
    """-> dict of headline numbers from per-video analyse results"""
    pos = [n for n in res if BYNAME[n]["kind"] == "pos"]
    film = [n for n in res if BYNAME[n]["kind"] == "film"]
    neg = [n for n in res if BYNAME[n]["kind"] == "neg"]
    other = [n for n in pos if not n.startswith("cctv_gun")] + film
    return {
        "cctv": {n: (res[n]["hit_frames"], res[n]["win_frames"], res[n]["static"], res[n]["moving"] - res[n]["hit_dets"], res[n]["hit_best_conf"]) for n in pos if n.startswith("cctv_gun")},
        "other_hit_clips": sum(1 for n in other if res[n]["hit_frames"] > 0), "n_other": len(other),
        "pos_other": {n: (res[n]["hit_frames"], res[n]["win_frames"], res[n]["static"]) for n in other},
        "neg_fa_videos": sum(1 for n in neg if res[n]["moving"] + res[n]["static"] > 0), "n_neg": len(neg),
        "neg_moving": sum(res[n]["moving"] for n in neg), "neg_static": sum(res[n]["static"] for n in neg),
        "neg_static_videos": sum(1 for n in neg if res[n]["static"] > 0),
        "neg_frames": sum(res[n]["frames"] for n in neg),
        "neg_fa_per_video": {n: res[n]["moving"] + res[n]["static"] for n in neg if res[n]["moving"] + res[n]["static"] > 0},
    }


GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def cmd_report(a):
    models = [m for m in CANDS if (CACHE / "meta" / f"{m}.json").exists()]
    rows = []
    for m in models:
        for mode in ("full", "tiled", "person"):
            per_conf = {}
            for c in GRID:
                res = _agg(m, mode, c)
                if not res:
                    break
                per_conf[c] = _summ(res)
            if not per_conf:
                continue
            has_neg = per_conf[GRID[0]]["n_neg"] > 0
            # threshold picked WITHOUT the two cctv_gun clips: lowest conf with <=1 false-alarm negative video (and, as tie-break, max
            # recall on the other positives); if no negatives were run for this model, pick lowest conf with other-pos recall maximal
            ok = [c for c in GRID if per_conf[c]["neg_fa_videos"] <= a.max_fa] if has_neg else GRID
            pick = min(ok, key=lambda c: (-per_conf[c]["other_hit_clips"], c)) if ok else GRID[-1]
            rows.append({"model": m, "mode": mode, "has_neg": has_neg, "picked_conf": pick, "per_conf": per_conf})
    bench = {m: json.loads(f.read_text()) for m in CANDS if (f := CACHE / "bench" / f"{m}.json").exists()}
    OUT_JSON.write_text(json.dumps({"rows": rows, "bench": bench, "videos": VIDEOS, "cands": {k: [str(v[0]), sorted(v[1]), v[2], v[3]] for k, v in CANDS.items()}},
                                   indent=1, default=str))
    P("wrote", OUT_JSON, len(rows))
    md = []
    md.append("# Firearm detector survey (VitaSense weapon scenario)\n")
    md.append(f"Generated by `scripts/eval_weapon_models.py report`; detections cached at conf>=0.05; device {DEV}.\n")
    md.append("Cell format `hit/frames` = sampled frames inside the true-action window with a firearm-class box on the shooter/hand "
              "(ROI for cctv_gun_*, person-overlap for the others), `s`=static false boxes (IoU>0.7 chain >=1.5 s), `o`=other moving boxes outside the hand.\n")
    for mode in ("full", "tiled", "person"):
        md.append(f"\n## Mode `{mode}` at the dev-picked threshold (picked WITHOUT cctv_gun_1/2: max other-positive recall, <= {a.max_fa} FA negative video)\n")
        md.append("| model | conf | cctv_gun_1 | cctv_gun_2 | other pos clips hit | film clips hit | neg FA videos | neg moving/static boxes |")
        md.append("|---|---|---|---|---|---|---|---|")
        for r in rows:
            if r["mode"] != mode:
                continue
            sm = r["per_conf"][r["picked_conf"]]
            c1 = sm["cctv"].get("cctv_gun_1"); c2 = sm["cctv"].get("cctv_gun_2")
            f = lambda x: "-" if x is None else f"{x[0]}/{x[1]} s{x[2]} o{x[3]}"
            pos5 = [n for n in sm["pos_other"] if not n.startswith("film_")]
            filmn = [n for n in sm["pos_other"] if n.startswith("film_")]
            md.append(f"| {r['model']} | {r['picked_conf']} | {f(c1)} | {f(c2)} | {sum(1 for n in pos5 if sm['pos_other'][n][0] > 0)}/{len(pos5)} | "
                      f"{sum(1 for n in filmn if sm['pos_other'][n][0] > 0)}/{len(filmn)} | "
                      f"{(str(sm['neg_fa_videos']) + '/' + str(sm['n_neg'])) if r['has_neg'] else 'n/a'} | "
                      f"{(str(sm['neg_moving']) + '/' + str(sm['neg_static'])) if r['has_neg'] else 'n/a'} |")
    if bench:
        md.append("\n## Speed / memory (this M1 8 GB, MPS, median of 6)\n")
        md.append("| model | weights MB | ms/tile (384->imgsz) | tile fps | 9-tile frame fps | full 1280 ms | person-crop ms | peak RSS MB |")
        md.append("|---|---|---|---|---|---|---|---|")
        for m, b in bench.items():
            md.append(f"| {m} | {b['weights_mb']} | {b['ms_per_tile']} | {b['tile_fps']} | {b['tiled_frame_fps']} | {b['full1280_ms']} | {b['crop_ms']} | {b['peak_rss_mb']} |")
    OUT_MD.write_text("\n".join(md) + "\n")
    P("wrote", OUT_MD)


def cmd_viz(a):
    import cv2
    v = BYNAME[a.video]
    d = load_dets(a.model, a.mode, a.video)
    out = SCRATCH / "viz"; out.mkdir(exist_ok=True, parents=True)
    cap = cv2.VideoCapture(str(ROOT / v["path"])); nat = cap.get(cv2.CAP_PROP_FPS)
    sel = [x for x in d["frames"] if x[0] >= a.t0][::a.every][:a.n]
    ims = []
    for t, ds in sel:
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * nat)); ok, f = cap.read()
        if v["roi"]:
            cv2.rectangle(f, tuple(map(int, v["roi"][:2])), tuple(map(int, v["roi"][2:])), (0, 255, 255), 1)
        for x in ds:
            if x[4] >= a.conf:
                cv2.rectangle(f, (int(x[0]), int(x[1])), (int(x[2]), int(x[3])), (0, 0, 255), 2)
                cv2.putText(f, f"{x[4]:.2f}", (int(x[0]), int(x[1]) - 4), 0, 0.6, (0, 0, 255), 2)
        cv2.putText(f, f"{a.model}/{a.mode} t={t}", (10, 30), 0, 0.9, (0, 255, 0), 2)
        if a.crop:
            x0, y0, x1, y1 = a.crop; f = cv2.resize(f[y0:y1, x0:x1], None, fx=a.zoom, fy=a.zoom)
        ims.append(f)
    import numpy as np
    cols = a.cols
    while len(ims) % cols:
        ims.append(ims[0] * 0)
    img = np.vstack([np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)])
    p = out / f"{a.model}_{a.mode}_{a.video}.png"
    cv2.imwrite(str(p), img); print(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--model", default="all"); r.add_argument("--set", default="pos")
    r.add_argument("--mode", default="full,tiled,person"); r.add_argument("--refresh", action="store_true")
    q = sp.add_parser("report"); q.add_argument("--max-fa", type=int, default=1)
    b = sp.add_parser("bench"); b.add_argument("--model", required=True)
    z = sp.add_parser("viz"); z.add_argument("--model"); z.add_argument("--mode"); z.add_argument("--video")
    z.add_argument("--conf", type=float, default=0.2); z.add_argument("--t0", type=float, default=0); z.add_argument("--every", type=int, default=5)
    z.add_argument("--n", type=int, default=4); z.add_argument("--cols", type=int, default=2); z.add_argument("--zoom", type=float, default=2.0)
    z.add_argument("--crop", type=int, nargs=4)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "viz": cmd_viz, "bench": cmd_bench}[a.cmd](a)
