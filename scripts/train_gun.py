#!/usr/bin/env python
"""Fine-tune a YOLO firearm detector on eval_data/gun_train (scripts/prep_gun_train.py).
    scripts/heavy.sh env PYTHONPATH=src .venv/bin/python scripts/train_gun.py --base yolo11s.pt --name gun_s --imgsz 960 --epochs 12"""
import argparse, os
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")
ap = argparse.ArgumentParser()
ap.add_argument("--base", default="yolo11s.pt"); ap.add_argument("--name", default="gun_s"); ap.add_argument("--imgsz", type=int, default=960)
ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--data", default="eval_data/gun_train/gun.yaml")
a = ap.parse_args()
from ultralytics import YOLO
m = YOLO(a.base)
m.train(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device="mps", workers=2, project="runs/gun", name=a.name, exist_ok=True,
        patience=5, cos_lr=True, close_mosaic=3, scale=0.6, degrees=0, fliplr=0.5, hsv_v=0.4, mosaic=1.0, plots=False, amp=False, verbose=True)
