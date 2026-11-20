"""Shared helpers for the face-identity evals (LFW pairs/tracks, CCTV-like degradation, calibration)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LFW = ROOT / "eval_data" / "lfw" / "lfw_home"
CACHE = ROOT / "eval_data" / "lfw" / "cache"


def lfw_img(name: str, i: int) -> str:
    return str(LFW / "lfw_funneled" / name / f"{name}_{i:04d}.jpg")


def lfw_pairs():
    """-> list of (path_a, path_b, same, fold) for the 6000 standard LFW pairs (10 folds x 300+300)."""
    L = (LFW / "pairs.txt").read_text().strip().split("\n")[1:]
    out = []
    for f in range(10):
        blk = L[f * 600:(f + 1) * 600]
        for k, l in enumerate(blk):
            p = l.split("\t")
            if k < 300:
                out.append((lfw_img(p[0], int(p[1])), lfw_img(p[0], int(p[2])), 1, f))
            else:
                out.append((lfw_img(p[0], int(p[1])), lfw_img(p[2], int(p[3])), 0, f))
    return out


def lfw_identities(min_imgs: int = 6) -> dict:
    d = {}
    for p in sorted((LFW / "lfw_funneled").iterdir()):
        if p.is_dir():
            fs = sorted(str(x) for x in p.glob("*.jpg"))
            if len(fs) >= min_imgs:
                d[p.name] = fs
    return d


def degrade(img: np.ndarray, face_w: float, target_px: float, seed: int = 0) -> np.ndarray:
    """CCTV-like: shrink so the face is `target_px` wide, blur + noise + JPEG, then cubic-upsample back (what the rule does
    to small head crops before detection). target_px<=0 -> unchanged."""
    if target_px <= 0 or face_w <= 0:
        return img
    rng = np.random.default_rng(seed)
    s = min(1.0, target_px / face_w)
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 0.6 if target_px >= 40 else 0.8)
    small = np.clip(small.astype(np.float32) + rng.normal(0, 3.0, small.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 40 if target_px < 40 else 55])
    small = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def embed_image(eng, img: np.ndarray, min_score: float = 0.5):
    """(embedding, face_px, det_score) of the largest face, or None."""
    fs = [f for f in eng.detect(img) if f.score >= min_score]
    if not fs:
        return None
    f = max(fs, key=lambda f: f.box[2] * f.box[3])
    return eng.embed(img, f), float(f.box[2]), float(f.score)


def metrics(scores, same):
    """ROC AUC, EER, TAR@FAR."""
    s = np.asarray(scores, float); y = np.asarray(same, int)
    pos, neg = s[y == 1], s[y == 0]
    from sklearn.metrics import roc_curve, roc_auc_score
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    out = dict(auc=float(roc_auc_score(y, s)), eer=float((fpr[i] + fnr[i]) / 2), eer_thr=float(thr[i]),
               n_pos=int(len(pos)), n_neg=int(len(neg)))
    for far in (1e-2, 1e-3):
        j = np.where(fpr <= far)[0]
        out[f"tar@far{far:g}"] = float(tpr[j[-1]]) if len(j) else 0.0
        out[f"thr@far{far:g}"] = float(thr[j[-1]]) if len(j) else 1.0
    return out
