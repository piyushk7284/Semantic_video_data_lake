"""Plate-ish text OCR. Uses Apple Vision (pyobjc-framework-Vision) when importable; easyocr as a
fallback if installed; otherwise reports unavailable. No plate *detector* is included, so callers
should pass a vehicle crop (ideally the lower half)."""
from __future__ import annotations

import re

import cv2
import numpy as np

PLATE_RE = re.compile(r"^[A-Z0-9][A-Z0-9 \-]{3,10}[A-Z0-9]$")


def backend() -> str:
    try:
        import Vision  # noqa: F401
        return "apple_vision"
    except Exception:
        pass
    try:
        import easyocr  # noqa: F401
        return "easyocr"
    except Exception:
        return "none"


def _vision_read(bgr: np.ndarray) -> list[tuple[str, float]]:
    import Vision
    import Quartz
    from Foundation import NSData
    ok, buf = cv2.imencode(".png", bgr)
    data = NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(False)
    handler.performRequests_error_([req], None)
    out = []
    for obs in req.results() or []:
        cand = obs.topCandidates_(1)
        if cand:
            out.append((str(cand[0].string()), float(cand[0].confidence())))
    return out


def read_text(bgr: np.ndarray) -> list[tuple[str, float]]:
    b = backend()
    if b == "apple_vision":
        return _vision_read(bgr)
    if b == "easyocr":
        import easyocr
        r = easyocr.Reader(["en"], gpu=False, verbose=False).readtext(bgr)
        return [(t, float(c)) for _, t, c in r]
    return []


def read_plates(vehicle_bgr: np.ndarray, min_conf: float = 0.5) -> list[tuple[str, float]]:
    """OCR a vehicle crop, upscale small crops, return plate-shaped strings (letters+digits)."""
    h, w = vehicle_bgr.shape[:2]
    crop = vehicle_bgr[int(h * 0.45):, :]
    if crop.shape[1] < 400:
        s = 400 / max(1, crop.shape[1])
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    out = []
    for txt, conf in read_text(crop):
        t = re.sub(r"[^A-Za-z0-9 \-]", "", txt).upper().strip()
        if conf >= min_conf and PLATE_RE.match(t) and re.search(r"\d", t) and re.search(r"[A-Z]", t):
            out.append((t, conf))
    return out
