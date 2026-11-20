"""Face detection + embedding + body-appearance descriptor for the known-person / stranger pipeline.

Default models (both run through OpenCV's `cv2.FaceDetectorYN` / `cv2.FaceRecognizerSF`, no new dependency):
  * YuNet  face_detection_yunet_2023mar.onnx    MIT licence       (opencv_zoo)
  * SFace  face_recognition_sface_2021dec.onnx  Apache-2.0 code   (opencv_zoo); 128-d embedding.
    NOTE: SFace was trained on a web-scraped face set (MS1M-family); the code licence is permissive but the
    training-data provenance is a legal question to settle before shipping a commercial product.
Pluggable: `get_engine()` honours env VITASENSE_FACE_MODEL (`sface` default | `insightface`). The InsightFace adapter is
optional and lazily imported; InsightFace pretrained weights (buffalo_*) are NON-COMMERCIAL research-only, so it is
never the default and is not installed here.

Biometric data: this module never writes anything; storage is `lake/gallery.py` (local only).
Models are downloaded by `scripts/setup_models.py`-style helper `ensure_models()` into ./models/.
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
MODELS = Path(os.environ.get("VITASENSE_MODELS_DIR", _ROOT / "models"))
YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"
_URLS = {
    YUNET: "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET,
    SFACE: "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/" + SFACE,
}
_MIN_BYTES = {YUNET: 100_000, SFACE: 30_000_000}


def ensure_models() -> None:
    """Download the two ONNX files if missing (idempotent; ~39 MB total)."""
    MODELS.mkdir(parents=True, exist_ok=True)
    for name, url in _URLS.items():
        p = MODELS / name
        if p.exists() and p.stat().st_size >= _MIN_BYTES[name]:
            continue
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        if tmp.stat().st_size < _MIN_BYTES[name]:
            tmp.unlink()
            raise RuntimeError(f"download of {name} looks truncated")
        tmp.replace(p)


@dataclass
class Face:
    box: tuple[float, float, float, float]   # x, y, w, h in pixels of the image given to detect()
    score: float
    lm: np.ndarray                            # 5x2 landmarks: right eye, left eye, nose, right mouth, left mouth
    raw: np.ndarray = field(repr=False, default=None)   # YuNet row (for SFace.alignCrop)

    @property
    def width(self) -> float:
        return float(self.box[2])


def yaw_ratio(f: Face) -> float:
    """~0 frontal, ->1 profile: nose offset from the eye midpoint relative to the inter-ocular distance."""
    re, le, nose = f.lm[0], f.lm[1], f.lm[2]
    iod = max(1e-6, float(np.linalg.norm(le - re)))
    return float(abs(nose[0] - (re[0] + le[0]) / 2) / iod)


def sharpness(img: np.ndarray, f: Face) -> float:
    """Laplacian variance of the face region resized to 64 px (scale-normalised so small faces are comparable)."""
    x, y, w, h = [int(round(v)) for v in f.box]
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


class FaceEngine:
    """YuNet detector + SFace embedder. Thread-unsafe (one instance per thread); ~40 MB resident."""
    name = "sface"
    dim = 128
    # cosine similarity: opencv_zoo suggests 0.363 for same-identity; we calibrate on our own footage (docs/KNOWN_PEOPLE.md)
    default_match = 0.363

    def __init__(self, det_score: float = 0.6, nms: float = 0.3):
        ensure_models()
        self._det = cv2.FaceDetectorYN.create(str(MODELS / YUNET), "", (320, 320), det_score, nms, 200)
        self._rec = cv2.FaceRecognizerSF.create(str(MODELS / SFACE), "")

    def detect(self, img: np.ndarray, max_side: int = 960) -> list[Face]:
        """Faces in `img` (BGR). Large images are downscaled for detection; boxes returned in `img` pixels."""
        H, W = img.shape[:2]
        s = min(1.0, max_side / max(H, W))
        work = cv2.resize(img, (int(W * s), int(H * s))) if s < 1 else img
        self._det.setInputSize((work.shape[1], work.shape[0]))
        _, rows = self._det.detect(work)
        out = []
        for r in (rows if rows is not None else []):
            r = r.copy()
            r[:14] /= s
            out.append(Face(box=tuple(float(v) for v in r[:4]), score=float(r[14]), lm=r[4:14].reshape(5, 2), raw=r))
        return out

    def embed(self, img: np.ndarray, f: Face) -> np.ndarray:
        """L2-normalised 128-d embedding of the aligned face."""
        al = self._rec.alignCrop(img, f.raw.astype(np.float32))
        e = self._rec.feature(al).reshape(-1).astype(np.float32)
        return e / (np.linalg.norm(e) + 1e-9)


class _InsightAdapter(FaceEngine):  # pragma: no cover - optional, not installed here
    """InsightFace (buffalo_s/sc) adapter. WEIGHTS ARE NON-COMMERCIAL RESEARCH ONLY: do not ship in a product."""
    name, dim, default_match = "insightface", 512, 0.30

    def __init__(self, **_):
        from insightface.app import FaceAnalysis
        self._app = FaceAnalysis(name=os.environ.get("VITASENSE_INSIGHT_PACK", "buffalo_s"),
                                 providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
        self._app.prepare(ctx_id=-1, det_size=(640, 640))

    def detect(self, img, max_side=960):
        out = []
        for f in self._app.get(img):
            x1, y1, x2, y2 = f.bbox
            out.append(Face(box=(x1, y1, x2 - x1, y2 - y1), score=float(f.det_score), lm=np.asarray(f.kps, np.float32), raw=f))
        return out

    def embed(self, img, f):
        e = np.asarray(f.raw.normed_embedding, np.float32)
        return e / (np.linalg.norm(e) + 1e-9)


class _ArcFaceEngine(FaceEngine):
    """YuNet detector + InsightFace `w600k_r50` (ArcFace, ResNet-50, WebFace600K) 512-d embedding through onnxruntime.
    Much stronger than SFace (same-person cosines ~0.4-0.8, different people ~-0.1-0.2). Weights: models/w600k_r50.onnx
    (from the InsightFace buffalo_l pack; research licence, fine for this non-commercial project)."""
    name, dim, default_match = "arcface", 512, 0.35
    _TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)

    def __init__(self, det_score: float = 0.6, nms: float = 0.3):
        import onnxruntime as ort
        p = MODELS / "w600k_r50.onnx"
        if not p.exists():
            raise RuntimeError(f"{p} missing: download buffalo_l.zip from the InsightFace v0.7 release and copy w600k_r50.onnx there")
        ensure_models()
        self._det = cv2.FaceDetectorYN.create(str(MODELS / YUNET), "", (320, 320), det_score, nms, 200)
        self._sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        self._in = self._sess.get_inputs()[0].name

    def embed(self, img: np.ndarray, f: Face) -> np.ndarray:
        # YuNet landmarks are (image-left eye, image-right eye, nose, image-left mouth, image-right mouth) = the ArcFace template order
        M, _ = cv2.estimateAffinePartial2D(np.asarray(f.lm, np.float32), self._TEMPLATE, method=cv2.LMEDS)
        if M is None:
            M = cv2.getAffineTransform(np.asarray(f.lm[:3], np.float32), self._TEMPLATE[:3])
        al = cv2.warpAffine(img, M, (112, 112), borderValue=0)
        blob = (cv2.cvtColor(al, cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5
        e = self._sess.run(None, {self._in: blob.transpose(2, 0, 1)[None]})[0].reshape(-1).astype(np.float32)
        return e / (np.linalg.norm(e) + 1e-9)


_ENGINE: dict = {}
_CALIB: dict | None = None


def _calib() -> dict:
    global _CALIB
    if _CALIB is None:
        import json
        try:
            _CALIB = json.loads((Path(__file__).with_name("face_calib.json")).read_text())
        except (OSError, ValueError):
            _CALIB = {}
    return _CALIB


def match_probability(stat: float, face_px: float = 64.0, kind: str | None = None) -> float:
    """Calibrated P(same enrolled person | track similarity `stat`, median face width in px).

    Raw cosine is not a confidence: for ArcFace a true match typically scores 0.4-0.7 and an impostor -0.1-0.2, so even a
    certain match "looks like" 0.5. This maps the track statistic (mean of the 3 best per-frame similarities) to a
    probability with a logistic fit on held-out LFW identities under CCTV-like degradation (scripts/eval_face_identity.py
    -> face_calib.json; 50 % identity prior). Falls back to a generic sigmoid when no fit exists for the engine."""
    c = _calib().get(kind or default_kind())
    if not c:
        return float(np.clip(1 / (1 + np.exp(-12.0 * (stat - 0.30))), 0.01, 0.99))
    z = c["w_cos"] * stat + c.get("w_logpx", 0.0) * float(np.log(max(face_px, 8.0) / c.get("px_ref", 64.0))) + c["b"]
    return float(np.clip(1 / (1 + np.exp(-z)), 0.01, 0.99))          # never claim certainty from one photo


def default_kind() -> str:
    """VITASENSE_FACE_MODEL, else arcface when its weights are present, else sface."""
    return os.environ.get("VITASENSE_FACE_MODEL") or ("arcface" if (MODELS / "w600k_r50.onnx").exists() else "sface")


def get_engine(kind: str | None = None) -> FaceEngine:
    kind = kind or default_kind()
    if kind not in _ENGINE:
        _ENGINE[kind] = (_InsightAdapter() if kind == "insightface" else _ArcFaceEngine() if kind == "arcface" else FaceEngine())
    return _ENGINE[kind]


def free() -> None:
    _ENGINE.clear()


# ───────────────────────── body / appearance tier ─────────────────────────
def body_descriptor(person_bgr: np.ndarray) -> np.ndarray | None:
    """Weak appearance descriptor of a person crop: HSV histograms of the torso and legs bands (centre 60% of width
    to drop background). Cheap, dependency-free, ILLUMINATION- and CLOTHING-dependent: supporting evidence only.
    Pluggable: replace by an OSNet / CLIP embedding with the same (vector in, cosine out) contract."""
    h, w = person_bgr.shape[:2]
    if h < 40 or w < 16:
        return None
    x0, x1 = int(w * 0.2), int(w * 0.8)
    feats = []
    for a, b in ((0.18, 0.55), (0.55, 0.95)):          # torso, legs
        band = person_bgr[int(h * a):int(h * b), x0:x1]
        if band.size == 0:
            return None
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).reshape(-1)
        feats.append(hist / (hist.sum() + 1e-9))
    v = np.concatenate(feats).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def body_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))
