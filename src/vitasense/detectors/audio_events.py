"""Audio event candidates (infant cry, glass break) from a video's audio track.

Primary path: `AudioTagger` = EfficientAT mn10_as (MobileNetV3, AudioSet mAP .471, MIT, 24 MB ONNX,
onnxruntime CPU, ~15 ms/window) -> sliding windows -> per-class smoothed score -> merged events.
The old librosa DSP heuristics are kept as `*_events_dsp` fallbacks (model file missing).

All functions return [] when the clip has no audio track. Candidate generators only; the VLM
cannot hear, so verification for these is a visual sanity check at most.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

_SR = 16000


def load_audio(video_path: str):
    """Return (mono float32 array, sr) or (None, sr) when no audio."""
    from vitasense.detectors.gunshot_detector import _ffmpeg_extract_audio
    import librosa
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "a.wav")
        if not _ffmpeg_extract_audio(str(video_path), wav, _SR):
            return None, _SR
        y, sr = librosa.load(wav, sr=_SR, mono=True)
    return (y if len(y) > _SR else None), sr


def _runs(mask: np.ndarray, hop_s: float, min_len_s: float, max_gap_s: float = 0.3):
    out, start, last = [], None, None
    for i, m in enumerate(mask):
        t = i * hop_s
        if m:
            if start is None:
                start = t
            last = t
        elif start is not None and t - last > max_gap_s:
            if last - start + hop_s >= min_len_s:
                out.append((start, last + hop_s))
            start = None
    if start is not None and last - start + hop_s >= min_len_s:
        out.append((start, last + hop_s))
    return out



# ───────────────────────── trained tagger (EfficientAT mn10_as, ONNX) ─────────────────────────
MODEL_PATH = os.environ.get("VITASENSE_AUDIO_MODEL", os.path.join(os.path.dirname(__file__), "..", "..", "..", "models", "mn10_as.onnx"))
LABELS_PATH = os.path.join(os.path.dirname(MODEL_PATH), "audioset_labels.csv")
MODEL_URL = "https://huggingface.co/minhducjp/webdonhac-models/resolve/main/mn10_as.onnx"
_MODEL_SR = 32000
_MODEL_LEN = 160000          # fixed 10 s input
WIN_S, HOP_S = 2.0, 0.5

# AudioSet indices. Class score = max over its indices (after the per-class weights).
CLASSES = {
    "cry": {"idx": {23: 1.0, 22: 1.0}, "thr": 0.20, "min_len": 0.5},          # Baby cry/infant cry; Crying/sobbing
    "glass": {"idx": {443: 1.0, 441: 1.0, 470: 0.8}, "thr": 0.20, "min_len": 0.5},      # Shatter; Glass
}


def tagger_available() -> bool:
    return os.path.exists(MODEL_PATH)


class AudioTagger:
    _inst = None

    def __init__(self, path: str = MODEL_PATH):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    @classmethod
    def get(cls) -> "AudioTagger":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def probs(self, segs: np.ndarray) -> np.ndarray:
        """segs [N, <=160000] at 32 kHz -> [N, 527]. Short segments are tiled to 10 s."""
        out = []
        for i in range(0, len(segs), 8):
            batch = []
            for s in segs[i:i + 8]:
                s = np.asarray(s, np.float32)
                batch.append(np.tile(s, int(np.ceil(_MODEL_LEN / max(1, len(s)))))[:_MODEL_LEN])
            out.append(np.asarray(self.sess.run(None, {self.inp: np.stack(batch)})[0]).reshape(-1, 527))
        return np.concatenate(out) if out else np.zeros((0, 527), np.float32)


def _resample(y: np.ndarray, sr: int, to: int) -> np.ndarray:
    if sr == to:
        return y.astype(np.float32)
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(sr, to)
    return resample_poly(y, to // g, sr // g).astype(np.float32)


def class_scores(P: np.ndarray, classes: dict | None = None) -> dict:
    classes = classes or CLASSES
    return {c: np.max(np.stack([P[:, i] * wt for i, wt in cfg["idx"].items()], 0), axis=0) for c, cfg in classes.items()}


def window_scores(y: np.ndarray, sr: int = _SR, win_s: float = WIN_S, hop_s: float = HOP_S):
    """Sliding-window class scores. Returns (centres [N], {cls: [N]}). Short clips -> one window."""
    centres, P = window_probs(y, sr, win_s, hop_s)
    return centres, class_scores(P)


def window_probs(y: np.ndarray, sr: int = _SR, win_s: float = WIN_S, hop_s: float = HOP_S):
    """Sliding-window AudioSet probabilities: (centres [N], P [N,527])."""
    y32 = _resample(y, sr, _MODEL_SR)
    w, h = int(win_s * _MODEL_SR), int(hop_s * _MODEL_SR)
    if len(y32) <= w:
        starts = [0]
    else:
        starts = list(range(0, len(y32) - w + 1, h))
        if starts[-1] + w < len(y32):
            starts.append(len(y32) - w)
    segs = [y32[s:s + w] for s in starts]
    P = AudioTagger.get().probs(segs)
    centres = np.array([(s + min(w, len(y32) - s) / 2) / _MODEL_SR for s in starts])
    return centres, P


def events_from_scores(centres, score, thr, min_len_s, win_s=WIN_S, hop_s=HOP_S, max_gap_s=1.0, dur=None):
    """Threshold -> merge runs (gap <= max_gap_s) -> [start,end,conf].

    A window of length win_s centred at c claims only its centre hop_s wide span (localisation),
    so the event extent is [first_centre - hop/2, last_centre + hop/2], clipped to the clip."""
    ev, cur = [], None
    for t, s in zip(centres, score):
        if s >= thr:
            if cur is not None and t - cur["last"] <= max_gap_s + hop_s:
                cur["last"] = t
                cur["scores"].append(float(s))
            else:
                if cur is not None:
                    ev.append(cur)
                cur = {"first": t, "last": t, "scores": [float(s)]}
    if cur is not None:
        ev.append(cur)
    out = []
    for c in ev:
        a, b = max(0.0, c["first"] - hop_s / 2), c["last"] + hop_s / 2
        if dur is not None:
            b = min(b, dur)
        if b - a + 1e-6 >= min_len_s:
            out.append({"start": round(a, 2), "end": round(b, 2), "conf": round(max(c["scores"]), 3),
                        "mean_conf": round(float(np.mean(c["scores"])), 3)})
    return out


def tag_events(y: np.ndarray, sr: int = _SR, thresholds: dict | None = None) -> dict:
    """{'cry': [{start,end,conf}], 'glass': [...]} using the trained tagger."""
    centres, sc = window_scores(y, sr)
    dur = len(y) / sr
    res = {}
    for c, cfg in CLASSES.items():
        thr = (thresholds or {}).get(c, cfg["thr"])
        res[c] = events_from_scores(centres, sc[c], thr, cfg["min_len"], dur=dur)
    return res


def compute_events(y: np.ndarray, sr: int = _SR) -> dict:
    """Entry point used by candidates.compute_audio_events: trained tagger, DSP fallback."""
    if tagger_available():
        try:
            return tag_events(y, sr)
        except Exception:
            pass
    return dict(cry=cry_events(y, sr), glass=[dict(start=max(0, e["t"] - 0.5), end=e["t"] + 1.0, conf=0.3, centroid=e["centroid"])
                                              for e in glass_break_events(y, sr)])


def cry_events(y: np.ndarray, sr: int = _SR, min_len_s: float = 1.0) -> list[dict]:
    """Voiced, loud, high-pitched (f0 ~ 350-700 Hz) sustained segments -> crude infant-cry proxy."""
    import librosa
    hop = 512
    f0 = librosa.yin(y, fmin=250, fmax=800, sr=sr, frame_length=2048, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0][: len(f0)]
    thr = max(0.02, float(np.percentile(rms, 75)))
    mask = (f0[: len(rms)] > 350) & (f0[: len(rms)] < 700) & (rms > thr)
    hop_s = hop / sr
    return [{"start": a, "end": b, "f0": float(np.median(f0[int(a / hop_s): int(b / hop_s) + 1]))}
            for a, b in _runs(mask, hop_s, min_len_s)]


def glass_break_events(y: np.ndarray, sr: int = _SR) -> list[dict]:
    """Loud broadband transient with high spectral centroid (>3 kHz), then high-frequency decay."""
    import librosa
    hop = 256
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))
    cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    flat = librosa.feature.spectral_flatness(S=S)[0]
    rms = librosa.feature.rms(S=S, frame_length=1024)[0]
    base = np.median(rms) + 1e-6
    hop_s = hop / sr
    ev, last = [], -9.0
    for i in range(1, len(rms)):
        t = i * hop_s
        if rms[i] > 6 * base and rms[i] > 1.5 * rms[i - 1] and cent[i] > 3000 and flat[i] > 0.05 and t - last > 1.0:
            ev.append({"t": float(t), "centroid": float(cent[i]), "rms_ratio": float(rms[i] / base)})
            last = t
    return ev
