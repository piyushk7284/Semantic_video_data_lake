"""Mandatory lightweight alert verifier (replaces the former VLM stage). No general reasoning model, no MLX.

Cascade, cheapest first. EVERY alert must pass it; there is no rules-only path:
  1. persistence      candidate must be seen long enough / often enough (cal: min_duration, min_hits)
  2. evidence         up to K frames (crops around the candidate box) are extracted, saved as alert evidence and
                      embedded with the CLIP model the lake already uses (embeddings are cached on disk)
  3. specialist       where a specialist detector produced the candidate (weapon/fire/audio...) its own confidence
                      must reach cal['specialist_min'] (agreement between the rule and the detector)
  4. image-text check per scenario a positive prompt set and a HARD-NEGATIVE prompt set; score = probability mass on
                      the positive prompts after a softmax over both sets, averaged over the evidence crops
  5. few-shot probe   optional logistic regression on the same embeddings (verifier_probes.json) used instead of the
                      zero-shot score for scenarios where cal['mode'] == 'probe'
Thresholds live in verifier_cal.json (per scenario, calibrated by scripts/eval_verifier.py).

Env: VITASENSE_CLIP_MODEL (alias VERIFIER_MODEL) = open_clip model name (default ViT-B-32),
     VITASENSE_CLIP_PRETRAINED (alias VERIFIER_PRETRAINED) default 'openai'.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import numpy as np

from .schema import Candidate, Verification

HERE = Path(__file__).resolve().parent
CAL_PATH = HERE / "verifier_cal.json"
PROBE_PATH = HERE / "verifier_probes.json"
from vitasense import tuning as _tuning

_T = _tuning.section("verifier")      # thresholds: vitasense/tuning.json
DEFAULT_THRESHOLD = _T["default_threshold"]
TOP_K = _T["top_k"]   # evidence frames per candidate
CROP_PAD = _T["crop_pad"]
FULL_FRAME = frozenset({11, 12, 13, 14, 15, 38, 45, 36, 34, 35, 39, 40, 30, 53, 4, 20, 21, 22, 23})   # whole-scene cues: no crop
SPECIALIST_ONLY = frozenset({3, 9, 37, 52})            # identity resolver / audio tagger own the evidence (no visual cue to check)


def model_name() -> tuple[str, str]:
    name = os.environ.get("VITASENSE_CLIP_MODEL") or os.environ.get("VERIFIER_MODEL") or "ViT-B-32"
    pre = os.environ.get("VITASENSE_CLIP_PRETRAINED") or os.environ.get("VERIFIER_PRETRAINED") or "openai"
    return name, pre


# ───────────────────────── prompts (positive / hard-negative) ─────────────────────────
_P = "a photo of "
PROMPTS: dict[int, dict] = {
    4: dict(pos=["an open door", "an open window", "a door that is ajar"], neg=["a closed door", "a closed window", "a plain wall", "a person standing"]),
    5: dict(pos=["a parcel box left at a front door", "a delivery package on the ground"], neg=["an empty doorstep", "a person walking", "a plain floor"]),
    6: dict(pos=["a person lying on the floor after a fall", "a person who has fallen down and is lying on the ground", "a person collapsed on the floor"],
            neg=["a person lying on a bed", "a person lying on a sofa", "a person sleeping in bed", "a person standing", "a person walking",
                 "a person sitting on a chair", "a person bending over or crouching", "an empty room"]),
    11: dict(pos=["a fire with visible flames", "thick smoke rising from a fire", "a burning room"],
             neg=["a normal room with bright lights", "a kitchen with steam", "a bright lamp", "an empty room", "a sunset sky"]),
    13: dict(pos=["a stove burner with open flame under a pot", "a cooking pot boiling on a gas stove"], neg=["a clean kitchen counter", "a switched-off stove", "a person cooking"]),
    14: dict(pos=["an electrical spark or short-circuit flash", "an arc flash from electrical equipment"],
             neg=["a bright lamp", "camera glare", "a normal room", "a person standing", "a smooth wall"]),
    15: dict(pos=["smoke coming out of an appliance", "an overheating device smoking"], neg=["a normal appliance", "a kitchen with steam", "an empty room"]),
    16: dict(pos=["a small child alone at a balcony railing", "a toddler near an open window"], neg=["an adult at a balcony", "an empty balcony", "a person indoors"]),
    17: dict(pos=["two dogs fighting", "a dog being attacked by another dog", "an injured or distressed dog"],
             neg=["dogs playing happily", "a dog resting calmly", "an empty yard", "a dog walking"]),
    18: dict(pos=["a person wandering in a dark house at night", "a person walking around in a dark room at night"], neg=["an empty dark room", "a bright daytime scene", "a person sleeping in a bed"]),
    19: dict(pos=["an intruder in a dark house at night", "a prowler sneaking in the dark", "a person trespassing at night"],
             neg=["an empty dark room", "a bright daytime scene with people", "a family at home", "a parked car at night"]),
    26: dict(pos=["a person climbing over a fence", "a trespasser inside a restricted area", "a person entering a restricted zone"],
             neg=["an empty yard", "a person walking on a public street", "a person at a bus stop", "an empty fence"]),
    27: dict(pos=["a person holding a gun", "a person pointing a firearm", "a person holding a knife"],
             neg=["a person holding a phone", "a person holding a tool", "a person holding a bag", "a person with empty hands", "a person holding an umbrella", "a person holding a camera"]),
    28: dict(pos=["a person loitering in the same spot", "a person standing still waiting around outdoors"],
             neg=["a person walking", "a person sitting at a desk working", "people queueing in a line", "a person running", "an empty street"]),
    29: dict(pos=["an unattended bag left on the floor", "an abandoned backpack with nobody nearby"], neg=["a person carrying a bag", "an empty floor", "a person sitting with luggage"]),
    51: dict(pos=["a person holding a phone to their ear", "a person talking on a mobile phone", "a person looking down at a phone in their hand", "a person texting on a smartphone"],
             neg=["a person driving with both hands on the steering wheel", "a person drinking from a bottle", "a person scratching their head", "a person looking at the road", "a person adjusting the car radio", "a person with a hand on their face"]),
    30: dict(pos=["people fighting", "a person attacking another person", "a street brawl", "two people punching and wrestling"],
             neg=["people walking", "people talking", "people standing in a group", "an empty street", "two people hugging or shaking hands",
                  "a person handing something to another person", "people dancing or playing sports", "a shopper browsing in a store", "a crowd of people walking"]),
    53: dict(pos=["a person punching or kicking another person", "a person pushing or shoving another person", "a person attacking someone on the ground"],
             neg=["people walking", "people talking", "two people hugging or shaking hands", "people dancing or playing sports", "a shopper browsing in a store", "an empty street"]),
    54: dict(pos=["a person smashing a window", "a person kicking or hitting a parked car", "a person spray painting graffiti on a wall", "a person breaking into a car"],
             neg=["a person walking past a parked car", "a person getting into their own car", "a person washing a car", "an empty parked car", "people standing on a street", "an empty street at night"]),
    31: dict(pos=["a close-up of a vehicle license plate"], neg=["a distant car", "a road", "an empty street"]),
    32: dict(pos=["a car driving fast on a road"], neg=["an empty road", "a parked car"]),
    33: dict(pos=["a car driving on a road"], neg=["an empty road", "a parked car"]),
    34: dict(pos=["parked cars in a parking lot", "cars parked in a row"], neg=["an empty parking lot", "people walking", "a road with moving traffic"]),
    35: dict(pos=["cars and trucks on a road", "a vehicle on a street"], neg=["an empty road", "pedestrians only", "a building"]),
    36: dict(pos=["a person firing a gun with a muzzle flash", "people reacting to gunfire"], neg=["a normal street scene", "a bright light", "a person walking"]),
    38: dict(pos=["an explosion with a fireball", "fireworks bursting in the sky", "a big blast with smoke"],
             neg=["a normal street scene", "a bright lamp", "a night scene with street lights", "a person walking", "an empty room"]),
    39: dict(pos=["a dense crowd of people packed closely", "a large crowd"], neg=["a few people walking", "an empty street", "a single person"]),
    40: dict(pos=["a protest with signs and banners", "a crowd marching with flags"], neg=["people walking", "an empty street", "a few people"]),
    41: dict(pos=["a worker without a helmet", "a worker not wearing a hard hat or safety vest"],
             neg=["a worker wearing a hard hat and a high-visibility vest", "a person in an office", "an empty site"]),
    42: dict(pos=["a pedestrian very close to a moving vehicle", "a worker near a forklift or truck"], neg=["a vehicle alone", "a person far from vehicles", "an empty road"]),
    43: dict(pos=["a person dangerously close to a forklift", "a worker next to a moving forklift"], neg=["a forklift alone", "a worker far from machinery", "an empty warehouse aisle"]),
    44: dict(pos=["a tired worker with head down", "a worker falling asleep at work"], neg=["a worker standing upright", "a worker walking"]),
}
for _a, _b in ((10, 6), (45, 11)):
    PROMPTS[_a] = PROMPTS[_b]


# ───────────────────────── calibration / probes ─────────────────────────
_CAL: dict | None = None
_PROBES: dict | None = None


def load_cal(reload: bool = False) -> dict[int, dict]:
    global _CAL
    if _CAL is None or reload:
        try:
            raw = json.loads(CAL_PATH.read_text()).get("scenarios", {})
        except (OSError, ValueError):
            raw = {}
        _CAL = {int(k): v for k, v in raw.items()}
    return _CAL


def load_probes(reload: bool = False) -> dict[int, dict]:
    global _PROBES
    if _PROBES is None or reload:
        try:
            raw = json.loads(PROBE_PATH.read_text()).get("probes", {})
        except (OSError, ValueError):
            raw = {}
        _PROBES = {int(k): v for k, v in raw.items()}
    return _PROBES


def save_json_atomic(path: Path, obj) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def fit_probe(sid: int, X: np.ndarray, y: np.ndarray, save: bool = True, C: float = 1.0) -> dict:
    """Few-shot logistic regression on L2-normalised image embeddings (+ stores weights in verifier_probes.json)."""
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, np.float32)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X, np.asarray(y))
    p = dict(w=[round(float(v), 5) for v in clf.coef_[0]], b=round(float(clf.intercept_[0]), 5), n=int(len(y)),
             n_pos=int(np.sum(y)), model="%s/%s" % model_name())
    if save:
        cur = {int(k): v for k, v in json.loads(PROBE_PATH.read_text()).get("probes", {}).items()} if PROBE_PATH.exists() else {}
        cur[int(sid)] = p
        save_json_atomic(PROBE_PATH, {"version": 1, "probes": {str(k): v for k, v in sorted(cur.items())}})
        load_probes(True)
    return p


def probe_score(sid: int, emb: np.ndarray) -> float | None:
    pr = load_probes().get(int(sid))
    if not pr or pr.get("model") != "%s/%s" % model_name():
        return None
    z = float(np.dot(np.asarray(pr["w"], np.float32), emb) + pr["b"])
    return 1.0 / (1.0 + np.exp(-z))


# ───────────────────────── CLIP (shared, lazy) ─────────────────────────
_LOCK = threading.Lock()
_M: dict = {}
_TEXT: dict = {}


def _device() -> str:
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _load():
    key = model_name()
    with _LOCK:
        if _M.get("key") != key:
            import open_clip
            import torch
            dev = _device()
            model, _, pre = open_clip.create_model_and_transforms(key[0], pretrained=key[1])
            model = model.eval().to(dev)
            _M.update(key=key, model=model, pre=pre, tok=open_clip.get_tokenizer(key[0]), dev=dev)
            _TEXT.clear()
    return _M


def unload() -> None:
    """Free the CLIP model (the verifier is the only user in a VLM-free pipeline)."""
    with _LOCK:
        _M.clear()
        _TEXT.clear()
    import gc
    gc.collect()


def embed_texts(texts: list[str]) -> np.ndarray:
    m = _load()
    import torch
    miss = [t for t in texts if t not in _TEXT]
    if miss:
        with torch.no_grad():
            e = m["model"].encode_text(m["tok"]([_P + t for t in miss]).to(m["dev"]))
            e = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
        for t, v in zip(miss, e):
            _TEXT[t] = v
    return np.stack([_TEXT[t] for t in texts])


def _embed_images(paths: list[str]) -> np.ndarray:
    m = _load()
    import torch
    from PIL import Image
    ims = []
    for p in paths:
        ims.append(m["pre"](Image.open(p).convert("RGB")))
    with torch.no_grad():
        e = m["model"].encode_image(torch.stack(ims).to(m["dev"]))
        return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()


def embed_pil(images: list) -> np.ndarray:
    """Embed in-memory PIL images (rules that score crops themselves, e.g. rules_driver)."""
    m = _load()
    import torch
    with torch.no_grad():
        e = m["model"].encode_image(torch.stack([m["pre"](im.convert("RGB")) for im in images]).to(m["dev"]))
        return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()


class EmbCache:
    """Image-embedding cache keyed by (model, file path, mtime, size); persisted as one npz per model."""

    def __init__(self, cache_dir: str | os.PathLike | None):
        self.dir = Path(cache_dir) if cache_dir else None
        self._v: dict[str, np.ndarray] = {}
        self._dirty = False
        self._loaded_for = None

    def _file(self) -> Path | None:
        if not self.dir:
            return None
        n, p = model_name()
        return self.dir / f"verifier_emb_{n}_{p}.npz".replace("/", "-")

    def _ensure(self):
        f = self._file()
        if f is not None and self._loaded_for != f:
            self._loaded_for = f
            try:
                z = np.load(f, allow_pickle=False)
                self._v.update(dict(zip(z["keys"].tolist(), z["vecs"])))
            except Exception:
                pass

    @staticmethod
    def key(path: str) -> str:
        st = os.stat(path)
        return hashlib.sha1(f"{path}|{st.st_mtime_ns}|{st.st_size}|{model_name()}".encode()).hexdigest()

    def get(self, paths: list[str]) -> np.ndarray:
        self._ensure()
        keys = [self.key(p) for p in paths]
        miss = [i for i, k in enumerate(keys) if k not in self._v]
        if miss:
            e = _embed_images([paths[i] for i in miss])
            for i, v in zip(miss, e):
                self._v[keys[i]] = v
            self._dirty = True
        return np.stack([self._v[k] for k in keys]) if keys else np.zeros((0, 1), np.float32)

    def flush(self):
        f = self._file()
        if not (self._dirty and f is not None):
            return
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, keys=np.array(list(self._v), dtype=str), vecs=np.stack(list(self._v.values())))
            tmp.replace(f)
            self._dirty = False
        except Exception:
            pass


# ───────────────────────── evidence ─────────────────────────

def evidence_times(c: Candidate, k: int = TOP_K) -> list[float]:
    ts = sorted({round(float(t), 2) for t in (c.evidence_ts or [])})
    if not ts:
        ts = [c.start_ts, (c.start_ts + c.end_ts) / 2, c.end_ts] if c.end_ts - c.start_ts > 1.0 else [(c.start_ts + c.end_ts) / 2]
    if len(ts) > k:       # keep first, last and the middle ones
        idx = np.linspace(0, len(ts) - 1, k).round().astype(int)
        ts = [ts[i] for i in idx]
    return ts


def extract_evidence(c: Candidate, out_dir: str, k: int = TOP_K, pad: float = CROP_PAD) -> list[str]:
    """Save up to k (cropped) evidence frames as jpg and return their paths. Existing files are reused."""
    import cv2
    from .observations import grab_frame
    os.makedirs(out_dir, exist_ok=True)
    stem = f"{Path(c.video_path).stem}_s{c.scenario_id}_{int(c.start_ts * 100)}" + ("" if pad == CROP_PAD else f"_p{int(pad * 100)}")
    crop = c.scenario_id not in FULL_FRAME and c.box is not None and (c.box[2] - c.box[0]) * (c.box[3] - c.box[1]) < 0.6
    paths = []
    for i, t in enumerate(evidence_times(c, k)):
        p = os.path.join(out_dir, f"{stem}_f{i}.jpg")
        if not os.path.exists(p):
            fr = grab_frame(c.video_path, t, 1280)
            if fr is None:
                continue
            if crop:
                H, W = fr.shape[:2]
                x1, y1, x2, y2 = c.box
                pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
                fr = fr[int(max(0, y1 - ph) * H): int(min(1, y2 + ph) * H), int(max(0, x1 - pw) * W): int(min(1, x2 + pw) * W)]
                if fr.size == 0:
                    continue
            cv2.imwrite(p, fr)
        paths.append(p)
    return paths


# ───────────────────────── temporal / colour features (fire, explosion) ─────────────────────────
TEMPORAL = frozenset({11, 13, 15, 38, 45})        # scenarios whose candidates get the flame colour/flicker check


def _raw() -> bool:
    """VITASENSE_VERIFIER_RAW=1: record every feature of every candidate and never early-exit (calibration runs: the
    persistence / specialist / gate / threshold decisions are then simulated offline by scripts/eval_fit.py)."""
    return os.environ.get("VITASENSE_VERIFIER_RAW") == "1"


def temporal_features(c: Candidate, n: int = 8, max_span: float = 30.0) -> dict:
    """Cheap flame-vs-lamp cues from <= n frames across the candidate window (no model): hue/saturation masks inside
    the candidate box (whole frame when it has none).
      fire_frac   share of pixels that are bright orange/yellow (hue 5-35, sat >= 100, val >= 170); flames, not red lamps
      red_frac    share of bright saturated pure-red pixels (brake / tail lights, red signs)
      red_ratio   red / (red + fire): ~1 for red lamps
      flicker     mean frame-to-frame change of the fire mask (flames change shape; lamps are static)
      motion      mean abs grey change between consecutive crops (0-255)
      fire_motion / smoke_motion / cue_flicker / cue_red_ratio   consecutive 4 fps samples (detectors/fire_cues.window_features);
                  fire_motion ~ 0 and cue_red_ratio ~ 1 for brake lights, static lamps and sunsets
    """
    import cv2
    from .observations import grab_frame
    a, b = float(c.start_ts), min(float(c.end_ts), float(c.start_ts) + max_span)
    ts = [float(t) for t in np.linspace(a, b, n)] if b - a > 0.5 else [(a + b) / 2]
    fires, reds, grays, masks = [], [], [], []
    for t in ts:
        fr = grab_frame(c.video_path, t, 480)
        if fr is None:
            continue
        if c.box is not None and (c.box[2] - c.box[0]) * (c.box[3] - c.box[1]) < 0.6:
            H, W = fr.shape[:2]
            x1, y1, x2, y2 = c.box
            pw, ph = (x2 - x1) * 0.3, (y2 - y1) * 0.3
            cr = fr[int(max(0, y1 - ph) * H): int(min(1, y2 + ph) * H), int(max(0, x1 - pw) * W): int(min(1, x2 + pw) * W)]
            fr = cr if cr.size else fr
        fr = cv2.resize(fr, (96, 96), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        h, sat, v = (hsv[..., i].astype(np.int16) for i in range(3))
        fire = (h >= 5) & (h <= 35) & (sat >= 100) & (v >= 170)
        red = ((h <= 4) | (h >= 170)) & (sat >= 120) & (v >= 150)
        fires.append(float(fire.mean())); reds.append(float(red.mean())); masks.append(fire)
        grays.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.int16))
    if not fires:
        return {}
    fl = [float((m ^ m2).mean() / max((m | m2).mean(), 1e-3)) for m, m2 in zip(masks, masks[1:])]
    mo = [float(np.abs(g - g2).mean()) for g, g2 in zip(grays, grays[1:])]
    ff, rf = float(np.mean(fires)), float(np.mean(reds))
    try:        # consecutive-sample cues (flame-coloured AND moving, smoke motion, lamp suppression): detectors/fire_cues.py
        from ..detectors.fire_cues import window_features
        extra = window_features(c.video_path, a, b)
    except Exception:
        extra = {}
    return dict(**extra, fire_frac=round(ff, 4), red_frac=round(rf, 4), red_ratio=round(rf / max(rf + ff, 1e-4), 3),
                flicker=round(float(np.mean(fl)), 3) if fl else 0.0, motion=round(float(np.mean(mo)), 2) if mo else 0.0, n_frames=len(fires))


FIRE_CONFIRM = frozenset({11, 13, 15, 45})        # fire / smoke candidates: same-shot persistence, lamp ratio, 2nd detector


def _second_fire_conf(video: str, t: float) -> float:
    """Independent second opinion: fire_smoke_yolov8n (D-Fire trained, 6 MB) on one frame; max fire/smoke confidence."""
    from .observations import _yolo, grab_frame
    fr = grab_frame(video, t, 640)
    if fr is None:
        return 0.0
    r = _yolo("fire_smoke_yolov8n.pt").predict(fr, conf=0.25, verbose=False, imgsz=640)[0]
    return float(r.boxes.conf.max()) if len(r.boxes) else 0.0


def _fire_confirm(c: Candidate, second: bool = False) -> dict:
    try:
        from ..detectors.fire_cues import confirm_features
        return confirm_features(c.video_path, float(c.start_ts), float(c.end_ts), second=_second_fire_conf if second else None)
    except Exception:
        return {}


def apply_gates(cal: dict, sc: dict) -> str | None:
    """Generic feature gates from the calibration: cal['min'] / cal['max'] = {feature: bound} checked against the verifier's
    feature dict (rule facts such as drop_bh_per_s / hits / peak_area and the temporal features above).
    Returns the rejection reason, or None when every gate passes. A feature that is absent never rejects."""
    for k, lo in (cal.get("min") or {}).items():
        if k in sc and sc[k] < lo:
            return f"gate {k} {sc[k]:.3g} < {lo}"
    for k, hi in (cal.get("max") or {}).items():
        if k in sc and sc[k] > hi:
            return f"gate {k} {sc[k]:.3g} > {hi}"
    return None


# ───────────────────────── scoring ─────────────────────────

def zeroshot_scores(sid: int, emb: np.ndarray) -> tuple[np.ndarray, str]:
    """Per-image positive-prompt mass (softmax over positive + hard-negative prompts, CLIP logit scale 100) and the
    best positive prompt of the highest-scoring crop."""
    pr = PROMPTS[sid]
    T = embed_texts(pr["pos"] + pr["neg"])
    lg = 100.0 * emb @ T.T
    lg = lg - lg.max(axis=1, keepdims=True)
    p = np.exp(lg)
    p /= p.sum(axis=1, keepdims=True)
    npos = len(pr["pos"])
    pos = p[:, :npos].sum(axis=1)
    best = pr["pos"][int(np.argmax(p[int(np.argmax(pos)), :npos]))]
    return pos, best


def _eff_thr(thr: float, delta: float) -> float:
    """Threshold after operator-feedback positives (delta <= 0), bounded below so feedback can never switch the gate off."""
    from . import feedback as FB
    return thr if not delta else max(min(thr, FB.THR_FLOOR), thr + delta)


def _cal(sid: int) -> dict:
    return load_cal().get(int(sid), {})


def _feedback_gate(c: Candidate, sid: int, evidence_dir: str, cache, emb_paths, cal: dict, emb=None):
    """Per-camera operator feedback (scenarios/feedback.py). -> (reject_reason | None, threshold_delta, paths, emb).
    Free when the source has no feedback for this scenario (no embedding is computed)."""
    from . import feedback as FB
    src = Path(c.video_path).name
    if not FB.has_any(src, sid):
        return None, 0.0, emb_paths, emb
    paths = emb_paths or extract_evidence(c, evidence_dir, int(cal.get("top_k", TOP_K)), float(cal.get("crop_pad", CROP_PAD)))
    if not paths:
        return None, 0.0, paths, emb
    if emb is None:
        emb = (cache or EmbCache(None)).get(paths)
    reject, delta, mn, mp = FB.judge(src, sid, FB.signature(emb))
    why = f"operator feedback: same look as a rejected example (cos {mn:.2f} >= {FB.NEG_SIM:.2f})" if reject else None
    return why, delta, paths, emb


def verify_candidate(c: Candidate, evidence_dir: str, cache: EmbCache | None = None, emb_paths: list[str] | None = None) -> Verification:
    """Run the whole cascade for one candidate. Never raises: failures become verdict 'uncertain' (not an alert)."""
    sid = int(c.scenario_id)
    cal = _cal(sid)
    thr = float(cal.get("threshold", DEFAULT_THRESHOLD))
    flag = bool(c.meta.get("flag_only"))           # low-confidence FLAG tier (weapon): own, looser CLIP threshold; verdict 'flag' not 'yes'
    if flag:
        thr = float(cal.get("flag_threshold", 0.25))
    sc: dict = dict(rule_score=round(float(c.score), 3), duration=round(c.end_ts - c.start_ts, 2))
    raw = _raw()
    for k_, v_ in c.meta.items():                    # numeric rule facts (drop speed, hits, peak area ...) for offline calibration
        if isinstance(v_, (int, float, np.number)) and not isinstance(v_, (bool, np.bool_)) and k_ not in sc:
            sc[k_] = round(float(v_), 4)

    def done(verdict, conf, reason, method, paths=(), thr_=thr):
        return Verification(sid, verdict, round(float(conf), 4), reason, list(paths), "", method, float(thr_), sc)

    # 1. persistence
    min_d, min_h = (0.0, 0) if flag else (float(cal.get("min_duration", 0.0)), int(cal.get("min_hits", 0)))
    hits = int(c.meta.get("hits", 0) or 0)
    sc["hits"] = hits
    if sc["duration"] < min_d and not raw:
        return done("no", 0.0, f"persistence: {sc['duration']:.1f}s < {min_d:.1f}s", "persistence")
    if min_h and hits < min_h and not raw:
        return done("no", 0.0, f"persistence: {hits} hits < {min_h}", "persistence")
    # 3. specialist agreement (rule confidence comes from the specialist detector / audio tagger)
    smin = 0.0 if flag else float(cal.get("specialist_min", 0.0))
    if smin and float(c.score) < smin and not raw:
        return done("no", float(c.score), f"specialist conf {c.score:.2f} < {smin:.2f}", "specialist")
    fb_delta = 0.0
    if sid in SPECIALIST_ONLY or cal.get("mode") == "specialist":
        try:
            fb_why, fb_delta, _p, _e = _feedback_gate(c, sid, evidence_dir, cache, emb_paths, cal)
        except Exception:
            fb_why = None
        if fb_why:
            return done("no", 0.0, fb_why, "feedback")
        thr = _eff_thr(thr, fb_delta)
        ok = float(c.score) >= thr
        return done("yes" if ok else "no", float(c.score), f"specialist {'agrees' if ok else 'conf'} {c.score:.2f} {'>=' if ok else '<'} {thr:.2f}", "specialist", thr_=thr)
    if flag and c.meta.get("detector") == "weapon_ft":
        # The fine-tuned gun detector is its own evidence: CLIP zero-shot (calibrated against the legacy detector's false positives) scores real guns
        # 0.2-0.5 and negatives 0.2-0.4, i.e. no signal. The rule already required temporal votes; tier + votes decide, the crops are kept as evidence.
        try:
            paths = emb_paths or extract_evidence(c, evidence_dir, int(cal.get("top_k", TOP_K)), float(cal.get("crop_pad", CROP_PAD)))
        except Exception:
            paths = []
        dconf = float(c.meta.get("detector_conf", c.score))
        from . import enabled as _en
        verdict = "yes" if _en.is_alert_unvalidated(sid) else "flag"      # alert (labelled Unvalidated by run_for_video) vs low-confidence flag
        return done(verdict, dconf, f"{c.meta.get('flag_label', 'weapon flag')}; fine-tuned gun detector {dconf:.2f}, {hits} votes", "specialist_ft", paths, thr_=0.45)
    if sid not in PROMPTS:
        return done("no", 0.0, "no verifier prompts defined for this scenario (never alerts)", "no_verifier")
    # 2. evidence + 4/5. image-text score / probe
    try:
        if sid in TEMPORAL and (raw or cal.get("temporal")):
            sc.update(temporal_features(c))
            if sid in FIRE_CONFIRM:
                sc.update(_fire_confirm(c, bool(cal.get("second_opinion"))))
        why_gate = None if raw else apply_gates(cal, sc)
        if why_gate:
            return done("no", 0.0, why_gate, "gate")
        paths = emb_paths or extract_evidence(c, evidence_dir, int(cal.get("top_k", TOP_K)), float(cal.get("crop_pad", CROP_PAD)))
        if not paths:
            return done("uncertain", 0.0, "no evidence frames could be read", "no_evidence")
        cache = cache or EmbCache(None)
        emb = cache.get(paths)
        fb_why, fb_delta, _p, _e = _feedback_gate(c, sid, evidence_dir, cache, paths, cal, emb)
        if fb_why:
            return done("no", 0.0, fb_why, "feedback", paths)
        thr = _eff_thr(thr, fb_delta)
        pos, best = zeroshot_scores(sid, emb)
        sc["clip_mean"], sc["clip_max"] = round(float(pos.mean()), 4), round(float(pos.max()), 4)
        score, method = float(pos.mean()), "zeroshot"
        if cal.get("mode") == "probe":
            ps = [probe_score(sid, e) for e in emb]
            if all(p is not None for p in ps):
                score, method = float(np.mean(ps)), "probe"
                sc["probe"] = round(score, 4)
        ok = score >= thr
        if flag and ok:
            return done("flag", score, f"{c.meta.get('flag_label', 'low-confidence flag')}; clip {score:.2f} >= flag threshold {thr:.2f}", method, paths, thr_=thr)
        why = f"{method} margin {score:.2f} {'>=' if ok else '<'} {thr:.2f}" + (f" ('{best}')" if ok and method == "zeroshot" else "")
        return done("yes" if ok else "no", score, why, method, paths, thr_=thr)
    except Exception as e:      # model/IO failure: never let it become an alert
        return done("uncertain", 0.0, f"verifier error: {e}", "no_evidence")


def verify_many(cands: list[Candidate], evidence_dir: str, cache_dir: str | None = None) -> list[Verification]:
    cache = EmbCache(cache_dir)
    out = [verify_candidate(c, evidence_dir, cache) for c in cands]
    cache.flush()
    return out
