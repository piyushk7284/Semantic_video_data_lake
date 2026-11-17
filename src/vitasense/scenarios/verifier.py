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
DEFAULT_THRESHOLD = 0.5
TOP_K = 3                     # evidence frames per candidate
CROP_PAD = 0.4
FULL_FRAME = frozenset({11, 12, 13, 14, 15, 38, 45, 36, 34, 35, 39, 40, 30, 4, 20, 21, 22, 23})   # whole-scene cues: no crop
SPECIALIST_ONLY = frozenset({3, 9, 37})            # identity resolver / audio tagger own the evidence (no visual cue to check)


def model_name() -> tuple[str, str]:
    name = os.environ.get("VITASENSE_CLIP_MODEL") or os.environ.get("VERIFIER_MODEL") or "ViT-B-32"
    pre = os.environ.get("VITASENSE_CLIP_PRETRAINED") or os.environ.get("VERIFIER_PRETRAINED") or "openai"
    return name, pre


# ───────────────────────── prompts (positive / hard-negative) ─────────────────────────
_P = "a photo of "
PROMPTS: dict[int, dict] = {
    4: dict(pos=["an open door", "an open window", "a door that is ajar"], neg=["a closed door", "a closed window", "a plain wall", "a person standing"]),
    5: dict(pos=["a parcel box left at a front door", "a delivery package on the ground"], neg=["an empty doorstep", "a person walking", "a plain floor"]),
    6: dict(pos=["a person lying on the floor after a fall", "a person collapsed on the ground", "a person lying motionless on the floor"],
            neg=["a person standing", "a person walking", "a person sitting on a chair", "a person bending over", "an empty room"]),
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
    30: dict(pos=["people fighting", "a person attacking another person", "a street brawl"], neg=["people walking", "people talking", "people standing in a group", "an empty street"]),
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


def extract_evidence(c: Candidate, out_dir: str, k: int = TOP_K) -> list[str]:
    """Save up to k (cropped) evidence frames as jpg and return their paths. Existing files are reused."""
    import cv2
    from .observations import grab_frame
    os.makedirs(out_dir, exist_ok=True)
    stem = f"{Path(c.video_path).stem}_s{c.scenario_id}_{int(c.start_ts * 100)}"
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
                pw, ph = (x2 - x1) * CROP_PAD, (y2 - y1) * CROP_PAD
                fr = fr[int(max(0, y1 - ph) * H): int(min(1, y2 + ph) * H), int(max(0, x1 - pw) * W): int(min(1, x2 + pw) * W)]
                if fr.size == 0:
                    continue
            cv2.imwrite(p, fr)
        paths.append(p)
    return paths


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


def _cal(sid: int) -> dict:
    return load_cal().get(int(sid), {})


def verify_candidate(c: Candidate, evidence_dir: str, cache: EmbCache | None = None, emb_paths: list[str] | None = None) -> Verification:
    """Run the whole cascade for one candidate. Never raises: failures become verdict 'uncertain' (not an alert)."""
    sid = int(c.scenario_id)
    cal = _cal(sid)
    thr = float(cal.get("threshold", DEFAULT_THRESHOLD))
    sc: dict = dict(rule_score=round(float(c.score), 3), duration=round(c.end_ts - c.start_ts, 2))

    def done(verdict, conf, reason, method, paths=(), thr_=thr):
        return Verification(sid, verdict, round(float(conf), 4), reason, list(paths), "", method, float(thr_), sc)

    # 1. persistence
    min_d, min_h = float(cal.get("min_duration", 0.0)), int(cal.get("min_hits", 0))
    hits = int(c.meta.get("hits", 0) or 0)
    sc["hits"] = hits
    if sc["duration"] < min_d:
        return done("no", 0.0, f"persistence: {sc['duration']:.1f}s < {min_d:.1f}s", "persistence")
    if min_h and hits < min_h:
        return done("no", 0.0, f"persistence: {hits} hits < {min_h}", "persistence")
    # 3. specialist agreement (rule confidence comes from the specialist detector / audio tagger)
    smin = float(cal.get("specialist_min", 0.0))
    if smin and float(c.score) < smin:
        return done("no", float(c.score), f"specialist conf {c.score:.2f} < {smin:.2f}", "specialist")
    if sid in SPECIALIST_ONLY or cal.get("mode") == "specialist":
        ok = float(c.score) >= thr
        return done("yes" if ok else "no", float(c.score), f"specialist {'agrees' if ok else 'conf'} {c.score:.2f} {'>=' if ok else '<'} {thr:.2f}", "specialist")
    if sid not in PROMPTS:
        return done("no", 0.0, "no verifier prompts defined for this scenario (never alerts)", "no_verifier")
    # 2. evidence + 4/5. image-text score / probe
    try:
        paths = emb_paths or extract_evidence(c, evidence_dir, int(cal.get("top_k", TOP_K)))
        if not paths:
            return done("uncertain", 0.0, "no evidence frames could be read", "no_evidence")
        cache = cache or EmbCache(None)
        emb = cache.get(paths)
        pos, best = zeroshot_scores(sid, emb)
        sc["clip_mean"], sc["clip_max"] = round(float(pos.mean()), 4), round(float(pos.max()), 4)
        score, method = float(pos.mean()), "zeroshot"
        if cal.get("mode") == "probe":
            ps = [probe_score(sid, e) for e in emb]
            if all(p is not None for p in ps):
                score, method = float(np.mean(ps)), "probe"
                sc["probe"] = round(score, 4)
        ok = score >= thr
        why = f"{method} margin {score:.2f} {'>=' if ok else '<'} {thr:.2f}" + (f" ('{best}')" if ok and method == "zeroshot" else "")
        return done("yes" if ok else "no", score, why, method, paths)
    except Exception as e:      # model/IO failure: never let it become an alert
        return done("uncertain", 0.0, f"verifier error: {e}", "no_evidence")


def verify_many(cands: list[Candidate], evidence_dir: str, cache_dir: str | None = None) -> list[Verification]:
    cache = EmbCache(cache_dir)
    out = [verify_candidate(c, evidence_dir, cache) for c in cands]
    cache.flush()
    return out
