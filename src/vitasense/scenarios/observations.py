"""Cheap per-video observation extraction (shared by all candidate rules).

Everything here is sampled (default 2 fps) and memory-light: frames are streamed, never
stored. Heavy models (COCO tracker, fire, weapon, PPE, pose) are loaded lazily, only when a
scenario that needs them is run, and cached per video in a `VideoObs`.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from vitasense import tuning as _tuning
from vitasense.lake import taxonomy as _taxonomy

import cv2
import numpy as np

logger = logging.getLogger("scenarios.obs")

_ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = _ROOT / "weights"
COCO_WEIGHTS = ["yolo11n.pt", "yolo11s.pt"]

VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}
BAGS = {"backpack", "handbag", "suitcase"}
ANIMALS = _taxonomy.group("animals")


@dataclass
class Det:
    t: float
    cls: str
    conf: float
    box: tuple[float, float, float, float]   # normalised x1,y1,x2,y2
    tid: int = -1
    kpts: list | None = None                 # 17x3 normalised, pose only

    @property
    def cx(self): return (self.box[0] + self.box[2]) / 2
    @property
    def cy(self): return (self.box[1] + self.box[3]) / 2
    @property
    def w(self): return self.box[2] - self.box[0]
    @property
    def h(self): return self.box[3] - self.box[1]


@dataclass
class VideoObs:
    video_path: str
    duration: float = 0.0
    fps: float = 0.0
    size: tuple[int, int] = (0, 0)
    sample_fps: float = 2.0
    times: list[float] = field(default_factory=list)       # sampled timestamps
    luma: list[float] = field(default_factory=list)        # mean gray per sample
    motion: list[float] = field(default_factory=list)      # mean abs frame diff per sample (0-255)
    dets: dict[str, list[Det]] = field(default_factory=dict)   # model-name -> detections
    done: set = field(default_factory=set)
    gray_t: list[float] = field(default_factory=list)      # shared pass: timestamps of cached 320px gray frames
    gray: list = field(default_factory=list)               # shared pass: uint8 gray frames (max side 320), aligned with gray_t
    flash: list = field(default_factory=list)              # shared pass: flash_scan() output at 10 fps
    extras: dict = field(default_factory=dict)             # shared pass: audio/gunshot results ('cry','glass','gunshot')

    def tracks(self, model: str = "coco", classes: set | None = None) -> dict[int, list[Det]]:
        out: dict[int, list[Det]] = {}
        for d in self.dets.get(model, []):
            if classes and d.cls not in classes:
                continue
            out.setdefault(d.tid, []).append(d)
        for v in out.values():
            v.sort(key=lambda d: d.t)
        return out

    def per_frame(self, model: str = "coco", classes: set | None = None) -> dict[float, list[Det]]:
        out: dict[float, list[Det]] = {}
        for d in self.dets.get(model, []):
            if classes and d.cls not in classes:
                continue
            out.setdefault(d.t, []).append(d)
        return out


_MODEL_CACHE: dict = {}


def _yolo(name: str):
    if name not in _MODEL_CACHE:
        from ultralytics import YOLO
        p = WEIGHTS / name
        if not p.exists():
            p = _ROOT / name
        if not p.exists():
            p = Path(name)
        _MODEL_CACHE[name] = YOLO(str(p))
    return _MODEL_CACHE[name]


def free_models():
    _MODEL_CACHE.clear()
    import gc
    gc.collect()


def _device():
    try:
        import torch
        return "mps" if torch.backends.mps.is_available() else "cpu"
    except Exception:
        return "cpu"


def _open_readable(video_path: str):
    """Open with cv2; if no frame decodes (AV1/webm), transcode a 540p H.264 proxy via ffmpeg."""
    cap = cv2.VideoCapture(video_path)
    ok = cap.isOpened() and cap.read()[0]
    if ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return cap, None
    cap.release()
    if not shutil.which("ffmpeg"):
        raise RuntimeError(f"cannot decode {video_path} and ffmpeg missing")
    key = hashlib.md5(video_path.encode()).hexdigest()[:10]
    tmp = Path(tempfile.gettempdir()) / f"scn_proxy_{key}.mp4"
    if not tmp.exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-an",
                        "-vf", "scale=-2:540", "-c:v", "libx264", "-preset", "veryfast", str(tmp)], check=True)
    cap = cv2.VideoCapture(str(tmp))
    return cap, str(tmp)


def iter_frames(video_path: str, sample_fps: float = 2.0, windows=None, max_seconds=None, max_side: int = 640):
    """Yield (t, bgr_frame) at ~sample_fps. `windows` = optional [(t0,t1)] to restrict sampling."""
    cap, _ = _open_readable(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / sample_fps)))
    idx = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            t = idx / fps
            idx += 1
            if (idx - 1) % step:
                continue
            if max_seconds and t > max_seconds:
                break
            if windows and not any(a <= t <= b for a, b in windows):
                continue
            ok, fr = cap.retrieve()
            if not ok:
                continue
            h, w = fr.shape[:2]
            s = max_side / max(h, w)
            if s < 1:
                fr = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            yield t, fr
    finally:
        cap.release()


def video_info(video_path: str) -> tuple[float, float, tuple[int, int]]:
    cap, _ = _open_readable(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return (n / fps if n > 0 else 0.0), fps, (w, h)


def grab_frame(video_path: str, t: float, max_side: int = 960):
    cap, _ = _open_readable(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        return None
    h, w = fr.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        fr = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return fr


def new_obs(video_path: str, sample_fps=2.0, max_seconds=None, windows=None) -> VideoObs:
    dur, fps, size = video_info(video_path)
    if max_seconds and dur:
        dur = min(dur, max_seconds)
    return VideoObs(video_path=video_path, duration=dur, fps=fps, size=size, sample_fps=sample_fps)


def run_basic_pass(obs: VideoObs, max_seconds=None, windows=None):
    """Luma + frame-diff motion per sample (very cheap)."""
    if "basic" in obs.done:
        return
    prev = None
    for t, fr in iter_frames(obs.video_path, obs.sample_fps, windows, max_seconds):
        g = cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2GRAY)
        obs.times.append(t)
        obs.luma.append(float(g.mean()))
        obs.motion.append(float(np.abs(g.astype(np.int16) - prev).mean()) if prev is not None else 0.0)
        prev = g.astype(np.int16)
    if obs.times and obs.duration < obs.times[-1]:
        obs.duration = obs.times[-1]
    obs.done.add("basic")


def _boxes_from_result(r, names, t, W, H, keep=None, min_conf=0.0, with_kpts=False):
    out = []
    if r.boxes is None or len(r.boxes) == 0:
        return out
    xyxy = r.boxes.xyxy.cpu().numpy()
    conf = r.boxes.conf.cpu().numpy()
    cls = r.boxes.cls.cpu().numpy().astype(int)
    ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [-1] * len(cls)
    kp = None
    if with_kpts and getattr(r, "keypoints", None) is not None and r.keypoints.data is not None:
        kp = r.keypoints.data.cpu().numpy()
    for i in range(len(cls)):
        name = names[int(cls[i])]
        if keep and name not in keep:
            continue
        if conf[i] < min_conf:
            continue
        x1, y1, x2, y2 = xyxy[i]
        k = None
        if kp is not None and i < len(kp):
            k = [[float(a) / W, float(b) / H, float(c)] for a, b, c in kp[i]]
        out.append(Det(t=round(float(t), 3), cls=name, conf=float(conf[i]),
                       box=(x1 / W, y1 / H, x2 / W, y2 / H), tid=int(ids[i]), kpts=k))
    return out


MODEL_SPECS = {
    "coco": dict(weights="yolo11n.pt", track=True, conf=0.30),
    "fire": dict(weights="firedetect-11s.pt", track=False, conf=0.30),
    "weapon": dict(weights="weapon_yolov8_cctv.pt", track=False, conf=0.35),
    "ppe": dict(weights="ppe_yolov8n.pt", track=False, conf=0.30),
    "pose": dict(weights="yolov8n-pose.pt", track=True, conf=0.15),
}
ALL_PASSES = tuple(MODEL_SPECS)
# Person-anchored high-res weapon pass (scenarios/weapon_hr.py): registered here but NOT in ALL_PASSES (like 'forklift'), so it only
# runs when scenario 27 asks for it. It is not a per-frame _Infer model: it has its own motion-gated loop on full-resolution frames.
MODEL_SPECS.setdefault("weapon_hr", dict(special="weapon_hr"))
# Fine-tuned firearm detector (single class 'gun', YOLO11n trained on the Gun Action dataset crops; scripts/train_gun.py). Not in ALL_PASSES: scenario 27 runs
# it lazily on near-native frames (max side 1280, imgsz 960) via run_weapon_ft().
def _wft() -> dict:
    """Fine-tuned gun detector settings (vitasense/tuning.json "weapon_ft")."""
    return _tuning.section("weapon_ft")


def weapon_ft_available() -> bool:
    return (WEIGHTS / _wft()["weights"]).exists()


def run_weapon_ft(obs, windows=None, max_seconds=None, fps=None):
    """Full-frame fine-tuned gun detector on near-native frames -> obs.dets['weapon_ft'] (cls 'gun')."""
    if "weapon_ft" in obs.done:
        return
    wft = _wft()
    m = _yolo(wft["weights"])
    dev = _device()
    out = obs.dets.setdefault("weapon_ft", [])
    for t, fr in iter_frames(obs.video_path, fps or max(obs.sample_fps, 2.0), windows, max_seconds, max_side=wft["max_side"]):
        H, W = fr.shape[:2]
        try:
            res = m.predict(fr, conf=wft["conf"], imgsz=wft["imgsz"], verbose=False, device=dev)[0]
        except Exception as e:  # mps op gaps -> cpu
            logger.warning("weapon_ft failed on %s (%s); retry cpu", dev, e)
            dev = "cpu"
            res = m.predict(fr, conf=wft["conf"], imgsz=wft["imgsz"], verbose=False, device="cpu")[0]
        out.extend(_boxes_from_result(res, res.names, t, W, H))
    obs.done.add("weapon_ft")


class _Infer:
    """One model + its device; per-frame inference with an MPS->CPU fallback (op gaps)."""

    def __init__(self, kind: str, device: str | None = None):
        self.kind, self.spec = kind, MODEL_SPECS[kind]
        self.model = _yolo(self.spec["weights"])
        self.dev = device or _device()

    def __call__(self, fr, t) -> list:
        H, W = fr.shape[:2]
        sp = self.spec
        try:
            res = self._run(fr, self.dev)
        except Exception as e:  # mps op gaps -> cpu
            logger.warning("model %s failed on %s (%s); retry cpu", self.kind, self.dev, e)
            self.dev = "cpu"
            res = self._run(fr, "cpu")
        return _boxes_from_result(res, res.names, t, W, H, with_kpts=(self.kind == "pose"))

    def _run(self, fr, dev):
        sp = self.spec
        if sp["track"]:
            return self.model.track(fr, persist=True, tracker="bytetrack.yaml", conf=sp["conf"],
                                    verbose=False, imgsz=640, device=dev)[0]
        return self.model.predict(fr, conf=sp["conf"], verbose=False, imgsz=640, device=dev)[0]

    def reset(self):
        # reset tracker state so a later pass on another video does not inherit ids
        try:
            if self.spec["track"] and getattr(self.model, "predictor", None) is not None:
                self.model.predictor.trackers = []
                self.model.predictor = None
        except Exception:
            pass


def run_model_pass(obs: VideoObs, kind: str, max_seconds=None, windows=None):
    """kind: coco (tracked), fire, weapon, ppe, pose (tracked person w/ keypoints)."""
    if kind in obs.done:
        return
    if MODEL_SPECS.get(kind, {}).get("special") == "weapon_hr":
        from . import weapon_hr
        weapon_hr.run_pass(obs, windows, max_seconds, obs.extras.get("weapon_hr_cfg"))
        return
    inf = _Infer(kind)
    out = obs.dets.setdefault(kind, [])
    for t, fr in iter_frames(obs.video_path, obs.sample_fps, windows, max_seconds):
        out.extend(inf(fr, t))
    inf.reset()
    obs.done.add(kind)


def _resize_max(fr, max_side):
    h, w = fr.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else fr


def run_shared_pass(obs: VideoObs, passes=ALL_PASSES, max_seconds=None, windows=None, flash=True, gray=True,
                    cpu_kinds=(), queue_depth=6):
    """ONE decode of the video feeds everything: luma/motion, 320px gray cache (door/animal-blob rules),
    10 fps flash scan and every YOLO pass. Each model runs on its own worker thread fed from a bounded queue,
    so decode (main thread) overlaps inference and the models overlap each other where the device allows.
    Equivalent to run_basic_pass + run_model_pass(k) for k in passes + flash_scan, minus the repeated decodes.
    Results are bit-identical to the sequential functions apart from rounding of the (tiny) 320px resizes."""
    import queue
    import threading
    passes = [p for p in passes if p not in obs.done]
    want_hr = "weapon_hr" in passes
    passes = [p for p in passes if p != "weapon_hr"]
    want_basic = "basic" not in obs.done
    want_flash = flash and "flash" not in obs.done
    want_gray = gray and "gray" not in obs.done
    if not (passes or want_basic or want_flash or want_gray or want_hr):
        return
    infs = {k: _Infer(k, "cpu" if k in cpu_kinds else None) for k in passes}
    qs = {k: queue.Queue(maxsize=queue_depth) for k in passes}
    outs = {k: [] for k in passes}
    errs: list = []

    def worker(k):
        inf, q = infs[k], qs[k]
        try:
            while True:
                item = q.get()
                if item is None:
                    return
                t, fr = item
                outs[k].extend(inf(fr, t))
        except Exception as e:  # keep draining so the producer never blocks
            errs.append((k, e))
            while q.get() is not None:
                pass

    threads = [threading.Thread(target=worker, args=(k,), daemon=True) for k in passes]
    hr = None
    if want_hr:     # full-resolution frames at hr_fps, bounded queue (2 frames) so memory stays flat
        from . import weapon_hr
        hr = weapon_hr.HRPass(obs.extras.get("weapon_hr_cfg"), "cpu" if "weapon_hr" in cpu_kinds else None)
        qhr = queue.Queue(maxsize=2)

        def hr_worker():
            try:
                while True:
                    item = qhr.get()
                    if item is None:
                        return
                    hr.feed(*item)
            except Exception as e:
                errs.append(("weapon_hr", e))
                while qhr.get() is not None:
                    pass
        threads.append(threading.Thread(target=hr_worker, daemon=True))
    for th in threads:
        th.start()

    cap, _ = _open_readable(obs.video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / obs.sample_fps)))
    step10 = max(1, int(round(fps / 10.0)))
    step_hr = max(1, int(round(fps / hr.c["hr_fps"]))) if hr else 0
    prev_small = None          # basic-pass 160x90 int16
    prev_flash = None
    times, luma, motion, gts, grays, fl = [], [], [], [], [], []
    idx = -1
    try:
        while True:
            if not cap.grab():
                break
            idx += 1
            t = idx / fps
            s2 = idx % step == 0 and not (max_seconds and t > max_seconds) \
                and not (windows and not any(a <= t <= b for a, b in windows))
            s10 = want_flash and idx % step10 == 0 and not (max_seconds and t > max_seconds)
            shr = bool(hr) and idx % step_hr == 0 and not (max_seconds and t > max_seconds) \
                and not (windows and not any(a <= t <= b for a, b in windows))
            if not (s2 or s10 or shr):
                continue
            ok, full = cap.retrieve()
            if not ok:
                continue
            if s10:
                g = cv2.cvtColor(_resize_max(full, 320), cv2.COLOR_BGR2GRAY).astype(np.int16)
                if prev_flash is not None:
                    m = ((g - prev_flash) > 60) & (g > 200)
                    a = float(m.mean())
                    if a > 0.0005:
                        ys, xs = np.nonzero(m)
                        fl.append({"t": round(t, 3), "area": a, "peak": float(g.max()),
                                   "box": [xs.min() / g.shape[1], ys.min() / g.shape[0],
                                           xs.max() / g.shape[1], ys.max() / g.shape[0]]})
                prev_flash = g
            if s2:
                f640 = _resize_max(full, 640)
                if want_basic:
                    g = cv2.cvtColor(cv2.resize(f640, (160, 90)), cv2.COLOR_BGR2GRAY)
                    times.append(t)
                    luma.append(float(g.mean()))
                    motion.append(float(np.abs(g.astype(np.int16) - prev_small).mean()) if prev_small is not None else 0.0)
                    prev_small = g.astype(np.int16)
                if want_gray:
                    gts.append(t)
                    grays.append(cv2.cvtColor(_resize_max(full, 320), cv2.COLOR_BGR2GRAY))
                for k in passes:
                    qs[k].put((t, f640))
            if shr:
                qhr.put((t, full))
    finally:
        cap.release()
        for k in passes:
            qs[k].put(None)
        if hr:
            qhr.put(None)
        for th in threads:
            th.join()
        for inf in infs.values():
            inf.reset()
    if errs:
        raise RuntimeError(f"shared pass model errors: {errs}")
    for k in passes:
        obs.dets.setdefault(k, []).extend(outs[k])
        obs.done.add(k)
    if hr:
        obs.extras["weapon_hr"] = hr.result()
        obs.done.add("weapon_hr")
    if want_basic:
        obs.times, obs.luma, obs.motion = times, luma, motion
        if obs.times and obs.duration < obs.times[-1]:
            obs.duration = obs.times[-1]
        obs.done.add("basic")
    if want_gray:
        obs.gray_t, obs.gray = gts, grays
        obs.done.add("gray")
    if want_flash:
        obs.flash = fl
        obs.done.add("flash")


def gray_frames(obs: VideoObs, max_seconds=None):
    """Yield (t, gray320) from the shared-pass cache, else decode (legacy path)."""
    if "gray" in obs.done and not max_seconds:
        yield from zip(obs.gray_t, obs.gray)
        return
    for t, fr in iter_frames(obs.video_path, obs.sample_fps, None, max_seconds, 320):
        yield t, cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)


def get_flash(obs: VideoObs, max_seconds=None) -> list[dict]:
    if "flash" in obs.done and not max_seconds:
        return obs.flash
    return flash_scan(obs.video_path, 10.0, max_seconds)


# ───────────────────────── on-disk observation cache ─────────────────────────
OBS_CACHE_VERSION = 3


def video_fingerprint(path: str) -> str:
    """Content-based key (size + head/tail/middle 256 KB) - cheap and stable across renames/mtime changes."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with open(p, "rb") as f:
        for off in (0, max(0, size // 2 - 131072), max(0, size - 262144)):
            f.seek(off)
            h.update(f.read(262144))
    return h.hexdigest()[:16]


def obs_cache_path(cache_dir, video_path, sample_fps, passes=ALL_PASSES) -> Path:
    key = f"{video_fingerprint(video_path)}_v{OBS_CACHE_VERSION}_fps{sample_fps:g}_{'-'.join(sorted(passes))}"
    return Path(cache_dir) / f"obs_{key}.pkl.gz"


def save_obs(obs: VideoObs, path) -> None:
    import gzip
    import pickle
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wb", compresslevel=1) as f:
        pickle.dump(obs, f, protocol=5)
    tmp.replace(path)


def load_obs(path, video_path: str | None = None):
    import gzip
    import pickle
    try:
        with gzip.open(path, "rb") as f:
            obs = pickle.load(f)
    except Exception:
        return None
    if video_path:
        obs.video_path = str(video_path)
    return obs


def flash_scan(video_path: str, fps: float = 10.0, max_seconds=None) -> list[dict]:
    """Detect sudden bright transients at ~10 fps. Returns [{t, area, peak}] (area = frac of pixels
    that jumped >60 gray levels AND are >200 bright)."""
    out, prev = [], None
    for t, fr in iter_frames(video_path, fps, None, max_seconds, max_side=320):
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.int16)
        if prev is not None:
            m = ((g - prev) > 60) & (g > 200)
            a = float(m.mean())
            if a > 0.0005:
                ys, xs = np.nonzero(m)
                out.append({"t": round(t, 3), "area": a, "peak": float(g.max()),
                            "box": [xs.min() / g.shape[1], ys.min() / g.shape[0], xs.max() / g.shape[1], ys.max() / g.shape[0]]})
        prev = g
    return out


_CUT_CACHE: dict = {}


def shot_cuts(video_path: str, fps: float = 5.0, min_gap: float = 1.0) -> list[float]:
    """Timestamps of hard shot cuts (compilations, stitched clips, camera switches). A cut = the colour histogram of
    consecutive sampled frames changes completely (Bhattacharyya distance > 0.55) AND the picture changes a lot (mean abs
    diff of a 64x36 gray thumbnail > 25), which a person walking through the frame or a light change does not do.
    Cheap (thumbnails only); cached per video content."""
    key = (str(video_path), video_fingerprint(video_path), fps)
    if key in _CUT_CACHE:
        return list(_CUT_CACHE[key])
    cap, _ = _open_readable(video_path)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(vfps / fps)))
    out, prev_h, prev_g, idx, last = [], None, None, -1, -1e9
    try:
        while cap.grab():
            idx += 1
            if idx % step:
                continue
            ok, fr = cap.retrieve()
            if not ok:
                continue
            small = cv2.resize(fr, (64, 36), interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)
            h = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
            cv2.normalize(h, h, 1.0, 0.0, cv2.NORM_L1)
            if prev_h is not None:
                t = idx / vfps
                if (cv2.compareHist(prev_h, h, cv2.HISTCMP_BHATTACHARYYA) > 0.55
                        and float(np.abs(g - prev_g).mean()) > 25.0 and t - last >= min_gap):
                    out.append(round(t, 2))
                    last = t
            prev_h, prev_g = h, g
    finally:
        cap.release()
    _CUT_CACHE[key] = out
    return list(out)


def split_at_cuts(tracks: dict, cuts: list) -> dict:
    """Split each track {tid: [Det]} at shot cuts; segment k>0 of a track gets id tid + 100000*k so ids stay unique
    (tid 0 unaffected). The tracker keeps one id across a hard cut when the new shot has a similarly placed person."""
    if not cuts:
        return tracks
    out: dict = {}
    for tid, tr in tracks.items():
        groups: dict = {}
        for d in tr:
            groups.setdefault(sum(1 for c in cuts if c <= d.t), []).append(d)
        for j, (_, ds) in enumerate(sorted(groups.items())):
            out[tid if j == 0 else tid + 100000 * j] = ds
    return out
