"""Model-free backend with synthetic events over local clips (BLUE_WEB_FAKE=1)."""
from __future__ import annotations

import hashlib
import os
import tempfile
import threading
import time
from pathlib import Path

import cv2

from .backend import AlertsMixin

ROOT = Path(__file__).resolve().parents[3]
CLASSES = ["person", "car", "fire", "smoke", "dog", "truck"]
FAKE_SCENARIOS = [
    {"id": 1, "name": "Stranger alert", "category": "Security & Access Control", "env": "indoor", "status": "ready", "query": "person entering"},
    {"id": 2, "name": "Loitering at aisle", "category": "Retail", "env": "indoor", "status": "ready", "query": "person loitering"},
    {"id": 31, "name": "Vehicle intrusion", "category": "Perimeter", "env": "outdoor", "status": "ready", "query": "car in parking lot"},
    {"id": 32, "name": "Fire and smoke", "category": "Safety", "env": "outdoor", "status": "ready", "query": "fire and smoke"},
]


class FakeBackend(AlertsMixin):
    name = "fake"

    def __init__(self, video_dirs=None, cache_dir=None):
        self.dirs = [Path(d) for d in (video_dirs or [ROOT / "demo_videos_hq"])]
        self.cache = Path(cache_dir or tempfile.mkdtemp(prefix="blue_web_fake_"))
        self._lock = threading.Lock()
        self._meta: dict[str, dict] = {}
        self._events: dict[str, dict] = {}
        self._ingested: set[str] = set()

    # ---- videos ----
    def _paths(self):
        out = {}
        for d in self.dirs:
            if d.is_dir():
                for p in sorted(d.glob("*.mp4"))[:6]:
                    out[p.stem] = p
        return out

    def _probe(self, vid, path):
        if vid not in self._meta:
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            cap.release()
            self._meta[vid] = {"duration": round(n / fps, 2) if n else 10.0, "fps": fps}
        return self._meta[vid]

    def video_path(self, video_id):
        p = self._paths().get(video_id)
        return str(p) if p else None

    def list_videos(self):
        out = []
        for vid, p in self._paths().items():
            m = self._probe(vid, p)
            evs = self._gen_events(vid)
            out.append({"video_id": vid, "name": p.name, "path": str(p), "duration": m["duration"],
                        "indexed": vid in self._ingested or True, "n_events": len(evs),
                        "events": [{"event_id": e["event_id"], "start": e["start"], "end": e["end"], "class_name": e["class_name"]} for e in evs]})
        return out

    def register_upload(self, path):
        self.dirs.append(Path(path).parent)
        return Path(path).stem

    # ---- events ----
    def _gen_events(self, vid):
        p = self._paths().get(vid)
        if not p:
            return []
        dur = self._probe(vid, p)["duration"]
        h = int(hashlib.md5(vid.encode()).hexdigest(), 16)
        n = 3 + h % 3
        evs = []
        for i in range(n):
            seg = dur / n
            start = round(i * seg + seg * 0.1, 2)
            end = round(min(dur, start + max(1.5, seg * 0.6)), 2)
            cls = CLASSES[(h >> (i * 3)) % len(CLASSES)]
            x0, y0 = 0.1 + 0.1 * (i % 3), 0.2 + 0.1 * (i % 2)
            tl = []
            steps = 12
            for k in range(steps + 1):
                f = k / steps
                x = x0 + 0.4 * f
                tl.append({"t": round(start + (end - start) * f, 3), "bbox": [x, y0, x + 0.18, y0 + 0.35]})
            eid = f"{vid}-{i}"
            sc = [FAKE_SCENARIOS[(h + i) % len(FAKE_SCENARIOS)]]
            e = {"event_id": eid, "video_id": vid, "video_path": str(p), "start": start, "end": end,
                 "score": round(0.55 + ((h >> i) % 40) / 100, 3), "class_name": cls,
                 "badges": [f"[{s['name']}]" for s in sc], "scenario_ids": [s["id"] for s in sc],
                 "bbox": tl[0]["bbox"], "bbox_timeline": tl, "crop_path": None, "thumb_path": None, "verification": None}
            evs.append(e)
            self._events[eid] = e
        return evs

    def search(self, query, video_id=None, min_rel=0.0, limit=50, verify=False):
        time.sleep(0.02)
        toks = [t for t in (query or "").lower().split() if len(t) > 2]
        res = []
        for vid in self._paths():
            if video_id and vid != video_id:
                continue
            for e in self._gen_events(vid):
                hay = " ".join([e["class_name"], vid, *e["badges"]]).lower()
                hit = sum(t in hay for t in toks)
                if toks and not hit:
                    continue
                e = dict(e, score=round(min(0.99, e["score"] + 0.05 * hit), 3))
                if e["score"] >= min_rel:
                    res.append(e)
        res.sort(key=lambda e: -e["score"])
        return res[: int(limit)]

    def get_event(self, event_id):
        if event_id not in self._events:
            self._gen_events(event_id.rsplit("-", 1)[0])
        return self._events.get(event_id)

    def verify_event(self, event_id):
        e = self.get_event(event_id)
        if not e:
            return None
        time.sleep(0.8)
        v = {"verdict": "confirmed" if e["score"] > 0.7 else "rejected", "confidence": e["score"],
             "reason": f"Synthetic verdict: {e['class_name']} visible in the event window."}
        e["verification"] = v
        return v

    def list_scenarios(self):
        return FAKE_SCENARIOS

    # ---- ingest ----
    def ingest(self, path, progress_cb):
        for i, stage in enumerate(["decode", "detect", "track", "embed", "write"]):
            time.sleep(0.15)
            progress_cb((i + 1) / 5, stage)
        self._ingested.add(Path(path).stem)

    # ---- alerts (synthetic) ----
    def _evidence_root(self):
        return self.cache

    def _alerts(self):
        if hasattr(self, "_alert_cache"):
            return self._alert_cache
        out = []
        for vid in list(self._paths())[:4]:
            for i, e in enumerate(self._gen_events(vid)[:2]):
                sc = FAKE_SCENARIOS[(len(out)) % len(FAKE_SCENARIOS)]
                aid = f"al-{vid}-{i}"
                out.append({"alert_id": aid, "scenario_id": sc["id"], "scenario_name": sc["name"],
                            "category": sc["category"], "env": sc["env"],
                            "status": "proxy" if len(out) % 3 == 2 else "implemented",
                            "video_id": vid, "video_path": e["video_path"], "start": e["start"], "end": e["end"],
                            "confidence": round(0.6 + (len(out) * 7 % 38) / 100, 2),
                            "vlm_reason": f"Synthetic: {e['class_name']} consistent with '{sc['name']}' in the window.",
                            "vlm_model": "fake-vlm", "bbox": e["bbox"], "evidence_paths": [],
                            "sheet_path": str(self.cache / f"sheet_{aid}.jpg"), "sources": ["fake"]})
        self._alert_cache = out
        for a in out:
            f = Path(a["sheet_path"])
            if not f.exists():
                fr = self._frame(a["video_id"], a["start"])
                if fr is not None:
                    fr = cv2.resize(fr, (480, int(480 * fr.shape[0] / fr.shape[1])))
                    cv2.imwrite(str(f), fr)
        return out

    # ---- images ----
    def _frame(self, vid, t):
        p = self.video_path(vid)
        cap = cv2.VideoCapture(p)
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        cap.release()
        return fr if ok else None

    def _img(self, key, fn):
        f = self.cache / f"{key}.jpg"
        if not f.exists():
            with self._lock:
                fr = fn()
                if fr is None:
                    return None
                fr = cv2.resize(fr, (480, int(480 * fr.shape[0] / fr.shape[1])))
                cv2.imwrite(str(f), fr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return str(f)

    def thumb(self, key):
        e = self.get_event(key)
        if e:
            return self._img("t_" + key, lambda: self._frame(e["video_id"], (e["start"] + e["end"]) / 2))
        if key in self._paths():
            return self._img("v_" + key, lambda: self._frame(key, self._probe(key, self._paths()[key])["duration"] / 3))
        return None

    def crop(self, event_id):
        e = self.get_event(event_id)
        if not e:
            return None

        def mk():
            fr = self._frame(e["video_id"], e["start"])
            if fr is None:
                return None
            H, W = fr.shape[:2]
            x1, y1, x2, y2 = e["bbox"]
            return fr[int(y1 * H):int(y2 * H), int(x1 * W):int(x2 * W)]
        return self._img("c_" + event_id, mk)
