"""The ONLY module that knows about the lake. Adapts lake.service (contract below)
to what server.py needs. Set BLUE_WEB_FAKE=1 for the model-free FakeBackend.

Expected service contract (adapt names in RealBackend when service.py lands):
  search(query, video_id=None, min_rel=..., limit=..., verify=False) -> list[event dict]
  list_videos() ; ingest(path, progress_cb) ; get_event(event_id) ; verify_event(event_id)
Backend interface used by server.py:
  list_videos, video_path, search, get_event, verify_event, list_scenarios,
  ingest(path, progress_cb(frac, msg)), register_upload(path)->video_id,
  thumb(video_id|event_id)->file|None, crop(event_id)->file|None
"""
from __future__ import annotations

import os
from pathlib import Path


def db_dir() -> Path:
    return Path(os.environ.get("BLUE_LAKE_DB") or "demo_lancedb")


def safe_under(path, root) -> str | None:
    """Return resolved path only if it is an existing file inside root (no traversal/symlink escape)."""
    try:
        r = Path(root).resolve()
        p = Path(path).resolve()
        if p.is_file() and (p == r or r in p.parents):
            return str(p)
    except (OSError, ValueError, TypeError):
        pass
    return None


def load_alerts_safe() -> list[dict]:
    """Lazy import of blue_lakehouse.alerts; tolerate absence / empty / corrupt file."""
    try:
        from blue_lakehouse.alerts import load_alerts
        return list(load_alerts() or [])
    except Exception:  # noqa: BLE001
        return []


def summarize_alerts(alerts: list[dict]) -> dict:
    by_sc: dict = {}
    by_cat: dict = {}
    for a in alerts:
        k = (a.get("scenario_id"), a.get("scenario_name"))
        d = by_sc.setdefault(k, {"scenario_id": a.get("scenario_id"), "scenario_name": a.get("scenario_name"),
                                 "category": a.get("category"), "env": a.get("env"),
                                 "status": a.get("status"), "count": 0})
        d["count"] += 1
        by_cat[a.get("category")] = by_cat.get(a.get("category"), 0) + 1
    return {"total": len(alerts),
            "by_scenario": sorted(by_sc.values(), key=lambda d: (-d["count"], str(d["scenario_name"]))),
            "by_category": [{"category": c, "count": n} for c, n in sorted(by_cat.items(), key=lambda x: (-x[1], str(x[0])))]}


def filter_alerts(alerts, scenario_id=None, env=None, video_id=None) -> list[dict]:
    out = [a for a in alerts
           if (scenario_id in (None, "") or str(a.get("scenario_id")) == str(scenario_id))
           and (not env or a.get("env") == env)
           and (not video_id or a.get("video_id") == video_id)]
    out.sort(key=lambda a: (-(a.get("confidence") or 0), a.get("video_id") or "", a.get("start") or 0))
    return out


class AlertsMixin:
    """list_alerts / alerts_summary / evidence on top of self._alerts()."""

    def list_alerts(self, scenario_id=None, env=None, video_id=None):
        return filter_alerts(self._alerts(), scenario_id, env, video_id)

    def alerts_summary(self):
        return summarize_alerts(self._alerts())

    def _evidence_root(self):
        return db_dir()

    def evidence(self, alert_id):
        for a in self._alerts():
            if str(a.get("alert_id")) == str(alert_id):
                root = self._evidence_root()
                for key in ("sheet_path", None):
                    cands = [a.get("sheet_path")] if key else list(a.get("evidence_paths") or [])
                    for c in cands:
                        if not c:
                            continue
                        c = Path(c)
                        for base in ([c] if c.is_absolute() else [c, root / c]):
                            ok = safe_under(base, root)
                            if ok:
                                return ok
        return None


class RealBackend(AlertsMixin):
    name = "real"

    def __init__(self):
        from blue_lakehouse.lake import service  # heavy; created once in lifespan
        self.svc = service
        self._events: dict[str, dict] = {}

    _EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

    def _scan_dirs(self):
        dirs = os.environ.get("BLUE_WEB_VIDEO_DIRS", "demo_dataset:demo_videos_hq:sample_videos_demo:uploaded_videos")
        for d in dirs.split(":"):
            p = Path(d)
            if p.is_dir():
                yield from self._walk(p, 0)

    def _walk(self, p, depth, max_depth=2):
        """Bounded recursion (depth<=2) so huge trees are never crawled."""
        try:
            items = sorted(p.iterdir())
        except OSError:
            return
        for f in items:
            if f.is_file() and f.suffix.lower() in self._EXTS:
                yield f
            elif f.is_dir() and depth < max_depth and not f.name.startswith("."):
                yield from self._walk(f, depth + 1, max_depth)

    def _alerts(self):
        return load_alerts_safe()

    def list_videos(self):
        """Indexed lake videos merged with not-yet-ingested files from the demo dirs."""
        from blue_lakehouse.lake.ids import make_video_id
        out, seen = [], set()
        only = os.environ.get("BLUE_WEB_ONLY_INGESTED") == "1"
        scanned = {f.name: str(f) for f in self._scan_dirs()}
        for v in self.svc.list_videos():
            vid = v["video_id"]
            seen.add(vid)
            path = v.get("video_path") or v.get("path")
            if (not path or not os.path.exists(path)) and vid in scanned:
                path = scanned[vid]
            out.append({"video_id": vid, "name": Path(path).name if path else vid, "path": path,
                        "duration": v.get("duration", 0), "indexed": True,
                        "n_events": v.get("n_events", 0), "events": [],
                        "thumb_path": v.get("thumb_path", "")})
        for f in ([] if only else self._scan_dirs()):
            vid = make_video_id(str(f))
            if vid in seen:
                continue
            seen.add(vid)
            out.append({"video_id": vid, "name": f.name, "path": str(f), "duration": 0,
                        "indexed": False, "n_events": 0, "events": []})
        self._vids = {v["video_id"]: v for v in out}
        return out

    def video_path(self, video_id):
        if video_id not in getattr(self, "_vids", {}):
            self.list_videos()
        v = self._vids.get(video_id)
        if v and v.get("path") and os.path.exists(v["path"]):
            return v["path"]
        for a in self._alerts():  # alerts carry their own video_path
            if a.get("video_id") == video_id and a.get("video_path") and os.path.exists(a["video_path"]):
                return a["video_path"]
        return v and v.get("path")

    def search(self, query, video_id=None, min_rel=0.0, limit=50, verify=False):
        res = self.svc.search(query, video_id=video_id, min_rel=min_rel, limit=limit, verify=verify)
        for e in res:
            self._events[e["event_id"]] = e
        return res

    def get_event(self, event_id):
        return self._events.get(event_id) or self.svc.get_event(event_id)

    def verify_event(self, event_id):
        return self.svc.verify_event(event_id)

    def list_scenarios(self):
        from blue_lakehouse import scenarios
        out = []
        for s in scenarios.list_scenarios():
            out.append({"id": s.get("id"), "name": s.get("name"), "category": s.get("category"),
                        "env": s.get("env"), "status": s.get("status", "ready"),
                        "query": s.get("query") or (s.get("keywords") or [s.get("name")])[0]})
        return out

    def ingest(self, path, progress_cb):
        def adapt(info):
            tot = float(info.get("total_sec") or 0) or 1.0
            frac = 1.0 if info.get("is_last") else min(0.99, float(info.get("done_sec", 0)) / tot)
            progress_cb(frac, f"chunk {info.get('chunk_idx', 0)} · {info.get('done_sec', 0):.0f}/{tot:.0f}s")
        return self.svc.ingest(path, adapt)

    def register_upload(self, path):
        from blue_lakehouse.lake.ids import make_video_id
        return make_video_id(str(path))

    def thumb(self, key):
        e = self.get_event(key) if key in self._events else None
        if e and e.get("thumb_path") and os.path.exists(e["thumb_path"]):
            return e["thumb_path"]
        v = getattr(self, "_vids", {}).get(key)
        if not v:
            return None
        if v.get("thumb_path") and os.path.exists(v["thumb_path"]):
            return v["thumb_path"]
        out = Path(os.environ.get("BLUE_WEB_CACHE", "/tmp/blue_web_thumbs")) / (key + ".jpg")
        if not out.exists():
            import cv2
            cap = cv2.VideoCapture(v["path"])
            n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, n * 0.1)
            ok, fr = cap.read()
            cap.release()
            if not ok:
                return None
            h, w = fr.shape[:2]
            fr = cv2.resize(fr, (320, int(320 * h / w)))
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), fr)
        return str(out)

    def crop(self, event_id):
        e = self.get_event(event_id)
        p = e and e.get("crop_path")
        return p if p and os.path.exists(p) else None


def make_backend():
    if os.environ.get("BLUE_WEB_FAKE") == "1":
        from .fake_backend import FakeBackend
        return FakeBackend()
    return RealBackend()
