"""'Run stranger check' backend: scenario 3 for ONE source against its linked gallery.

Reuses cached person tracks (demo_lancedb/obs_cache, else a COCO-only pass), runs the identity resolver
(rules_stranger), and writes
  * <db>/alerts.json            stranger alerts for this video (previous scenario-3 alerts of the video replaced; other
                                alerts untouched). While scenario 3 is 'candidate' in enabled.json the alert loader hides
                                them (registry gate) - they show in the 'Stranger check' panel instead.
  * <db>/audit_unidentified.json  tracks the resolver could NOT decide (no usable face): never alerted
  * <gallery root>/_runs/<video>.json  every track decision (known/stranger/unresolved) + evidence crops, for the UI
Crops contain faces: they stay under the local gallery root, not in the shared db dir.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2

SID = 3


def _atomic(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(p)


def _read(p: Path) -> list:
    try:
        d = json.loads(p.read_text())
        return d if isinstance(d, list) else []
    except (OSError, ValueError):
        return []


def runs_path(video_id: str) -> Path:
    from vitasense.lake import gallery as G
    return G.root() / "_runs" / f"{Path(video_id).stem}.json"


def load_run(video_id: str) -> dict | None:
    try:
        return json.loads(runs_path(video_id).read_text())
    except (OSError, ValueError):
        return None


def _obs(video_path: str, cache_dir: str | None):
    from vitasense import scenarios as S
    from . import observations as O
    if cache_dir:
        cp = O.obs_cache_path(cache_dir, video_path, 2.0)
        if cp.exists():
            obs = O.load_obs(cp, video_path)
            if obs is not None:
                return obs
    return S.get_observations(video_path, ["coco"], {"sample_fps": 2.0})


KNOWN_SID = 52


def _is_known(c) -> bool:
    return str((c.meta.get("identity") or {}).get("label", "")).startswith("known")


def alert_record(c, video_id: str, video_path: str, meta: dict, sid: int = SID) -> dict:
    from vitasense.alerts.boxes import alert_fields
    d = c.to_dict()
    m = d["meta"]
    rec = dict(alert_id=f"{video_id}|{sid}|t{c.track_ids[0] if c.track_ids else 0}_{int(c.start_ts)}", scenario_id=sid,
               scenario_name=meta["name"], category=meta["category"], env=meta["env"], status="implemented",
               video_id=video_id, video_path=video_path, start=round(c.start_ts, 2), end=round(c.end_ts, 2),
               confidence=float(c.score), verifier_reason=c.reason, vlm_reason=c.reason, verifier_method="specialist(identity)",
               verifier_score=float(c.score), **alert_fields(d),
               evidence_paths=list(m.get("evidence_crops") or []), sheet_path="", sources="rule(identity)",
               rule_reason=c.reason, rule_score=c.score, verdict="yes", tags=[], mapped=True,
               identity=m.get("identity"), face_box=m.get("face_box"), gallery=m.get("gallery"))
    rec.update(bbox_source="detector", bbox_note="person box from the tracked detector at the best-face frame")
    return rec


def run_check(video_path: str, video_id: str | None = None, gallery: str | None = None, db_dir: str | None = None,
              cache_dir: str | None = None, config: dict | None = None, progress=None) -> dict:
    """Returns the run summary (also stored). Raises ValueError if there is no gallery with people."""
    from vitasense import scenarios as S
    from vitasense.alerts import db_dir as _db, merge_alerts
    from vitasense.alerts.boxes import ensure_bbox
    from vitasense.lake import gallery as G
    from . import enabled as E
    video_id = video_id or Path(video_path).name
    gallery = gallery or G.gallery_for(video_id)
    if not gallery or not G.n_people(gallery):
        raise ValueError("Add known people to enable stranger alerts")
    db = Path(db_dir) if db_dir else _db()
    cache_dir = cache_dir if cache_dir is not None else str(db / "obs_cache")
    if progress:
        progress(0.1, "loading person tracks")
    obs = _obs(video_path, cache_dir)
    ev_dir = runs_path(video_id).with_suffix("")
    report: list = []
    cfg = {**(config or {}), "gallery": gallery, "obs": obs, "evidence_dir": str(ev_dir), "report": report, "with_known": True}
    if progress:
        progress(0.3, "matching faces")
    cands = S.detect(SID, video_path, None, cfg, include_candidates=True)
    meta, meta_k = S.SCENARIOS[SID], S.SCENARIOS[KNOWN_SID]
    # one face pass, two scenarios: strangers -> 3, enrolled people -> 52 (calibrated match probability in identity['prob'];
    # unresolved tracks never become candidates)
    new = [ensure_bbox(alert_record(c, video_id, video_path, meta_k if _is_known(c) else meta, KNOWN_SID if _is_known(c) else SID)) for c in cands]
    cur = [a for a in _read(db / "alerts.json") if not (int(a.get("scenario_id", -1)) in (SID, KNOWN_SID) and a.get("video_id") == video_id)]
    if E.is_enabled(SID):      # validated: normal merge path (3 s gap merge per video/scenario); one alert per known person is kept as is
        new = merge_alerts([a for a in new if a["scenario_id"] == SID]) + [a for a in new if a["scenario_id"] == KNOWN_SID]
    _atomic(db / "alerts.json", cur + new)
    unid = [r for r in report if r["label"] == "unresolved"]
    other = [a for a in _read(db / "audit_unidentified.json") if a.get("video_id") != video_id]
    _atomic(db / "audit_unidentified.json", other + [dict(video_id=video_id, scenario_id=SID, **{k: r[k] for k in ("track_id", "start", "end", "why", "n_good", "n_frames")}) for r in unid])
    summary = dict(video_id=video_id, gallery=gallery, ts=time.time(), registry_status=E.status(SID),
                   n_tracks=len(report), n_stranger=sum(r["label"] in ("stranger", "stranger_unverified") for r in report),
                   n_known=sum(r["label"].startswith("known") for r in report), n_unresolved=len(unid),
                   tracks=report, alerts=[{k: a[k] for k in ("alert_id", "start", "end", "confidence", "bbox", "evidence_paths", "identity", "verifier_reason")} for a in new])
    _atomic(runs_path(video_id), summary)
    if progress:
        progress(1.0, "done")
    return summary


def person_candidates(video_path: str, cache_dir: str | None = None, n: int = 12, out_dir: str | None = None) -> list[dict]:
    """Largest person tracks of the source with a crop each (UI 'pick a person from this video')."""
    from . import rules_stranger as R
    obs = _obs(video_path, cache_dir)
    tr = {t: v for t, v in obs.tracks("coco", {"person"}).items() if t >= 0 and len(v) >= 3}
    picks = {t: R.pick_frames(v, 1, 1.0, 0.1) for t, v in tr.items()}
    picks = {t: p[0] for t, p in picks.items() if p}
    order = sorted(picks, key=lambda t: -(picks[t].w * picks[t].h))[:n]
    frames = R.read_frames(video_path, [picks[t].t for t in order])
    out = []
    od = Path(out_dir) if out_dir else None
    for t in order:
        d, fr = picks[t], frames.get(picks[t].t)
        if fr is None:
            continue
        H, W = fr.shape[:2]
        crop = fr[int(d.box[1] * H):int(d.box[3] * H), int(d.box[0] * W):int(d.box[2] * W)]
        if crop.size == 0:
            continue
        p = None
        if od:
            od.mkdir(parents=True, exist_ok=True)
            p = str(od / f"cand_t{t}.jpg")
            cv2.imwrite(p, crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        out.append(dict(track=int(t), t=float(d.t), start=float(tr[t][0].t), end=float(tr[t][-1].t), crop_path=p, crop=crop))
    return out
