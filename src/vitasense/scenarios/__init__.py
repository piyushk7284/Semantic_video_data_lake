"""Scenario detection + lightweight CLIP verification layer (no VLM).

    from vitasense.scenarios import detect, verify, list_scenarios, run_for_video
    cands = detect(6, "clip.mp4", tracklets=[], config={"max_seconds": 120})
    ver = verify(cands[0], evidence_dir="evidence/")
    alerts = run_for_video("clip.mp4", [6, 11])        # observations + detect + verify + merge into alerts.json

Old API (SCENARIOS, SCENARIO_ENGINE) stays in `scenarios.registry`.
"""
from __future__ import annotations

from .registry import SCENARIO_ENGINE, SCENARIOS  # noqa: F401  (backward compatible)
from .schema import Candidate, Verification  # noqa: F401
from .specs import SPECS
from . import enabled as _enabled
from . import verifier as _verifier
from .packs import PACKS, detectors_for, passes_for, scenarios_for_pack  # noqa: F401

_OBS_CACHE: dict = {}


def list_scenarios(env: str | None = None, include_hidden: bool = True) -> list[dict]:
    """UI-facing listing: id, name, env, category, status (implemented|proxy|disabled: implementation status),
    registry_status (validated|candidate|withdrawn|needs_revalidation), enabled (bool), needs, note.
    include_hidden=False returns only enabled (validated) scenarios."""
    out = []
    for sid, sp in SPECS.items():
        s = SCENARIOS[sid]
        if env and s["env"] != env:
            continue
        if not include_hidden and not _enabled.is_alerting(sid):
            continue
        out.append(dict(id=sid, name=s["name"], env=s["env"], category=s["category"], tag=s["tag"], badge=s["badge"],
                        status=sp.status, registry_status=_enabled.status(sid), enabled=_enabled.is_enabled(sid), unvalidated=_enabled.is_alert_unvalidated(sid) and not _enabled.is_enabled(sid),
                        registry_reason=_enabled.reason(sid), needs=list(sp.needs), note=sp.note,
                        rule=sp.rule.__name__, observation_passes=list(sp.passes)))
    return out


def _windows(tracklets, pad=2.0):
    w = []
    for t in tracklets or []:
        try:
            w.append((max(0.0, float(t["start_ts"]) - pad), float(t["end_ts"]) + pad))
        except Exception:
            continue
    return w or None


def get_observations(video_path: str, passes, config: dict, tracklets=None):
    """Build/extend a cached VideoObs with the model passes a scenario needs."""
    from . import observations as O
    fps = config.get("sample_fps", 2.0)
    ms = config.get("max_seconds")
    win = _windows(tracklets) if config.get("use_tracklet_windows") else None
    key = (str(video_path), fps, ms, bool(win))
    obs = config.get("obs") or _OBS_CACHE.get(key)
    if obs is None:
        obs = O.new_obs(str(video_path), fps, ms, win)
        _OBS_CACHE.clear()          # keep at most one video in memory
        _OBS_CACHE[key] = obs
    O.run_basic_pass(obs, ms, win)
    for p in passes:
        O.run_model_pass(obs, p, ms, win)
    return obs


def prepare_observations(video_path: str, config: dict | None = None, cache_dir: str | None = None,
                         cpu_kinds=(), timings: dict | None = None, passes=None):
    """Build (or load from `cache_dir`, keyed by video content hash) EVERY observation the rules need with a
    single decode of the video, and install it in the in-memory cache so detect() never re-decodes/re-infers.
    Audio analysis + gunshot detection (CPU) run in a helper process concurrently with the GPU passes.
    `passes` (default: every pass + audio) restricts the work to the passes a scenario subset needs
    (see packs.passes_for); a cache built with ALL passes is always reusable for any subset."""
    import time
    from . import candidates as CD, observations as O
    cfg = config or {}
    fps, ms = cfg.get("sample_fps", 2.0), cfg.get("max_seconds")
    key = (str(video_path), fps, ms, False)
    t0 = time.time()
    want = None if passes is None else set(passes)
    model_passes = list(O.ALL_PASSES) if want is None else [p for p in O.MODEL_SPECS if p in want]
    want_audio = want is None or "audio" in want
    cpath = None
    obs = None
    if cache_dir and not ms:
        full = O.obs_cache_path(cache_dir, video_path, fps)
        cpath = full if want is None else O.obs_cache_path(cache_dir, video_path, fps, tuple(sorted(model_passes)) + (("audio",) if want_audio else ()))
        for cand_path in dict.fromkeys([full, cpath]):       # the full cache serves every subset
            if cand_path.exists():
                obs = O.load_obs(cand_path, video_path)
                if obs is not None:
                    break
    cached = obs is not None
    if obs is None:
        obs = O.new_obs(str(video_path), fps, ms, None)
        side: dict = {}
        pool = fut = None
        try:   # CPU side detectors in a helper process: measured faster than threads (GIL + CPU contention)
            if not want_audio:
                raise RuntimeError("audio not needed")
            import concurrent.futures as cf
            import multiprocessing as mp
            pool = cf.ProcessPoolExecutor(1, mp_context=mp.get_context("spawn"))
            fut = pool.submit(CD.side_worker, str(video_path))
        except Exception:
            pool = fut = None
        O.run_shared_pass(obs, model_passes, ms, None, cpu_kinds=cpu_kinds)
        t_gpu = time.time() - t0
        side = fut.result() if fut is not None else (CD.side_worker(str(video_path)) if want_audio else {})
        if pool is not None:
            pool.shutdown()
        obs.extras.update(side)
        if timings is not None:
            timings["shared_pass_s"] = round(t_gpu, 1)
        if cpath:
            O.save_obs(obs, cpath)
    if timings is not None:
        timings.update(cached=cached, total_s=round(time.time() - t0, 1))
    _OBS_CACHE.clear()
    _OBS_CACHE[key] = obs
    return obs


def detect(scenario_id: int, video_path: str, tracklets=None, config: dict | None = None,
           include_candidates: bool = False, include_flags: bool = False) -> list[Candidate]:
    """Stage 1. Cheap candidate generation for one scenario. `tracklets` (lake rows) are only used to
    restrict sampling windows when config['use_tracklet_windows'] is true; trajectories are recomputed
    because lake tracklets keep start/end/last_box only.

    config keys (all optional): roi=[[x,y]..] normalised polygon, line=[[x,y],[x,y]], lane_direction=[dx,dy],
    danger_roi, slots=[polygon..], px_per_meter, speed_limit_kmh, sample_fps (2), max_seconds, night_lum,
    plus any rule threshold (loiter_sec, abandon_sec, min_count, ...). `obs` may inject a prebuilt VideoObs.
    """
    sp = SPECS.get(int(scenario_id))
    if sp is None:
        raise KeyError(f"unknown scenario {scenario_id}")
    if not (_enabled.is_enabled(scenario_id, include_candidates) or _enabled.is_alert_unvalidated(scenario_id) or (include_flags and _enabled.is_flag_tier(scenario_id))):   # registry gate (flag-tier ids emit labelled flags only, opt-in)
        return []
    cfg = {**sp.defaults, **(config or {})}
    obs = get_observations(video_path, sp.passes, cfg, tracklets)
    cands = sp.rule(obs, cfg, int(scenario_id))
    for c in cands:
        c.meta.setdefault("status", sp.status)
    return sorted(cands, key=lambda c: -c.score)[: cfg.get("max_candidates", 10)]


def verify(candidate: Candidate, evidence_dir: str | None = None, cache_dir: str | None = None) -> Verification:
    """Stage 2. Lightweight verifier (persistence -> evidence -> specialist agreement -> CLIP margin / probe).
    Evidence frames are saved under `evidence_dir`; embeddings are cached in `cache_dir` when given."""
    import tempfile
    ev = evidence_dir or str(__import__("pathlib").Path(tempfile.gettempdir()) / "scenario_evidence")
    return _verifier.verify_candidate(candidate, ev, _verifier.EmbCache(cache_dir))


def detect_and_verify(scenario_id, video_path, tracklets=None, config=None, evidence_dir=None, max_verify=3):
    """Convenience: returns [(Candidate, Verification|None)] verifying the top `max_verify` candidates."""
    out = []
    for i, c in enumerate(detect(scenario_id, video_path, tracklets, config)):
        out.append((c, verify(c, evidence_dir) if i < max_verify else None))
    return out


# ───────────────────────── per-video orchestration (public API) ─────────────────────────
from vitasense import tuning as _tuning

_T = _tuning.section("alerts")      # thresholds: vitasense/tuning.json
MIN_ALERT_CONF = _T["min_alert_conf"]   # the verifier's per-scenario threshold is the gate; no extra global floor
TOP_K_CANDIDATES = _T["top_k_candidates"]


def _alert_id(video: str, sid: int, d: dict) -> str:
    import hashlib
    import json
    return f"{video}|{sid}|" + hashlib.sha1(json.dumps([d["start_ts"], d["end_ts"]]).encode()).hexdigest()[:8]


def _jdefault(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def _read_list(p) -> list:
    import json
    try:
        v = json.loads(open(p).read())
        return v if isinstance(v, list) else []
    except Exception:
        return []


def _write_atomic(p, obj) -> None:
    import json
    import os
    tmp = f"{p}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_jdefault)
    os.replace(tmp, p)


def run_for_video(video_path: str, scenario_ids, progress_cb=None, db_dir: str | None = None, config: dict | None = None,
                  include_candidates: bool = False, tags=None, write: bool = True) -> list[dict]:
    """observations (only the passes `scenario_ids` need) -> rules -> verifier -> alerts for ONE video.

    Returns the alert records for this video (verified ones). When `write` is true they replace this video's entries
    in `<db_dir>/alerts.json`, and the rejected/uncertain candidates (with verifier scores/reasons) replace this
    video's entries in `<db_dir>/audit_rejected.json` (atomic writes; other videos untouched). db_dir defaults to
    $VITASENSE_LAKE_DB / 'demo_lancedb'. Only enabled (validated) scenarios run unless
    include_candidates (validation runs). progress_cb(stage: str, fraction: float, message: str) is optional."""
    import gc
    import os
    from pathlib import Path
    from vitasense.alerts import merge_alerts
    from vitasense.alerts.boxes import alert_fields
    video_path = str(Path(video_path).resolve())
    name = Path(video_path).name
    cb = progress_cb or (lambda *a, **k: None)
    ids = [int(i) for i in dict.fromkeys(scenario_ids or [])]
    ids = [i for i in ids if i in SPECS and (_enabled.is_enabled(i, include_candidates) or _enabled.is_alert_unvalidated(i) or _enabled.is_flag_tier(i)) and SPECS[i].status in ("implemented", "proxy")]
    db = Path(db_dir or os.environ.get("VITASENSE_LAKE_DB") or "demo_lancedb")
    evid = db / "alerts_evidence"
    if not ids:
        cb("done", 1.0, "no enabled scenarios selected")
        if write:
            _merge_store(db, name, [], [], [])
        return []
    cb("observe", 0.0, f"preparing observations ({', '.join(sorted(passes_for(ids)))})")
    from . import observations as O
    cands: dict = {}
    by_fps: dict = {}        # scenarios sample at their own rate (fall needs ~6 fps: the whole fall lasts < 1 s); one decode per rate
    for sid in ids:
        by_fps.setdefault(float((config or {}).get("sample_fps") or SPECS[sid].defaults.get("sample_fps", 2.0)), []).append(sid)
    n = 0
    for fps, group in by_fps.items():
        gcfg = {"clip_cache": str(db / "clip_cache"), **(config or {}), "sample_fps": fps}
        prepare_observations(video_path, gcfg, cache_dir=str(db / "obs_cache"), passes=passes_for(group))
        for sid in group:
            cb("detect", 0.25 + 0.35 * n / len(ids), f"scenario {sid}")
            n += 1
            try:
                cands[sid] = detect(sid, video_path, None, gcfg, include_candidates=include_candidates, include_flags=True)[:TOP_K_CANDIDATES]
            except Exception as e:
                cb("detect", 0.25 + 0.35 * n / len(ids), f"scenario {sid} failed: {e}")
                cands[sid] = []
    O.free_models()
    gc.collect()
    evid.mkdir(parents=True, exist_ok=True)
    cache = _verifier.EmbCache(str(db / "verifier_cache"))
    alerts, rejected, flags = [], [], []
    todo = [(sid, c) for sid, cs in cands.items() for c in cs]
    for n, (sid, c) in enumerate(todo):
        cb("verify", 0.6 + 0.4 * n / max(1, len(todo)), f"verifying scenario {sid} [{c.start_ts:.0f}s-{c.end_ts:.0f}s]")
        v = _verifier.verify_candidate(c, str(evid), cache)
        d = c.to_dict()
        m = SCENARIOS[sid]
        rec = dict(alert_id=_alert_id(name, sid, d), scenario_id=sid, scenario_name=m["name"], category=m["category"], env=m["env"],
                   status=SPECS[sid].status, video_id=name, video_path=video_path, start=round(d["start_ts"], 2), end=round(d["end_ts"], 2),
                   confidence=float(v.confidence), verifier_score=float(v.confidence), verifier_threshold=float(v.threshold),
                   verifier_method=v.method, verifier_reason=v.reason, vlm_reason=v.reason,   # vlm_reason: legacy alias for old UI readers
                   verifier_scores=v.scores, **alert_fields(d), evidence_paths=v.evidence_paths, sheet_path="",
                   sources="rule+verifier", rule_reason=d.get("reason", ""), rule_score=d.get("score"), verdict=v.verdict,
                   tags=list(tags or []), mapped=True)
        rec["unvalidated"] = not _enabled.is_enabled(sid)   # alert allowed by "alert_unvalidated": shown with an Unvalidated badge
        rec["flag_tier"] = c.meta.get("tier") if v.verdict == "flag" else None
        rec["label"] = c.meta.get("flag_label")
        (alerts if v.verdict == "yes" else flags if v.verdict == "flag" else rejected).append(rec)
    cache.flush()
    _verifier.unload()
    alerts = merge_alerts(alerts)
    if write:
        _merge_store(db, name, alerts, rejected, flags)
    cb("done", 1.0, f"{len(alerts)} alerts, {len(flags)} flags, {len(rejected)} rejected")
    return alerts


def _merge_store(db, name: str, alerts: list[dict], rejected: list[dict], flags: list[dict] | None = None) -> None:
    """Replace this video's entries in alerts.json / audit_rejected.json (atomic; other videos untouched)."""
    db.mkdir(parents=True, exist_ok=True)
    for fn, new in (("alerts.json", alerts), ("audit_rejected.json", rejected), ("flags.json", flags or [])):
        p = db / fn
        keep = [a for a in _read_list(p) if str(a.get("video_id")) != name]
        _write_atomic(p, keep + new)
