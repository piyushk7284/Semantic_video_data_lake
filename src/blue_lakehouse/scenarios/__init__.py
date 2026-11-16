"""Scenario detection + VLM verification layer.

    from blue_lakehouse.scenarios import detect, verify, list_scenarios, AgentQueryVLMClient
    cands = detect(6, "clip.mp4", tracklets=[], config={"max_seconds": 120})
    ver = verify(cands[0], AgentQueryVLMClient())

Old API (SCENARIOS, SCENARIO_ENGINE) stays in `scenarios.registry`.
"""
from __future__ import annotations

from .registry import SCENARIO_ENGINE, SCENARIOS  # noqa: F401  (backward compatible)
from .schema import Candidate, Verification, VLMClient  # noqa: F401
from .specs import SPECS
from . import enabled as _enabled
from . import verify as _verify
from .verify import AgentQueryVLMClient, parse_verdict, build_prompt, make_contact_sheet  # noqa: F401

_OBS_CACHE: dict = {}


def list_scenarios(env: str | None = None, include_hidden: bool = True) -> list[dict]:
    """UI-facing listing: id, name, env, category, status (implemented|proxy|disabled: implementation status),
    registry_status (validated|candidate|withdrawn|needs_revalidation), enabled (bool), needs, note, vlm_scope.
    include_hidden=False returns only enabled (validated) scenarios."""
    out = []
    for sid, sp in SPECS.items():
        s = SCENARIOS[sid]
        if env and s["env"] != env:
            continue
        if not include_hidden and not _enabled.is_enabled(sid):
            continue
        out.append(dict(id=sid, name=s["name"], env=s["env"], category=s["category"], tag=s["tag"], badge=s["badge"],
                        status=sp.status, registry_status=_enabled.status(sid), enabled=_enabled.is_enabled(sid),
                        registry_reason=_enabled.reason(sid), needs=list(sp.needs), note=sp.note, vlm_scope=sp.scope,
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
                         cpu_kinds=(), timings: dict | None = None):
    """Build (or load from `cache_dir`, keyed by video content hash) EVERY observation the rules need with a
    single decode of the video, and install it in the in-memory cache so detect() never re-decodes/re-infers.
    Audio analysis + gunshot detection (CPU) run in a helper process concurrently with the GPU passes."""
    import time
    from . import candidates as CD, observations as O
    cfg = config or {}
    fps, ms = cfg.get("sample_fps", 2.0), cfg.get("max_seconds")
    key = (str(video_path), fps, ms, False)
    t0 = time.time()
    cpath = O.obs_cache_path(cache_dir, video_path, fps) if cache_dir and not ms else None
    obs = O.load_obs(cpath, video_path) if cpath and cpath.exists() else None
    cached = obs is not None
    if obs is None:
        obs = O.new_obs(str(video_path), fps, ms, None)
        side: dict = {}
        pool = fut = None
        try:   # CPU side detectors in a helper process: measured faster than threads (GIL + CPU contention)
            import concurrent.futures as cf
            import multiprocessing as mp
            pool = cf.ProcessPoolExecutor(1, mp_context=mp.get_context("spawn"))
            fut = pool.submit(CD.side_worker, str(video_path))
        except Exception:
            pool = fut = None
        O.run_shared_pass(obs, O.ALL_PASSES, ms, None, cpu_kinds=cpu_kinds)
        t_gpu = time.time() - t0
        side = fut.result() if fut is not None else CD.side_worker(str(video_path))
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
           include_candidates: bool = False) -> list[Candidate]:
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
    if not _enabled.is_enabled(scenario_id, include_candidates):   # registry gate: candidates only for validation runs
        return []
    cfg = {**sp.defaults, **(config or {})}
    obs = get_observations(video_path, sp.passes, cfg, tracklets)
    cands = sp.rule(obs, cfg, int(scenario_id))
    for c in cands:
        c.meta.setdefault("status", sp.status)
    return sorted(cands, key=lambda c: -c.score)[: cfg.get("max_candidates", 10)]


def verify(candidate: Candidate, vlm_client: VLMClient, config: dict | None = None) -> Verification:
    """Stage 2. Contact-sheet the candidate's evidence frames and ask the VLM the scenario question."""
    cfg = config or {}
    sp = SPECS[candidate.scenario_id]
    return _verify.verify(candidate, vlm_client, scope=sp.scope, out_dir=cfg.get("evidence_dir"),
                          crop=cfg.get("crop", candidate.scenario_id not in (11, 45, 12, 38, 46, 47, 49, 50, 17)))


def detect_and_verify(scenario_id, video_path, tracklets=None, config=None, vlm_client=None, max_verify=3):
    """Convenience: returns [(Candidate, Verification|None)] verifying the top `max_verify` candidates."""
    out = []
    for i, c in enumerate(detect(scenario_id, video_path, tracklets, config)):
        out.append((c, verify(c, vlm_client, config) if vlm_client is not None and i < max_verify else None))
    return out
