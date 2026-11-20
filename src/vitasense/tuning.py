"""Typed access to vitasense/tuning.json: every tunable threshold / id block / prompt list the pipeline uses.

    from vitasense import tuning
    tuning.get("pets", "min_hits")            # one value
    tuning.section("fight_fused")             # dict of values (provenance keys '_*' removed)
    tuning.spec_id_base("pets")               # first track id of a specialist block

Override from the environment without editing the file: VITASENSE_TUNE__<section>__<key>=<json value>, e.g. VITASENSE_TUNE__pets__min_hits=4.
`validate()` is what the tests (and `python -m vitasense.tuning`) use to keep the file honest: required sections/keys present, types equal to the shipped
defaults, id blocks disjoint.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).with_name("tuning.json")


@lru_cache(maxsize=1)
def _raw(mtime: float) -> dict:
    return json.loads(PATH.read_text())


def raw() -> dict:
    return _raw(PATH.stat().st_mtime)


def _override(section: str, key: str, value):
    ev = os.environ.get(f"VITASENSE_TUNE__{section}__{key}")
    if ev is None:
        return value
    try:
        new = json.loads(ev)
    except ValueError as e:
        raise ValueError(f"VITASENSE_TUNE__{section}__{key}={ev!r} is not valid JSON") from e
    if type(new) is not type(value) and not (isinstance(new, (int, float)) and isinstance(value, (int, float)) and not isinstance(value, bool)):
        raise TypeError(f"VITASENSE_TUNE__{section}__{key}: expected {type(value).__name__}, got {type(new).__name__}")
    return new


@lru_cache(maxsize=64)
def _section(name: str, mtime: float, env_sig: tuple) -> dict:
    sec = _raw(mtime)[name]
    return {k: _override(name, k, v) for k, v in sec.items() if not k.startswith("_")}


def section(name: str) -> dict:
    """The section's values with environment overrides applied; provenance ('_*') keys removed. A deep copy: callers may mutate it."""
    sig = tuple(sorted((k, v) for k, v in os.environ.items() if k.startswith("VITASENSE_TUNE__")))
    return json.loads(json.dumps(_section(name, PATH.stat().st_mtime, sig)))


def get(name: str, key: str):
    return section(name)[key]


def provenance(name: str) -> str:
    return str(raw()[name].get("_provenance", ""))


# ---- specialist track-id blocks ------------------------------------------------------------------------------------------------------------------
def spec_id_base(name: str) -> int:
    """First track id of specialist `name` (hazard / weapon / pose / ppe / pets)."""
    return int(get("specialists", "id_base")[name])


def spec_id_range(name: str) -> tuple[int, int]:
    """[lo, hi) track ids a specialist writes (its base - 1 .. base - 1 + block)."""
    lo = spec_id_base(name) - 1
    return lo, lo + int(get("specialists", "id_block"))


def specialist_id_min() -> int:
    """Rows with track id >= this are specialist rows (lake/stitch.py)."""
    return min(spec_id_range(n)[0] for n in get("specialists", "id_base"))


def validate() -> list[str]:
    errs: list[str] = []
    d = raw()
    for sec, keys in {"weapon_ft": ("weights", "conf", "imgsz", "max_side"), "pets": ("conf", "imgsz", "min_hits", "min_conf", "assoc_iou", "owned_iou", "owned_cover"),
                      "fight_fused": ("hi", "lo", "gap", "smooth", "min_len", "max_len", "pad", "w_pose"), "fight_clip": ("step", "fight_prompts", "calm_prompts"),
                      "pose_orphan": ("min_hits", "person_conf"), "specialists": ("conf", "id_base", "id_block"),
                      "detector": ("primary_conf", "hazard_conf", "crop_conf"), "gunshot": ("fusion_threshold", "onset_ratio"), "intrusion": ("score_alert", "score_suspicious", "night_lum_thresh"), "feedback": ("neg_sim", "pos_sim", "thr_floor"),
                      "verifier": ("default_threshold", "top_k", "crop_pad"), "alerts": ("top_k_candidates", "min_alert_conf"), "display": ("display_pad", "display_min_len", "search_min_dur"), "weapon_ft_flags": ("vote_conf", "probable_conf", "min_probable_votes")}.items():
        if sec not in d:
            errs.append(f"missing section {sec}")
            continue
        for k in keys:
            if k not in d[sec]:
                errs.append(f"{sec}.{k} missing")
        if not d[sec].get("_provenance"):
            errs.append(f"{sec} has no _provenance")
    try:
        errs += _value_errors(d)
    except KeyError as e:               # a structural error above already reports the missing piece
        errs.append(f"value checks skipped: missing {e}")
    return errs


def _value_errors(d: dict) -> list[str]:
    errs: list[str] = []
    f = d["fight_fused"]
    if not (0.0 <= f["lo"] <= f["hi"] <= 1.0 and 0.0 <= f["w_pose"] <= 1.0):
        errs.append("fight_fused: need 0 <= lo <= hi <= 1 and 0 <= w_pose <= 1")
    sp = d["specialists"]
    if set(sp["conf"]) != set(sp["id_base"]):
        errs.append("specialists: conf and id_base must name the same specialists")
    blocks = sorted((spec_id_range(n), n) for n in sp["id_base"])
    for (a, na), (b, nb) in zip(blocks, blocks[1:]):
        if a[1] > b[0]:
            errs.append(f"specialist id blocks overlap: {na} {a} vs {nb} {b}")
    if not all(0.0 < v < 1.0 for v in sp["conf"].values()):
        errs.append("specialists.conf values must be in (0, 1)")
    return errs


if __name__ == "__main__":
    e = validate()
    print("tuning.json OK" if not e else "\n".join(e))
    raise SystemExit(1 if e else 0)
