"""Class groups (lake/taxonomy.json): animals, pets, handheld items, look-alike classes... One definition for ingest, search, rules and routing."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).with_name("taxonomy.json")


@lru_cache(maxsize=1)
def _raw(mtime: float) -> dict:
    return json.loads(PATH.read_text())


def raw() -> dict:
    return _raw(PATH.stat().st_mtime)


def coco() -> list:
    return list(raw()["coco"])


def group(name: str) -> frozenset:
    return frozenset(raw()["groups"][name])


def coco_ids(names) -> list:
    """COCO class ids of `names` (order of the COCO list); a name that is not a COCO class is an error, not silently dropped."""
    idx = {n: i for i, n in enumerate(coco())}
    bad = [n for n in names if n not in idx]
    if bad:
        raise KeyError(f"not COCO classes: {bad}")
    return sorted(idx[n] for n in names)


def validate() -> list:
    errs, names = [], set(coco())
    if len(coco()) != 80 or len(names) != 80:
        errs.append("coco list must have 80 distinct names")
    for g, members in raw()["groups"].items():
        if not members:
            errs.append(f"group {g} is empty")
    for g in ("animals", "pets_pass", "pet_scenario", "handheld"):
        miss = [m for m in raw()["groups"].get(g, []) if m not in names]
        if miss:
            errs.append(f"group {g}: not COCO classes {miss}")
    if not set(raw()["groups"]["pets_pass"]) <= set(raw()["groups"]["animals"]):
        errs.append("pets_pass must be a subset of animals")
    return errs
