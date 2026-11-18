"""Scenario packs: a camera/source type -> the scenarios that make sense for it, and from those the observation
passes / lake detectors that must run. Light on purpose (imports specs only for pass lookup, no models)."""
from __future__ import annotations

PACKS: dict[str, list[int]] = {
    # fall 6, collapse 10, fire 11/45, weapon 27, stranger 3, cry 9, glass 37, door/window 4, pets 17
    "indoor_residential": [3, 4, 6, 9, 10, 11, 17, 19, 27, 30, 37, 45, 52, 53],
    # intrusion 26, night intruder 19, loitering 28, fire 11/45, weapon 27, vehicle 35, abandoned bag 29, explosion 38
    "outdoor": [11, 19, 26, 27, 28, 29, 30, 35, 38, 45, 53, 54],
    # vehicle type 35, parking occupancy 34, loitering 28, intrusion 26, abandoned object 29, weapon 27
    "parking": [26, 27, 28, 29, 30, 34, 35, 53, 54],
    # PPE 41, forklift/person 43, vehicle proximity 42, fire 11/45, intrusion 26, loitering 28, fall 6
    "industrial": [6, 11, 26, 28, 41, 42, 43, 45],
    # loitering 28, fall 6, collapse 10, fire 11/45, stranger 3, weapon 27, intrusion 26
    "office": [3, 6, 10, 11, 26, 27, 28, 30, 45, 52, 53],
    # in-cabin / dashcam: only the driver using a mobile phone (51); vehicles seen through the windscreen are not flagged
    "dashcam": [51],
    # elderly care / home: person falling (6); the learned pose-sequence rule, candidate (unvalidated) status
    "fall_care": [6],
    # public safety / violence: fight 30, aggression 53, vandalism 54 (candidates; per-source events in violence_events.py)
    "public_safety": [30, 53, 54],
}
PACK_LABELS = {"indoor_residential": "Indoor / residential", "outdoor": "Outdoor", "parking": "Parking",
               "industrial": "Industrial", "office": "Office", "dashcam": "Dashcam / in-cabin", "fall_care": "Fall detection (care)", "public_safety": "Public safety (fight / vandalism)"}

# scenarios whose evidence comes from a lake detector other than the pass-derived ones
_LAKE_EXTRA = {36: {"gunshot"}, 19: {"intrusion"}, 26: {"intrusion"}, 17: {"pets"}}   # 17 (pet monitoring): high-resolution cat/dog pass for small animals the 640 px primary misses   # 36 (gunshot) is withdrawn today; kept for when it returns
_PASS_TO_DETECTOR = {"coco": "objects", "forklift": "objects", "fire": "hazard", "weapon": "weapon", "pose": "pose", "ppe": "ppe"}


def scenarios_for_pack(name: str) -> list[int]:
    if name not in PACKS:
        raise KeyError(f"unknown pack {name!r}; known: {sorted(PACKS)}")
    return list(PACKS[name])


def _specs():
    from .specs import SPECS
    return SPECS


def passes_for(scenario_ids) -> set:
    """Observation passes the union of scenarios needs: coco/pose/fire/weapon/ppe/forklift (+ 'audio', 'gallery')."""
    SP = _specs()
    out: set = set()
    for sid in scenario_ids or []:
        sp = SP.get(int(sid))
        if sp is None:
            continue
        out.update(sp.passes)
        if "audio" in sp.needs:
            out.add("audio")
        if "gallery" in sp.needs:
            out.add("gallery")
    return out


def detectors_for(scenario_ids) -> set:
    """Lake detector names {objects, hazard, weapon, pose, ppe, gunshot, intrusion} the scenarios rely on."""
    out: set = set()
    for p in passes_for(scenario_ids):
        if p in _PASS_TO_DETECTOR:
            out.add(_PASS_TO_DETECTOR[p])
    for sid in scenario_ids or []:
        out |= _LAKE_EXTRA.get(int(sid), set())
    return out


# ---- label allow-lists (lake/labels.py): which stored class labels are plausible for a pack at search/alert time.
# Storage is unchanged; 'all' keeps everything. Specialist classes (fire, smoke, weapon, moving_object) always pass;
# PPE classes (gloves, helmet, vest, safety_shoe, mask) pass only where listed.
_PEOPLE_VEH = {"person", "car", "truck", "bus", "motorcycle", "bicycle"}
_CARRY = {"backpack", "handbag", "suitcase"}
_INDOOR = {"chair", "couch", "bed", "dining table", "tv", "laptop", "cell phone", "remote", "book", "bottle", "cup",
           "bowl", "potted plant", "refrigerator", "oven", "microwave", "sink", "clock", "vase", "keyboard", "mouse"}
_PETS = {"dog", "cat", "bird"}
LABELS: dict[str, set] = {
    "all": set(),
    "indoor_residential": _PEOPLE_VEH | _CARRY | _INDOOR | _PETS | {"knife", "scissors", "umbrella", "toothbrush", "hair drier"},
    "outdoor": _PEOPLE_VEH | _CARRY | _PETS | {"traffic light", "stop sign", "fire hydrant", "bench", "umbrella",
                                               "cell phone", "bottle", "kite", "skateboard", "horse", "cow", "sheep"},
    "parking": _PEOPLE_VEH | _CARRY | _PETS | {"traffic light", "stop sign", "parking meter", "fire hydrant", "bench",
                                               "cell phone", "umbrella"},
    "industrial": _PEOPLE_VEH | _CARRY | {"chair", "bench", "bottle", "cell phone", "laptop", "knife", "scissors", "cup",
                                          "gloves", "helmet", "vest", "safety_shoe", "mask", "goggles", "forklift"},
    "office": _PEOPLE_VEH | _CARRY | _INDOOR | {"umbrella", "scissors", "knife", "bench"},
    # in-cabin view: only occupants and their phone; cars/signs outside the windscreen and specialist classes are hidden
    "dashcam": {"person", "cell phone"},
}
STRICT_PACKS = {"dashcam"}   # these packs also hide specialist classes (fire/weapon/...) that are not in their allow-list
