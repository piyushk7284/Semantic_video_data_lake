"""Per-scenario pipeline spec: which rule generates candidates, what it needs, how honest the claim is.

status:
  implemented  a signal-based candidate rule exists for the scenario itself (accuracy NOT guaranteed)
  proxy        the scenario is not directly observable by this stack; rule/VLM looks at an indirect cue
  unsupported  no meaningful pipeline (none currently; kept for the UI contract)
needs: subset of {tracks, audio, ocr, pose, vlm_only, roi_config, gallery}
  roi_config = needs a user-drawn ROI/line/lane/calibration to be meaningful (falls back to whole frame, flagged default_roi)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import candidates as C
from .registry import SCENARIOS


@dataclass
class Spec:
    rule: callable
    passes: tuple          # observation passes: coco, pose, fire, weapon, ppe
    needs: tuple
    status: str
    note: str
    scope: str = "verify"  # verify | sanity (VLM cannot truly confirm the rule's signal)
    defaults: dict = field(default_factory=dict)


def S(rule, passes, needs, status, note, scope="verify", **defaults):
    return Spec(rule, tuple(passes), tuple(needs), status, note, scope, defaults)


_T = ("tracks",)
SPECS: dict[int, Spec] = {
    1: S(C.rule_presence, ["coco"], _T + ("roi_config", "vlm_only"), "proxy", "No face identity: flags a person dwelling at the door ROI; VLM checks they face the camera."),
    2: S(C.rule_presence, ["coco"], _T + ("roi_config", "vlm_only"), "proxy", "No badge/gesture detector: person dwelling at reader ROI; VLM looks for a badge/card/gesture."),
    3: S(C.rule_new_person, ["coco"], _T + ("gallery",), "implemented", "Enrolment-based: a person track matching no enrolled known person (face tier + weak body tier) is a stranger; needs a gallery linked to the source, emits nothing without one. Rule-verified by the identity resolver; a VLM cannot know who is enrolled.", scope="sanity"),
    4: S(C.rule_door, ["coco"], ("roi_config",), "implemented", "Frame-diff of the door/window ROI vs baseline while no person overlaps; whole-frame fallback is noisy."),
    5: S(C.rule_package, ["coco"], _T, "proxy", "Only COCO bags (backpack/handbag/suitcase) count as packages; no box class."),
    6: S(C.rule_fall, ["pose"], _T + ("pose",), "implemented", "Pose/bbox upright->lying within 2.5s then stays lying >=2s."),
    7: S(C.rule_fall, ["pose"], _T + ("pose",), "proxy", "Heart-attack/distress is not directly visible: reuses abrupt-collapse rule; VLM looks for chest clutching/collapse."),
    8: S(C.rule_sleep, ["pose"], _T + ("pose",), "implemented", "Lying and nearly motionless >=20s. Restlessness/apnea are NOT measured."),
    9: S(C.rule_audio, [], ("audio",), "proxy", "Audio-track tagger (EfficientAT/AudioSet 'Baby cry'); audio-only evidence, VLM cannot hear -> sanity only.", scope="sanity"),
    10: S(C.rule_fall, ["pose"], _T + ("pose",), "implemented", "Abrupt (<=1.5s) upright->lying and lying >=4s without recovery."),
    11: S(C.rule_fire, ["fire"], (), "implemented", "YOLO fire/smoke weights (weights/firedetect-11s.pt), >=3 hits conf>=0.4."),
    12: S(C.rule_vlm_only, ["coco"], ("vlm_only",), "proxy", "Gas is invisible to RGB cameras: VLM looks for people covering face, opening windows, flame; very low reliability."),
    13: S(C.rule_stove, ["coco", "fire"], _T, "proxy", "COCO oven/microwave visible + flame, or nobody present for 30s; burner state is not observed directly."),
    14: S(C.rule_flash, ["coco"], (), "proxy", "10fps small bright-flash transient; cannot tell sparks from lights/camera artefacts without VLM."),
    15: S(C.rule_fire, ["fire"], (), "proxy", "Needs thermal camera for real overheating; only visible smoke is detected."),
    16: S(C.rule_presence, ["coco"], _T + ("roi_config", "vlm_only"), "proxy", "No child classifier: person in window/balcony ROI with no taller person nearby and height<60% of frame; VLM judges child + danger."),
    17: S(C.rule_animal, ["coco"], _T, "proxy", "COCO animal boxes (night/small animals often missed): interaction, burst (body-lengths/s), stillness, plus frame-diff fallback; VLM classifies play/aggression/distress."),
    18: S(C.rule_loiter, ["coco"], _T, "proxy", "Night-time (low luma) person path>=0.5 frame over >=15s with revisits; age is not detected, VLM judges 'elderly'."),
    19: S(C.rule_perimeter, ["coco"], _T + ("roi_config",), "implemented", "Person track in low-light frames (+ROI entry/line crossing when configured)."),
    20: S(C.rule_count, ["coco"], _T, "implemented", "Per-frame person count (YOLO). 'Who' is not identified."),
    21: S(C.rule_count, ["coco"], _T + ("roi_config",), "proxy", "Person count inside configured desk ROI; per-desk logic not implemented.", scope="sanity"),
    22: S(C.rule_count, ["coco"], _T + ("roi_config",), "proxy", "Person count >=2 in room ROI.", scope="sanity"),
    23: S(C.rule_count, ["coco"], _T, "implemented", "Person count per frame.", scope="sanity"),
    24: S(C.rule_vlm_only, ["coco"], ("vlm_only",), "proxy", "No ergonomics model: sampled frames with a person go straight to VLM."),
    25: S(C.rule_ppe, ["coco", "ppe"], _T, "implemented", "weights/ppe_yolov8n.pt helmet/vest missing on a tracked person; only fires if PPE items appear somewhere in the clip."),
    26: S(C.rule_perimeter, ["coco"], _T + ("roi_config",), "implemented", "Person track entering a configured ROI or crossing a line; without ROI any person counts (flagged default_roi)."),
    27: S(C.rule_weapon, ["weapon"], (), "implemented", "weights/weapon_yolov8_cctv.pt, conf>=0.5 in >=2 samples; known weak on small/occluded items."),
    28: S(C.rule_loiter, ["coco"], _T, "implemented", "Person stays >=30s within a 0.45-frame extent."),
    29: S(C.rule_abandoned, ["coco"], _T, "implemented", "COCO bag static >=15s with no person within 0.15 of it."),
    30: S(C.rule_count, ["coco"], _T, "proxy", "3+ persons with high frame motion; fighting itself is not detected, VLM decides."),
    31: S(C.rule_anpr, ["coco"], ("tracks", "ocr"), "proxy", "No plate detector: Apple Vision OCR on lower half of large vehicle crops; works only on close/hi-res plates.", scope="verify"),
    32: S(C.rule_speed, ["coco"], _T + ("roi_config",), "proxy", "Uncalibrated = relative speed only; supply px_per_meter + speed_limit_kmh for km/h. VLM cannot judge speed.", scope="sanity"),
    33: S(C.rule_wrongway, ["coco"], _T + ("roi_config",), "proxy", "Direction vs configured lane_direction, else vs inferred dominant flow (fails on two-way roads). VLM cannot judge direction.", scope="sanity"),
    34: S(C.rule_parking, ["coco"], _T + ("roi_config",), "implemented", "Stationary vehicles (>=10s) optionally inside slot polygons; occupancy count in meta.", scope="sanity"),
    35: S(C.rule_vehicle_type, ["coco"], _T, "implemented", "COCO classes only (car/truck/bus/motorcycle/bicycle); no EV/sub-type.", scope="sanity"),
    36: S(C.rule_gunshot, [], ("audio",), "implemented", "detectors.GunshotDetector audio onset + visual flash fusion; without audio only weak visual-only cue."),
    37: S(C.rule_audio, [], ("audio",), "proxy", "Audio-track tagger (EfficientAT/AudioSet 'Shatter'/'Glass'); audio-only evidence, VLM cannot hear -> sanity only.", scope="sanity"),
    38: S(C.rule_flash, ["fire"], (), "proxy", "Large bright flash (>=6% frame at 10fps) or big fire region; firework vs explosion left to VLM."),
    39: S(C.rule_count, ["coco"], _T, "implemented", ">=8 persons for >=3s; density needs an ROI polygon.", scope="sanity"),
    40: S(C.rule_count, ["coco"], _T, "proxy", ">=12 persons for >=3s (+median speed in meta); VLM looks for signs/banners/chanting crowd.", scope="verify"),
    41: S(C.rule_ppe, ["coco", "ppe"], _T, "implemented", "Same PPE rule as 25 (helmet+vest) on outdoor sites."),
    42: S(C.rule_proximity, ["coco"], _T + ("roi_config",), "proxy", "Person near vehicle/in configured danger_roi; other unsafe behaviours left to VLM."),
    43: S(C.rule_proximity, ["coco"], _T, "proxy", "Person<0.03 frame from truck/car/bus and not receding; forklift/machine classes are not detected."),
    44: S(C.rule_fatigue, ["pose"], _T + ("pose",), "proxy", "Stationary upright >=20s with head-down keypoints; fatigue itself is not observable."),  # disabled below
    45: S(C.rule_fire, ["fire"], (), "implemented", "Same fire/smoke detector as 11."),
    46: S(C.rule_vlm_only, [], ("vlm_only",), "proxy", "No detector; 3 evenly spaced frames to VLM."),
    47: S(C.rule_vlm_only, [], ("vlm_only",), "proxy", "No detector; 3 evenly spaced frames to VLM."),
    48: S(C.rule_animal, ["coco"], _T, "implemented", "COCO animal classes visible >=2s."),
    49: S(C.rule_vlm_only, [], ("vlm_only",), "proxy", "Dark samples to VLM; outage cannot be compared with a 'before' baseline."),
    50: S(C.rule_vlm_only, [], ("vlm_only",), "proxy", "No detector; 3 evenly spaced frames to VLM."),
}

from .rules_audio import rule_audio as _rule_audio   # trained audio tagger (cry 9, glass 37)
SPECS[9].rule = SPECS[37].rule = _rule_audio

from . import rules_person as _rp   # person-safety rules (fall 6, collapse 10, PPE 41, forklift 43); 42 stays in candidates
SPECS[6].rule = SPECS[10].rule = _rp.rule_fall
SPECS[6].passes = SPECS[10].passes = ("coco", "pose")           # fall rule fuses pose + COCO persons
SPECS[41].rule = _rp.rule_ppe
SPECS[43].rule = _rp.rule_forklift
SPECS[43].passes = ("coco", "forklift")                          # 'forklift' pass is registered by rules_person, not in ALL_PASSES
SPECS[43].note = "Specialist forklift detector (weights/forklift_yolov8n.pt) + person danger-zone geometry scaled by forklift length; moving forklift only."

from .rules_stranger import rule_stranger as _rule_stranger   # enrolment-based stranger detection (scenario 3)
SPECS[3].rule = _rule_stranger

from . import rules_site as _rs   # site/traffic rules (ids 34, 35, 39, 29, 5, 32, 33, 31, 28); calibrated 32/33, fixed-camera 29/5
for _sid, _fn in _rs.RULES.items():
    SPECS[_sid].rule = _fn
SPECS[32].note = "Calibrated only: needs px_per_meter(_rows) + speed_limit_kmh in the scenario config; uncalibrated returns nothing (UNAVAILABLE). VLM cannot judge speed."
SPECS[33].note = "Calibrated only: needs lane_direction/lanes in config; flow inference removed. VLM cannot judge direction."
SPECS[31].note = "Only when plates are >= ~100px (vehicle >= 400px wide): otherwise UNAVAILABLE. Apple Vision OCR on the lower vehicle crop."
SPECS[28].note = "Upright person stays >=30s within a 0.25-frame extent; seated / at-workstation people, frozen boxes and (optional) excluded zones are filtered; optional dwell zones."
SPECS[29].note = "COCO bag static and unattended (no person within radius, none overlapping) >=20s on a FIXED camera (moving-camera footage is refused)."
SPECS[35].note = "COCO classes only (car/truck/bus/motorcycle/bicycle); per-type event windows and counts; EV/sub-type not observable."
SPECS[39].note = "Crowd DENSITY (persons per m2 with roi_area_m2, else per frame-area) over a threshold for >=4s; not the withdrawn 'occupancy' (20)."
SPECS[5].note = "Person visit then a COCO bag-class object or a residual blob remains >=6s on a fixed camera; parcel class is not recognised."
SPECS[34].note = "Vehicles stationary >=30s (clusters); optional slot polygons give free/used counts. A count, not an alert."

# Scenarios withdrawn because the claim is not observable from CCTV. status 'disabled' keeps them out of
# build scope (build_demo selects implemented|proxy only), detect() returns [] and alerts loading drops them.
from . import enabled as _enabled
DISABLED: dict[int, str] = {i: _enabled.reason(i) for i in _enabled.load() if _enabled.load()[i].get("stub_rule") and i in SPECS}  # derived from enabled.json; stub_rule entries get a no-op rule; others keep theirs


def rule_disabled(obs, cfg, sid):
    return []


for _sid, _why in DISABLED.items():
    SPECS[_sid] = S(rule_disabled, [], (), "disabled", _why)

def _boxed(rule):
    """Wrap a rule so every candidate carries an evidence box in meta (c.box itself is left untouched)."""
    import functools

    @functools.wraps(rule)
    def run(obs, cfg, sid):
        cands = rule(obs, cfg, sid)
        from blue_lakehouse.alerts.boxes import annotate_candidate
        for c in cands:
            try:
                annotate_candidate(obs, c)
            except Exception:
                pass   # alerts.ensure_bbox flags a fallback box downstream
        return cands
    return run


for _sp in SPECS.values():
    if _sp.rule is not rule_disabled:
        _sp.rule = _boxed(_sp.rule)

# CLIP-prompt-only legacy scenarios are all covered above; assert registry parity.
assert set(SPECS) == set(SCENARIOS), set(SCENARIOS) ^ set(SPECS)


def apply_to_registry():
    """Additive, backward-compatible: adds needs/status/status_note to SCENARIOS dicts."""
    for sid, sp in SPECS.items():
        SCENARIOS[sid].update(needs=list(sp.needs), status=sp.status, status_note=sp.note, vlm_scope=sp.scope)


apply_to_registry()
