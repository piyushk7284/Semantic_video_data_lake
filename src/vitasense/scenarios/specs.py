"""Per-scenario pipeline spec: which rule generates candidates, what it needs, how honest the claim is.

status:
  implemented  a signal-based candidate rule exists for the scenario itself (accuracy NOT guaranteed)
  proxy        the scenario is not directly observable by this stack; rule looks at an indirect cue
  unsupported  no meaningful pipeline (none currently; kept for the UI contract)
needs: subset of {tracks, audio, ocr, pose, no_detector, roi_config, gallery}  (no_detector = nothing to detect it with: never alerts)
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
    defaults: dict = field(default_factory=dict)


def S(rule, passes, needs, status, note, **defaults):
    return Spec(rule, tuple(passes), tuple(needs), status, note, defaults)


_T = ("tracks",)
SPECS: dict[int, Spec] = {
    1: S(C.rule_presence, ["coco"], _T + ("roi_config", "no_detector"), "proxy", "No face identity: flags a person dwelling at the door ROI. Verifier checks a person is visible."),
    2: S(C.rule_presence, ["coco"], _T + ("roi_config", "no_detector"), "proxy", "No badge/gesture detector: person dwelling at reader ROI."),
    3: S(C.rule_new_person, ["coco"], _T + ("gallery",), "implemented", "Enrolment-based: a person track matching no enrolled known person (face tier + weak body tier) is a stranger; needs a gallery linked to the source, emits nothing without one. Verified by the identity resolver (enrolment), not by the image verifier."),
    4: S(C.rule_door, ["coco"], ("roi_config",), "implemented", "Frame-diff of the door/window ROI vs baseline while no person overlaps; whole-frame fallback is noisy."),
    5: S(C.rule_package, ["coco"], _T, "proxy", "Only COCO bags (backpack/handbag/suitcase) count as packages; no box class."),
    6: S(C.rule_fall, ["pose"], _T + ("pose",), "implemented", "v3 (rules_fall_ml.py): learned pose-sequence classifier (gradient-boosted trees on 0.5 s windows of body-height-normalised skeleton/box dynamics, fit on the dev split) + hysteresis decoding at 6 fps over yolov8n-pose + COCO persons; the model score is the verdict (CLIP stage 2 did not help on dev). Unvalidated candidate: held-out test P 0.81 / R 0.64 but 18/237 false-alarm videos.", sample_fps=6.0),
    7: S(C.rule_fall, ["pose"], _T + ("pose",), "proxy", "Heart-attack/distress is not directly visible: reuses abrupt-collapse rule."),
    8: S(C.rule_sleep, ["pose"], _T + ("pose",), "implemented", "Lying and nearly motionless >=20s. Restlessness/apnea are NOT measured."),
    9: S(C.rule_audio, [], ("audio",), "proxy", "Audio-track tagger (EfficientAT/AudioSet 'Baby cry'); audio-only evidence, verified by the audio tagger's own probability."),
    10: S(C.rule_fall, ["pose"], _T + ("pose",), "implemented", "Abrupt (<=1.5s) upright->lying and lying >=4s without recovery."),
    11: S(C.rule_fire, ["fire"], (), "implemented", "YOLO fire/smoke weights (weights/firedetect-11s.pt), >=3 hits conf>=0.4."),
    12: S(C.rule_no_detector, ["coco"], ("no_detector",), "proxy", "Gas is invisible to RGB cameras: no detector, never alerts."),
    13: S(C.rule_stove, ["coco", "fire"], _T, "proxy", "COCO oven/microwave visible + flame, or nobody present for 30s; burner state is not observed directly."),
    14: S(C.rule_flash, ["coco"], (), "proxy", "10fps small bright-flash transient; cannot tell sparks from lights/camera artefacts without a visual verifier."),
    15: S(C.rule_fire, ["fire"], (), "proxy", "Needs thermal camera for real overheating; only visible smoke is detected."),
    16: S(C.rule_presence, ["coco"], _T + ("roi_config", "no_detector"), "proxy", "No child classifier: person in window/balcony ROI with no taller person nearby and height<60% of frame."),
    17: S(C.rule_animal, ["coco"], _T, "proxy", "COCO animal boxes (night/small animals often missed): interaction, burst (body-lengths/s), stillness, plus frame-diff fallback; the verifier checks the dogs/pets scene."),
    18: S(C.rule_loiter, ["coco"], _T, "proxy", "Night-time (low luma) person path>=0.5 frame over >=15s with revisits; age is not detected."),
    19: S(C.rule_perimeter, ["coco"], _T + ("roi_config",), "implemented", "Person track in low-light frames (+ROI entry/line crossing when configured)."),
    20: S(C.rule_count, ["coco"], _T, "implemented", "Per-frame person count (YOLO). 'Who' is not identified."),
    21: S(C.rule_count, ["coco"], _T + ("roi_config",), "proxy", "Person count inside configured desk ROI; per-desk logic not implemented."),
    22: S(C.rule_count, ["coco"], _T + ("roi_config",), "proxy", "Person count >=2 in room ROI."),
    23: S(C.rule_count, ["coco"], _T, "implemented", "Person count per frame."),
    24: S(C.rule_no_detector, ["coco"], ("no_detector",), "proxy", "No ergonomics model: no detector, never alerts."),
    25: S(C.rule_ppe, ["coco", "ppe"], _T, "implemented", "weights/ppe_yolov8n.pt helmet/vest missing on a tracked person; only fires if PPE items appear somewhere in the clip."),
    26: S(C.rule_perimeter, ["coco"], _T + ("roi_config",), "implemented", "Person track entering a configured ROI or crossing a line; without ROI any person counts (flagged default_roi)."),
    27: S(C.rule_weapon, ["weapon"], (), "implemented", "Specialist weights/weapon_yolov8_cctv.pt: conf>=0.5 in >=3 samples over >=1 s, then the CLIP verifier must agree (weapon vs phone/tool prompts). weapon_mode='flag_any' flags any single confirmed hit; weak on small/occluded items."),
    28: S(C.rule_loiter, ["coco"], _T, "implemented", "Person stays >=30s within a 0.45-frame extent."),
    29: S(C.rule_abandoned, ["coco"], _T, "implemented", "COCO bag static >=15s with no person within 0.15 of it."),
    30: S(C.rule_count, ["coco"], _T, "proxy", "3+ persons with high frame motion; fighting itself is not detected, the verifier checks for a fight scene."),
    31: S(C.rule_anpr, ["coco"], ("tracks", "ocr"), "proxy", "No plate detector: Apple Vision OCR on lower half of large vehicle crops; works only on close/hi-res plates."),
    32: S(C.rule_speed, ["coco"], _T + ("roi_config",), "proxy", "Uncalibrated = relative speed only; supply px_per_meter + speed_limit_kmh for km/h."),
    33: S(C.rule_wrongway, ["coco"], _T + ("roi_config",), "proxy", "Direction vs configured lane_direction, else vs inferred dominant flow (fails on two-way roads)."),
    34: S(C.rule_parking, ["coco"], _T + ("roi_config",), "implemented", "Stationary vehicles (>=10s) optionally inside slot polygons; occupancy count in meta."),
    35: S(C.rule_vehicle_type, ["coco"], _T, "implemented", "COCO classes only (car/truck/bus/motorcycle/bicycle); no EV/sub-type."),
    36: S(C.rule_gunshot, [], ("audio",), "implemented", "detectors.GunshotDetector audio onset + visual flash fusion; without audio only weak visual-only cue."),
    37: S(C.rule_audio, [], ("audio",), "proxy", "Audio-track tagger (EfficientAT/AudioSet 'Shatter'/'Glass'); audio-only evidence, verified by the audio tagger's own probability."),
    38: S(C.rule_flash, ["fire"], (), "proxy", "Large bright flash (>=6% frame at 10fps) or big fire region; the verifier separates explosion/flash from lights."),
    39: S(C.rule_count, ["coco"], _T, "implemented", ">=8 persons for >=3s; density needs an ROI polygon."),
    40: S(C.rule_count, ["coco"], _T, "proxy", ">=12 persons for >=3s (+median speed in meta)."),
    41: S(C.rule_ppe, ["coco", "ppe"], _T, "implemented", "Same PPE rule as 25 (helmet+vest) on outdoor sites."),
    42: S(C.rule_proximity, ["coco"], _T + ("roi_config",), "proxy", "Person near vehicle/in configured danger_roi."),
    43: S(C.rule_proximity, ["coco"], _T, "proxy", "Person<0.03 frame from truck/car/bus and not receding; forklift/machine classes are not detected."),
    44: S(C.rule_fatigue, ["pose"], _T + ("pose",), "proxy", "Stationary upright >=20s with head-down keypoints; fatigue itself is not observable."),  # disabled below
    45: S(C.rule_fire, ["fire"], (), "implemented", "Same fire/smoke detector as 11."),
    46: S(C.rule_no_detector, [], ("no_detector",), "proxy", "No detector: never alerts."),
    47: S(C.rule_no_detector, [], ("no_detector",), "proxy", "No detector: never alerts."),
    48: S(C.rule_animal, ["coco"], _T, "implemented", "COCO animal classes visible >=2s."),
    49: S(C.rule_no_detector, [], ("no_detector",), "proxy", "No detector; outage cannot be compared with a 'before' baseline."),
    50: S(C.rule_no_detector, [], ("no_detector",), "proxy", "No detector: never alerts."),
    52: S(C.rule_no_detector, ["coco"], _T + ("gallery",), "implemented", "Enrolment-based: a person track whose quality faces match an enrolled person (cos >= t_match, ArcFace 0.35) is reported as that person; needs a gallery linked to the source. The identity resolver is the verifier (same as scenario 3)."),
    51: S(C.rule_no_detector, ["coco"], _T, "implemented", "Dashcam/in-cabin: driver (largest person not clipped by the frame edge, or driver_roi); per-second CLIP phone-use score of the upper body, runs >=2 s (rules_driver.py), then the CLIP verifier on the same crops. Only people are candidates, never vehicles seen through the windscreen.", sample_fps=5.0),
}

from .rules_audio import rule_audio as _rule_audio   # trained audio tagger (cry 9, glass 37)
SPECS[9].rule = SPECS[37].rule = _rule_audio

from . import rules_person as _rp   # person-safety rules (fall 6, collapse 10, PPE 41, forklift 43); 42 stays in candidates
from . import rules_driver as _rd   # driver phone use (51): dashcam / in-cabin
from . import rules_fall_ml as _rfm   # fall (6) v3: learned pose-sequence classifier (fall_model.json), the default rule
from . import rules_fall as _rf   # fall (6) v2 (kept as the hand-set baseline and for scenario 10): multi-cue (velocity + posture change + lying persistence + furniture suppression)
SPECS[10].rule = _rp.rule_fall
SPECS[6].rule = _rfm.rule_fall_ml      # v3; `_rf.rule_fall_v2` stays importable for A/B evals (scripts/eval_fall_ml.py)
SPECS[51].rule = _rd.rule_driver_phone
SPECS[6].passes = SPECS[10].passes = ("coco", "pose")           # fall rule fuses pose + COCO persons
from . import rules_fight as _rfi   # fight (30): pose-interaction + limb motion energy (lake/fight.py); CLIP only as the 2nd-stage verifier
SPECS[30].passes = ("coco", "pose")
SPECS[30].status = "implemented"
# fuse_clip: shipped fight point = pose-interaction model averaged with a CLIP zero-shot fight score (rules_violence.FUSED, fight_clip.py). The shipped
# pose-only point (XD-Violence P 0.39 / R 0.31, evals/validation/30.md) is cfg fuse_clip=False; evals that must reproduce it pass that explicitly.
SPECS[30].defaults = {**SPECS[30].defaults, "sample_fps": 6.0, "fuse_clip": True}
SPECS[30].note = "Learned pose-interaction window model (rules_violence.py, 28 features from yolo-pose + COCO + frame-difference energy, gradient-boosted trees fit on the dev split, 6 fps) at its strict operating point: sustained (>= 2 s) mutual altercation. Held-out hi-res test P 0.39 / R 0.31, 2/62 false-alarm videos: candidate only. CLIP verifier is the second stage."
from . import rules_violence as _rv   # fight (30) / aggression (53): learned pose-interaction window model (violence_model.json)
from . import rules_vandal as _rvd    # vandalism (54): person dwelling at a parked object with limb activity / touch
SPECS[30].rule = _rv.rule_fight          # learned pose-interaction model; `_rfi.rule_fight` (motion burst + pose heuristic) stays importable for A/B evals
SPECS[53] = S(_rv.rule_aggression, ["coco", "pose"], _T, "implemented", "Permissive operating point of the learned pose-interaction model (one-sided strike / push / threatening burst >= 1 s); flag tier, then the CLIP verifier.", sample_fps=6.0)
SPECS[54] = S(_rvd.rule_vandal, ["coco", "pose"], _T, "proxy", "Person dwelling at a PARKED vehicle/object with limb activity or a limb inside its box for >= 6 s (rules_vandal.py), then the CLIP verifier; no vandalism-specific model exists for edge hardware, so this is a cue-based proxy.", sample_fps=6.0)
SPECS[41].rule = _rp.rule_ppe
SPECS[43].rule = _rp.rule_forklift
SPECS[43].passes = ("coco", "forklift")                          # 'forklift' pass is registered by rules_person, not in ALL_PASSES
SPECS[43].note = "Specialist forklift detector (weights/forklift_yolov8n.pt) + person danger-zone geometry scaled by forklift length; moving forklift only."

from .rules_stranger import rule_stranger as _rule_stranger   # enrolment-based stranger detection (scenario 3)
SPECS[3].rule = _rule_stranger
from .rules_stranger import rule_known_person as _rule_known_person   # scenario 52: enrolled person recognised
SPECS[52].rule = _rule_known_person

from . import rules_site as _rs   # site/traffic rules (ids 34, 35, 39, 29, 5, 32, 33, 31, 28); calibrated 32/33, fixed-camera 29/5
for _sid, _fn in _rs.RULES.items():
    SPECS[_sid].rule = _fn
SPECS[32].note = "Calibrated only: needs px_per_meter(_rows) + speed_limit_kmh in the scenario config; uncalibrated returns nothing (UNAVAILABLE)."
SPECS[33].note = "Calibrated only: needs lane_direction/lanes in config; flow inference removed."
SPECS[31].note = "Only when plates are >= ~100px (vehicle >= 400px wide): otherwise UNAVAILABLE. Apple Vision OCR on the lower vehicle crop."
SPECS[28].note = "Upright person stays >=30s within a 0.25-frame extent; seated / at-workstation people, frozen boxes and (optional) excluded zones are filtered; optional dwell zones."
from . import flags as _flags   # weapon flag tiers (27) + body-height dwell rule (28)
SPECS[27].passes = ("weapon", "coco", "weapon_hr")   # tiered flags need person boxes for the hand-zone context; 'weapon_hr' = small-object person-anchored pass (weapon_hr.py, registered like 'forklift')
SPECS[27].note = ("FLAG tier only (never a validated alert): specialist weights/weapon_yolov8_cctv.pt hits, temporal voting inside 3 s and "
                  "hand-zone context -> 'possible'/'probable' weapon flag, then a CLIP weapon-vs-phone/tool check at a looser flag threshold. "
                  "weapon_mode='strict'/'flag_any' keep the legacy rules. Small people (< 30 % of the frame height; 15-20 px guns) go through the person-anchored "
                  "high-res pass (weapon_hr.py: pillarbox crop, motion-gated person detection, person crops upscaled to the weapon model's scale, static-object "
                  "suppression, per-track voting); cfg weapon_hr / weapon_hr_mode ('union'|'replace'|'off') / weapon_weights.")
SPECS[19].rule = SPECS[26].rule = _flags.rule_intrusion
SPECS[19].note = "Person TRACK (>=3 s, >=3 hits, mean conf>=0.4, height>=0.12) in a low-light scene (time-of-day rule), or zone entry/line crossing when configured; then the CLIP verifier."
SPECS[26].note = "Virtual fence: REQUIRES a configured roi polygon or line (no zone = nothing to violate = no candidates); a track must start outside and stay inside >=1 s (or cross the line); then the CLIP verifier."
SPECS[26].needs = ("tracks", "roi_config")
SPECS[29].note = "COCO bag static and unattended (no person within radius, none overlapping) >=20s on a FIXED camera (moving-camera footage is refused). Experimental opt-in: config abandoned_mode='static' uses the class-agnostic dual-background static-object detector (not validated: dev recall 1/4, test 0/2)."
_rule29_coco = SPECS[29].rule


def _rule29(obs, cfg, sid):
    return _flags.rule_abandoned_static(obs, cfg, sid) if cfg.get("abandoned_mode") == "static" else _rule29_coco(obs, cfg, sid)


SPECS[29].rule = _rule29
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
        from vitasense.alerts.boxes import annotate_candidate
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
        SCENARIOS[sid].update(needs=list(sp.needs), status=sp.status, status_note=sp.note)


apply_to_registry()
