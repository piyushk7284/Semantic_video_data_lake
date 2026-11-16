# Scenario catalogue

Single mapping of every scenario id to its name, registry status, cue, VLM scope, validation footage and known limits. Sources of truth: `src/blue_lakehouse/scenarios/enabled.json` (status and reason), `specs.py` (rule, passes, VLM scope), `registry.py` (names), `evals/validation/*.md` (audits), `demo_lancedb/alerts.json` (what currently alerts). Deep dives: [scenarios/person_safety.md](scenarios/person_safety.md), [scenarios/site_traffic.md](scenarios/site_traffic.md), [KNOWN_PEOPLE.md](KNOWN_PEOPLE.md), [COVERAGE_PLAN.md](COVERAGE_PLAN.md).

## Policy

**Only `validated` scenarios can produce alerts.** The gate (`enabled.py`, `is_enabled`) is applied in `detect()`, in the scenario list the UI shows, when alerts are loaded or merged (stale rows are dropped), and in `scripts/build_demo.py`. A scenario not listed in `enabled.json` is `withdrawn`.

| Status | Meaning |
|---|---|
| `validated` | Emits alerts; shown in Alerts and in the alert-rule dialog |
| `candidate` | Rule exists; `detect()` returns nothing and alerts are hidden. May be run for validation with `build_demo.py --include-candidates` |
| `needs_revalidation` | Was validated, rule changed since; hidden |
| `withdrawn` | Excluded (not observable in CCTV) or removed by the reviewer. Entries marked `stub_rule` get a no-op rule |

Per-alert withdrawals use `alerts.SUPPRESSED_PAIRS` (video, scenario), see [OPERATIONS.md](OPERATIONS.md).

### How to promote a scenario

Full text: [COVERAGE_PLAN.md section 6](COVERAGE_PLAN.md#6-how-to-promote-a-scenario-registry-gate). Summary:

1. Collect labelled-by-eye footage: at least 5 positive and 8 negative clips, fixed camera, from independent sites (not repeated clips from one camera).
2. Run `PYTHONPATH=src .venv/bin/python scripts/build_demo.py --include-candidates --videos <list.txt>` (validation runs only).
3. A reviewer audits every alert into `evals/validation/<id>.md` (yes/no per alert, reviewer name): zero false alarms after the VLM stage and at least 80% of positives alerted.
4. Edit the entry in `enabled.json`: `status: "validated"`, update `reason`, set `validation_evidence` to the audit file (and optionally `rule_hash`). If the rule source changes later, set `needs_revalidation`.

## Catalogue

VLM scope: **verify** = the VLM decides; **sanity** = the VLM cannot judge the signal (speed, direction, identity, audio, counts), so the candidate never calls it and cannot become an alert. Scenario passes: coco = YOLO11n tracks, pose, fire, weapon, ppe, forklift.

### Validated (10): emit alerts

All except 6 are "validated on a manual audit of existing alerts" with no audit file (`validation_evidence: null`).

| ID | Name | Cue | VLM | Footage / current alerts | Known limits |
|---|---|---|---|---|---|
| 4 | Door/window open | Frame-diff of door/window ROI vs baseline while no person overlaps | verify | 2 alerts: `night-intruder.mp4`, `locker_room_fire_315s.mp4` (11.5 s) | Whole-frame fallback is noisy; ROI recommended; the locker-room alert is questionable |
| 6 | Fall detection | Pose torso angle + box aspect: upright to lying within 4 s, peak drop >= 0.25 body-heights/s, still >= 2 s ([person_safety.md](scenarios/person_safety.md)) | verify | 16/25 staged-fall clips (15/24 distinct), 0/36 negatives alerted, VLM agreed 16/16 ([evals/validation/6.md](../evals/validation/6.md)); no fall clip is in the demo list, so no demo alert | **Recall ~62%**; staged data (GMDCSA24, 4 actors); misses seated/head-on/too-fast falls; real elderly falls untested |
| 11 | Smoke/fire ("kitchen") | Fire/smoke YOLO weights, >= 3 hits at conf >= 0.4 | verify | 3 alerts: `locker_room_fire_315s.mp4` (x2), `night_home_invasion_cam11.mp4` (75 s) | Footage is a locker room, not a kitchen; steam/cooking vapour untested; the cam11 alert should be audited |
| 14 | Short-circuit / sparking | Small bright transient (10 fps flash scan) | verify | 1 alert: ignition flash at 13.5 s of `locker_room_fire_315s.mp4`; source notes call it "likely" electrical | Cannot tell sparks from lights, welding or camera artefacts; COVERAGE_PLAN recommended hiding until >= 5 true arc clips |
| 17 | Pet activity (distress) | COCO animal boxes: interaction, burst speed, stillness, frame-diff fallback; two-pass pet prompt | verify (full-res) | 1 alert: `dogs_cctv_yard.mp4` (n = 1 positive; `evals/pet17_results.json`) | Night/small animals missed by COCO; one positive clip only |
| 19 | Night intrusion | Person track in low-light frames | verify | 4 alerts: `night-intruder.mp4`, `night_home_invasion_cam11.mp4` | Needs night negatives (animals, headlights); no ROI |
| 26 | Perimeter intrusion | Person track entering a configured ROI or crossing a line | verify | 3 alerts: same two night clips | Without ROI any person counts (flagged `default_roi`) |
| 38 | Firework/explosion | Large bright flash (>= 6% of frame at 10 fps) or large fire region | verify (full-res) | 3 alerts: `locker_room_fire_315s.mp4` (ignition flash, not a firework) | Firework vs explosion vs fire left to the VLM; IR flashes on night clips were withdrawn (`SUPPRESSED_PAIRS`) |
| 42 | Unsafe worker | Person near a vehicle or inside a configured `danger_roi` | verify | 1 alert: `factory_press_line_camA_compilation.mp4` (77.8 s) | Other unsafe behaviours not detected; needs a danger ROI to be meaningful |
| 45 | Smoke/fire ("construction site") | Same fire/smoke detector as 11 | verify | 3 alerts, same clips as 11 | "Construction" is a context claim; footage is a locker room |

### Needs revalidation (1)

| ID | Name | Reason | Footage | Limits |
|---|---|---|---|---|
| 28 | Suspicious loitering | Rule tightened: real tracker ids (no relinking), upright person (h:w >= 1.55, no chair/laptop overlap), extent 0.06-0.25 of frame, path >= 0.05, >= 30 s, optional dwell and exclusion zones. The old "validated" basis was an audit whose factory/forklift alerts were withdrawn ([28.md](../evals/validation/28.md)) | No genuine loitering clip on disk; `lobby-loitering-anomaly` is people walking past, `retail-aisle-loitering` is shoppers; new rule gives 0 on the old parking-lot claim | Needs >= 5 real loitering clips |

### Candidates (18): rule exists, no alerts

| ID | Name | Cue | VLM | Why not validated |
|---|---|---|---|---|
| 3 | Stranger alert | Enrolment-based: a person track matching no enrolled known person ([KNOWN_PEOPLE.md](KNOWN_PEOPLE.md)) | sanity (identity resolver is the verifier) | Needs >= 5 stranger and >= 8 known cases with 0 false alarms; SFace on CCTV faces (mostly < 40 px) resolves few tracks; 36 quality faces in the whole evaluation. See "Stranger redesign" below |
| 5 | Package delivery | Person visit then a COCO bag object or residual blob stays >= 6 s on a fixed camera | verify | 0/3 positives fire; parcel is not a COCO class, needs an open-vocabulary detector ([5.md](../evals/validation/5.md)) |
| 9 | Cry detection | EfficientAT mn10_as audio tagger ("Baby cry", "Crying") | sanity | ESC-50: precision 0.97, recall 0.75 (40 positives, thr 0.20); no real video with cry audio; the box is a person region or the whole frame |
| 10 | Sudden collapse | Same pose rule as 6, strict (<= 2 s, >= 0.5 bh/s, down >= 4 s, no recovery in 3 s); shares `event_group` with 6 | verify | No footage of a person staying down >= 4 s (staged clips end 1-3 s after the fall) ([10.md](../evals/validation/10.md)) |
| 13 | Stove left on | COCO oven/microwave + flame, or nobody present for 30 s | verify | Not validated; burner state not observed |
| 16 | Child near balcony/window | Person in window ROI, height < 60% of frame, no taller person nearby | verify | Not validated; needs staged footage |
| 27 | Weapon (knife/gun) | `weapon_yolov8_cctv.pt`, conf >= 0.5 in >= 2 samples | verify | Weak on small/occluded items; no real positives |
| 29 | Abandoned object | Bag class static and unattended >= 20 s, fixed camera only | verify | No valid positive footage (candidate clips are moving-camera or fisheye); 1 false alarm on a checkout counter ([29.md](../evals/validation/29.md)) |
| 31 | ANPR | Apple Vision OCR on large vehicle crops (width >= 400 px) | verify | No legible plates anywhere (vehicles 246-700 px wide); hidden ([31.md](../evals/validation/31.md)) |
| 32 | Speeding | Calibrated homography or px/m only | sanity | Unavailable without calibration; only synthetic logic tests; estimator does not scale linearly ([32.md](../evals/validation/32.md)) |
| 33 | Wrong-way | Configured lane direction only | sanity | Unavailable without config; only synthetic reversed-playback test ([33.md](../evals/validation/33.md)) |
| 34 | Parking occupancy | Vehicles stationary >= 30 s, optional slot polygons; a count, not an alert | sanity | 3 independent positive sites (need 5); slot mode and "waiting at a light" untested ([34.md](../evals/validation/34.md)) |
| 35 | Vehicle type | COCO car/truck/bus/motorcycle/bicycle per track; EV not observable | sanity | 4 independent positive sites (need 5); vans/pickups labelled truck ([35.md](../evals/validation/35.md)) |
| 37 | Glass-breaking sound | EfficientAT audio tagger ("Shatter", "Glass") | sanity | ESC-50: precision 0.79, recall 0.375 (thr 0.30); mixed-in tests on two demo beds detected 3-4 of 5 events at 20 dB SNR; no real footage |
| 39 | Crowd density | Persons (rolling median) in optional ROI over a threshold for >= 4 s | sanity | 2/9 positives fire; detector saturates at ~12-15 persons; busy room equals crowd ([39.md](../evals/validation/39.md)) |
| 40 | Protest / rally | >= 12 persons for >= 3 s | verify | Not validated; intent is semantic |
| 41 | PPE compliance | Per-track helmet/vest presence ratio; item must be evidently mandatory | verify | No real positive; `ppe_yolov8n` hallucinates helmets in a store and misses real ones; no "missing" classes ([41.md](../evals/validation/41.md)) |
| 43 | Forklift risk | Specialist forklift detector, moving forklift, person inside a forklift-length-scaled danger zone | verify | Detector works (28 clips) but no clean positive; VLM said yes on a likely false candidate ([43.md](../evals/validation/43.md)) |

### Withdrawn (21)

| ID | Name | Why |
|---|---|---|
| 1 | Face unlock | Actuation, not an alert (class X in COVERAGE_PLAN) |
| 2 | Multi-factor access | Badge + face + gesture not resolvable at CCTV range |
| 7 | Heart-attack / abnormal motion | Not observable; the person-down cue is covered by 10 |
| 8 | Sleep monitoring | Sleep quality not observable |
| 12 | Gas leakage | Not observable in CCTV |
| 15 | Overheating appliance | **User-withdrawn**: not observable in CCTV (duplicated fire alerts) |
| 18 | Elderly wandering at night | **User-withdrawn**: not reliably detectable (age is not detected) |
| 20 | Smart occupancy | **User-withdrawn**: occupancy alerts mislabelled intruders (density is scenario 39 instead) |
| 36 | Gunshot (audio-visual) | **User-withdrawn**: not confirmed (flash/fire region only, audio unverified); revisit only with a trained audio model |
| 44 | Worker fatigue | **User-withdrawn**: fatigue not observable in CCTV (proxy) |
| 21-25, 30, 46-50 | Desk occupancy, meeting room, co-working count, posture, lab PPE, crowd aggression, garbage, flood, wild animal, streetlight, weather | Dropped by the user (`SKIP` in `build_demo.py`); not in `enabled.json`, so withdrawn by default |

Scenarios 15, 18, 20, 36, 44 are `stub_rule`: their rule is replaced by a no-op.

### Per-video withdrawals (`alerts.SUPPRESSED_PAIRS`)

| Video | Scenario | Reason |
|---|---|---|
| `factory_press_line_camA_compilation.mp4` | 28 | Spurious loitering (seated machine operator, normal work) |
| `factory_press_line_camA_compilation.mp4` | 26 | Intrusion alert not valid on this compilation |
| `night-intruder.mp4` | 38 | Whole-frame IR flash on night video, not a firework/explosion |
| `night_home_invasion_cam11.mp4` | 38 | Whole-frame IR flash on night video |

## Stranger redesign (scenario 3)

The old rule ("any new person after an empty scene") produced alerts that really meant "unfamiliar person at night", so it was withdrawn and replaced by an **enrolment-based** rule: a person is a stranger only if they match nobody in the gallery linked to the source. Without a gallery the rule emits nothing. Recognition uses face detection and embedding (YuNet + SFace) on the 12 largest frames of each track, a weak body-appearance tier (supporting only), and a decision of `known` (cosine >= 0.40), `stranger` (>= 2 quality faces all < 0.10), or `unresolved` (never alerts). The VLM does not verify identity (scope sanity). It remains a candidate because CCTV faces are too small: 80% of tests end unresolved at the default thresholds and 2 of 60 strangers were flagged (0 false alarms on 11 known tests). Results are shown in the Known people dialog and in the Alerts "Stranger check results" panel, not in the alert feed. Details and the promotion bar: [KNOWN_PEOPLE.md](KNOWN_PEOPLE.md).

## Doc/code notes found while writing this page

* `COVERAGE_PLAN.md` recommended hiding 14 and renaming 11/45 ("kitchen", "construction"); `enabled.json` keeps them validated and the names are unchanged.
* The plan requires an audit file and recall >= 80% for promotion; 6 was promoted at ~62% recall (documented as a known gap), and nine validated scenarios have `validation_evidence: null`.
* `COVERAGE_PLAN.md` is dated 2026-11-16 and describes a `scripts/validate_scenario.py` and `rules_*.py` split; the script does not exist (promotion is a manual `enabled.json` edit), and `rule_hash` is never filled.
* `specs.py` keeps older notes for some ids (e.g. 28 "0.45-frame extent") that are overwritten later in the file; the later text is current.
