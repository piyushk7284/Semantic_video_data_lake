# Scenario catalogue

Single mapping of every scenario id to its name, registry status, cue, validation footage and known limits. Sources of truth: `src/vitasense/scenarios/enabled.json` (status and reason), `specs.py` (rule, passes), `registry.py` (names), `scenarios/packs.py` (site packs), `scenarios/verifier_cal.json` (verifier thresholds), `evals/validation/*.md` (validation records). Deep dives: [scenarios/person_safety.md](scenarios/person_safety.md), [scenarios/site_traffic.md](scenarios/site_traffic.md), [KNOWN_PEOPLE.md](KNOWN_PEOPLE.md), [COVERAGE_PLAN.md](COVERAGE_PLAN.md).

## Policy

**Only `validated` scenarios can produce alerts.** The gate (`enabled.py`, `is_enabled`) is applied in `detect()`, in `scenarios.run_for_video`, in the scenario list the UI shows, when alerts are loaded or merged (stale rows are dropped), and in `scripts/build_demo.py`. A scenario not listed in `enabled.json` is `withdrawn`.

| Status | Meaning |
|---|---|
| `validated` | Emits alerts; shown in Alerts and offered in the per-source Scenarios dialog |
| `candidate` | Rule exists; `detect()` returns nothing and alerts are hidden. May be run for validation with `build_demo.py --include-candidates` |
| `needs_revalidation` | Was validated (under the old VLM gate or an older rule), has not met the bar with the current verifier; hidden |
| `withdrawn` | Excluded (not observable in CCTV) or removed by the reviewer. Entries marked `stub_rule` get a no-op rule |

Per-alert withdrawals use `alerts.SUPPRESSED_PAIRS` (video, scenario), see [OPERATIONS.md](OPERATIONS.md).

### What changed when the VLM was removed (2026-11-17)

Every alert now has to pass the mandatory lightweight verifier (`scenarios/verifier.py`, thresholds in `scenarios/verifier_cal.json`): persistence, saved evidence crops, specialist agreement, and a zero-shot CLIP margin of positive against hard-negative prompts (optional few-shot probe). Scenarios that had been validated with the Qwen3-VL gate were therefore all re-gated with `scripts/eval_verifier.py`. Only 6 (fall) and 19 (night intrusion) met the bar. The other previously validated scenarios (4, 11, 14, 17, 26, 28, 38, 42, 45) are `needs_revalidation` and hidden. The 21 older alerts in the demo lake are hidden until their scenarios are re-validated. Calibration and evaluation use the same clips, so the reported precision and recall are optimistic.

### Packs and per-source selection

`scenarios/packs.py` defines site-type packs; the Sources > Scenarios dialog offers a pack plus individual validated scenarios per source (saved in `.vitasense/sources.json`), and **Save and analyse** runs only what is selected. Pack membership (hidden scenarios are listed but cannot alert):

| Pack | Scenario ids |
|---|---|
| `indoor_residential` | 3, 4, 6, 9, 10, 11, 17, 19, 27, 37, 45 |
| `outdoor` | 11, 19, 26, 27, 28, 29, 35, 38, 45 |
| `parking` | 26, 27, 28, 29, 34, 35 |
| `industrial` | 6, 11, 26, 28, 41, 42, 43, 45 |
| `office` | 3, 6, 10, 11, 26, 27, 28, 45 |

Today only 6 and 19 are selectable in any pack.

### How to promote a scenario

Full text: [COVERAGE_PLAN.md section 6](COVERAGE_PLAN.md#6-how-to-promote-a-scenario-registry-gate). Summary:

1. Collect labelled-by-eye footage: at least 5 positive and 8 negative clips, fixed camera, from independent sites (not repeated clips from one camera). Labels go in `evals/validation/verifier_labels.json`.
2. Run `PYTHONPATH=src .venv/bin/python scripts/eval_verifier.py scores --ids <id>` then `calibrate --ids <id>` (threshold = lowest value with 0 false-alarm clips; writes `verifier_cal.json` and `evals/validation/<id>.md`).
3. Bar: >= 5 positive clips, >= 8 negative clips, 0 false-alarm clips, recall >= 50%. `calibrate --promote` updates `enabled.json`; otherwise edit the entry by hand (`status: "validated"`, `reason`, `validation_evidence`).
4. If the rule source changes later, set `needs_revalidation`.

## Catalogue

Scenario passes: coco = YOLO11n tracks, pose, fire, weapon, ppe, forklift. The verifier applies to every alert; scenarios 3, 9 and 37 are specialist-only (identity resolver / audio tagger own the evidence).

### Validated (2): emit alerts

| ID | Name | Cue | Footage / evidence | Known limits |
|---|---|---|---|---|
| 6 | Fall detection | Pose torso angle + box aspect: upright to lying within 4 s, peak drop >= 0.25 body-heights/s, still >= 2 s ([person_safety.md](scenarios/person_safety.md)) | Verifier threshold 0.5: 16/25 staged-fall positives alerted, 0/36 negative clips ([evals/validation/6.md](../evals/validation/6.md)); no fall clip is in the demo list, so no demo alert | **Recall 64%**; staged data (GMDCSA24, 4 actors); misses seated/head-on/too-fast falls; real elderly falls untested; calibrated on the same clips |
| 19 | Night intrusion | Person track in low-light frames | Threshold 0.939: 5/6 positives alerted (rule alone 6/6), 0/31 negatives (rule alone 11/31) ([19.md](../evals/validation/19.md)) | Only 6 positive clips; needs more night negatives (animals, headlights); no ROI; calibrated on the same clips |

### Needs revalidation (9): hidden

| ID | Name | State |
|---|---|---|
| 4 | Door/window open | Formerly validated with the VLM; not enough labelled footage to re-validate |
| 11 | Smoke/fire ("kitchen") | Bar not met with the verifier: 9 pos / 22 neg clips, 1 false-alarm clip, recall 0.444 ([11.md](../evals/validation/11.md)). Footage was a locker room, not a kitchen |
| 14 | Short-circuit / sparking | Formerly validated with the VLM; not enough labelled footage; cannot tell sparks from lights, welding or camera artefacts |
| 17 | Pet activity (distress) | Formerly validated with the VLM on n = 1 positive; not enough footage |
| 26 | Perimeter intrusion | Formerly validated with the VLM; not enough footage; without ROI any person counts (flagged `default_roi`) |
| 28 | Loitering | Bar not met: 3 pos / 26 neg clips, 0 false alarms, recall 0.0 ([28.md](../evals/validation/28.md)). Rule tightened: real tracker ids (no relinking), upright person (h:w >= 1.55, no chair/laptop overlap), extent 0.06-0.25 of frame, path >= 0.05, >= 30 s, optional dwell and exclusion zones. The single "Loitering" scenario replaces the former "Suspicious loitering" name. No genuine loitering clip on disk; needs >= 5 real loitering clips |
| 38 | Firework/explosion | Bar not met: 12 pos / 31 neg clips, 3 false-alarm clips, recall 0.25 ([38.md](../evals/validation/38.md)) |
| 42 | Unsafe worker | Formerly validated with the VLM; not enough footage; needs a danger ROI to be meaningful |
| 45 | Smoke/fire ("construction site") | Same fire detector and numbers as 11 ([45.md](../evals/validation/45.md)); "construction" is a context claim |

### Candidates (18): rule exists, no alerts

The verifier column was dropped: every candidate would go through the verifier cascade once promoted (identity and audio scenarios 3, 9, 37 and count-style scenarios rely on the specialist, not on the CLIP margin).

| ID | Name | Cue | Why not validated |
|---|---|---|---|
| 3 | Stranger alert | Enrolment-based: a person track matching no enrolled known person ([KNOWN_PEOPLE.md](KNOWN_PEOPLE.md)) | Needs >= 5 stranger and >= 8 known cases with 0 false alarms; SFace on CCTV faces (mostly < 40 px) resolves few tracks; 36 quality faces in the whole evaluation. See "Stranger redesign" below |
| 5 | Package delivery | Person visit then a COCO bag object or residual blob stays >= 6 s on a fixed camera | 0/3 positives fire; parcel is not a COCO class, needs an open-vocabulary detector ([5.md](../evals/validation/5.md)) |
| 9 | Cry detection | EfficientAT mn10_as audio tagger ("Baby cry", "Crying") | ESC-50: precision 0.97, recall 0.75 (40 positives, thr 0.20); no real video with cry audio; the box is a person region or the whole frame |
| 10 | Sudden collapse | Same pose rule as 6, strict (<= 2 s, >= 0.5 bh/s, down >= 4 s, no recovery in 3 s); shares `event_group` with 6 | No footage of a person staying down >= 4 s (staged clips end 1-3 s after the fall); with the verifier 2/25 positives alert, 0/36 negatives, recall 0.08 ([10.md](../evals/validation/10.md)) |
| 13 | Stove left on | COCO oven/microwave + flame, or nobody present for 30 s | Not validated; burner state not observed |
| 16 | Child near balcony/window | Person in window ROI, height < 60% of frame, no taller person nearby | Not validated; needs staged footage |
| 27 | Weapon (knife/gun) | `weapon_yolov8_cctv.pt`, conf >= 0.5 in >= 3 samples over >= 1 s, then the CLIP verifier (weapon vs phone/tool prompts) must agree. `weapon_mode='flag_any'` (config, off by default) flags any single confirmed hit at conf >= 0.6 | **Hidden until real weapon footage exists.** Only 1 positive clip on disk (UCF Shooting002, low-res): 0/1 alerted, 0/22 negatives, bar not met ([27.md](../evals/validation/27.md)). Weak on small/occluded items |
| 29 | Abandoned object | Bag class static and unattended >= 20 s, fixed camera only | No valid positive footage (candidate clips are moving-camera or fisheye); 1 false alarm on a checkout counter ([29.md](../evals/validation/29.md)) |
| 31 | ANPR | Apple Vision OCR on large vehicle crops (width >= 400 px) | No legible plates anywhere (vehicles 246-700 px wide); hidden ([31.md](../evals/validation/31.md)) |
| 32 | Speeding | Calibrated homography or px/m only | Unavailable without calibration; only synthetic logic tests; estimator does not scale linearly ([32.md](../evals/validation/32.md)) |
| 33 | Wrong-way | Configured lane direction only | Unavailable without config; only synthetic reversed-playback test ([33.md](../evals/validation/33.md)) |
| 34 | Parking occupancy | Vehicles stationary >= 30 s, optional slot polygons; a count, not an alert | 3 independent positive sites (need 5); slot mode and "waiting at a light" untested ([34.md](../evals/validation/34.md)) |
| 35 | Vehicle type | COCO car/truck/bus/motorcycle/bicycle per track; EV not observable | 4 independent positive sites (need 5); vans/pickups labelled truck ([35.md](../evals/validation/35.md)) |
| 37 | Glass-breaking sound | EfficientAT audio tagger ("Shatter", "Glass") | ESC-50: precision 0.79, recall 0.375 (thr 0.30); mixed-in tests on two demo beds detected 3-4 of 5 events at 20 dB SNR; no real footage |
| 39 | Crowd density | Persons (rolling median) in optional ROI over a threshold for >= 4 s | 2/9 positives fire; detector saturates at ~12-15 persons; busy room equals crowd ([39.md](../evals/validation/39.md)) |
| 40 | Protest / rally | >= 12 persons for >= 3 s | Not validated; intent is semantic |
| 41 | PPE compliance | Per-track helmet/vest presence ratio; item must be evidently mandatory | No real positive; `ppe_yolov8n` hallucinates helmets in a store and misses real ones; no "missing" classes ([41.md](../evals/validation/41.md)) |
| 43 | Forklift risk | Specialist forklift detector, moving forklift, person inside a forklift-length-scaled danger zone | Detector works (28 clips) but no clean positive; the former VLM said yes on a likely false candidate ([43.md](../evals/validation/43.md)) |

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

These only matter once the scenarios are re-validated; today the scenarios are hidden anyway.

| Video | Scenario | Reason |
|---|---|---|
| `factory_press_line_camA_compilation.mp4` | 28 | Spurious loitering (seated machine operator, normal work); 28 is now `needs_revalidation` so this applies once re-validated |
| `factory_press_line_camA_compilation.mp4` | 26 | Intrusion alert not valid on this compilation |
| `night-intruder.mp4` | 38 | Whole-frame IR flash on night video, not a firework/explosion |
| `night_home_invasion_cam11.mp4` | 38 | Whole-frame IR flash on night video |

## Stranger redesign (scenario 3)

The old rule ("any new person after an empty scene") produced alerts that really meant "unfamiliar person at night", so it was withdrawn and replaced by an **enrolment-based** rule: a person is a stranger only if they match nobody in the gallery linked to the source. Without a gallery the rule emits nothing. Recognition uses face detection and embedding (YuNet + SFace) on the 12 largest frames of each track, a weak body-appearance tier (supporting only), and a decision of `known` (cosine >= 0.40), `stranger` (>= 2 quality faces all < 0.10), or `unresolved` (never alerts). The verifier does not judge identity (specialist-only). It remains a candidate because CCTV faces are too small: 80% of tests end unresolved at the default thresholds and 2 of 60 strangers were flagged (0 false alarms on 11 known tests). Results are shown in the Known people dialog and in the Alerts "Stranger check results" panel, not in the alert feed. Details and the promotion bar: [KNOWN_PEOPLE.md](KNOWN_PEOPLE.md).

## Doc/code notes

* `COVERAGE_PLAN.md` is dated 2026-11-16 and predates the VLM removal; its VLM-based verification steps are superseded by `scripts/eval_verifier.py`. It describes a `scripts/validate_scenario.py` and `rules_*.py` split; the script does not exist (promotion uses `eval_verifier.py --promote` or a manual `enabled.json` edit), and `rule_hash` is never filled.
* `enabled.json` statuses and reasons are the source of truth; for 4, 14, 17, 26 and 42 the reason says there is not enough labelled footage to re-validate (see `evals/validation/verifier_labels.json`).
* `specs.py` keeps older notes for some ids (e.g. 28 "0.45-frame extent") that are overwritten later in the file; the later text is current.
* `packs.py` lists scenario 36 (gunshot) support for lake detectors but 36 is withdrawn, so it is in no pack.
