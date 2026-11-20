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
| 6 | Fall detection | **v3 learned pose-sequence classifier** (`scenarios/rules_fall_ml.py`, model `fall_model.json`): gradient-boosted trees on 0.5 s windows of body-height-normalised skeleton/box dynamics from yolov8n-pose + COCO persons at 6 fps, hysteresis-decoded; the model score is the verdict (CLIP stage 2 did not help). The hand-set v2 rule (`rules_fall.py`) is kept as baseline and for scenario 10 | **Candidate, not promoted** (`needs_revalidation`). Held-out test (199 pos / 237 neg videos): precision 0.81, recall 0.64, 18/237 false-alarm videos (v2: 0.68 / 0.39 / 26); bar is 0 false-alarm videos with recall >= 0.5. Demo: source pack `fall_care`, query `person falling` -> `fall_events.py` (sensitive point hi 0.5: P 0.65 / R 0.72 on test). See docs/EVALS.md 3.12 |
| 19 | Night intrusion | Person track in low-light frames | Threshold 0.939: 5/6 positives alerted (rule alone 6/6), 0/31 negatives (rule alone 11/31) ([19.md](../evals/validation/19.md)) | Only 6 positive clips; needs more night negatives (animals, headlights); no ROI; calibrated on the same clips. **Re-measured 2026-11-17 on a larger held-out set** (flags section below): with the new track rule and the CLIP verifier at its calibrated threshold, test night-demo clips 6 pos / 40 normal negatives: 0 false-alarm videos, video-level hit 5/6, but event-level recall (IoU >= 0.3, whole-clip labels) only 0.125, and all 14 test positives incl. derived UCF burglary 0.33. Status unchanged here; the lead should decide whether the event-level number demotes it |

### Needs revalidation (9): hidden

| ID | Name | State |
|---|---|---|
| 4 | Door/window open | Formerly validated with the VLM; not enough labelled footage to re-validate |
| 11 | Smoke/fire ("kitchen") | Round 2 (held-out, 2026-11-17): pipeline = fire detector + persistence >= 11.9 s + red-lamp (brake light) gate + CLIP 0.716; test 16 pos / 90 neg videos, 0 false-alarm videos, event recall 0.59 (meets the numeric bar) but only on coarse whole-clip positives: fine-labelled UCF Arson test 0/5 events. **Withheld from promotion.** The old rule alone false-alarms on 47 of 101 negative videos (hard cuts, lamps) and on car lights in the road demo clip; the cue redesign (cut-aware persistence, 2-detector agreement) is 0/101 ([11.md](../evals/validation/11.md), [fire_cues_fit.md](../evals/results/fire_cues_fit.md)) |
| 14 | Short-circuit / sparking | Formerly validated with the VLM; not enough labelled footage; cannot tell sparks from lights, welding or camera artefacts |
| 17 | Pet activity (distress) | Formerly validated with the VLM on n = 1 positive; not enough footage |
| 26 | Perimeter intrusion | Formerly validated with the VLM; not enough footage. **Rule changed**: now a virtual fence that REQUIRES a configured `roi` or `line`; with no zone it returns nothing (the old 'any person counts' fallback fired in 36/40 normal test videos at rule level). Cannot be evaluated: no open footage has zone annotations |
| 28 | Loitering | **Re-measured 2026-11-17 (MOT-derived positives, 40 normal negatives per split): old rule recall 0 at 3 false-alarm videos; a body-height dwell variant (`flags.rule_dwell`) raised rule-level false-alarm videos to 17-21/40 and was NOT adopted.** Earlier: bar not met: 3 pos / 26 neg clips, 0 false alarms, recall 0.0 ([28.md](../evals/validation/28.md)). Rule tightened: real tracker ids (no relinking), upright person (h:w >= 1.55, no chair/laptop overlap), extent 0.06-0.25 of frame, path >= 0.05, >= 30 s, optional dwell and exclusion zones. The single "Loitering" scenario replaces the former "Suspicious loitering" name. No genuine loitering clip on disk; needs >= 5 real loitering clips |
| 38 | Firework/explosion | Round 2: not met. Pipeline test recall 0.07 with 1 false-alarm video; cue redesign recall 0.01 at 0 FA; flash alone 0.25 recall with 32/101 false-alarm videos (movie cuts, flashes). No open CCTV explosion set ([38.md](../evals/validation/38.md)) |
| 42 | Unsafe worker | Formerly validated with the VLM; not enough footage; needs a danger ROI to be meaningful |
| 45 | Smoke/fire ("construction site") | Same detector, rule and calibration as 11 (copied); not evaluated on construction footage ([45.md](../evals/validation/45.md)) |

Fire/smoke design (11, 45; code `detectors/fire_cues.py`, `scenarios/verifier.py`): specialist hit -> candidate; cheap temporal cues before CLIP: hits must persist >= 11.9 s (hysteresis), brake lights / red lamps rejected (`cue_red_ratio` > 0.5), optional same-shot length (`shot_dur`, hard cuts reset persistence) and second-detector agreement (`agree_hits`, fire_smoke_yolov8n) as verifier features, then CLIP. Known gaps: smoke vs fog is not separated by colour (only motion); fire-looking TV/monitor content and fireplaces are not suppressed; ingest-time hazard tags in `lake/data_lake.py` do not use these cues yet (see docs/EVALS.md, fire section).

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
| 27 | Weapon (knife/gun) | **Unvalidated alert (probable tier only), flags for the rest.** Fine-tuned single-class YOLO11n gun detector (`weights/gun_yolo11n_ft.pt`, `scripts/train_gun.py`, trained on native-resolution crops of the Gun Action Recognition dataset, scene-group split) on near-native frames (max side 1280, imgsz 960, 2 fps); one vote per sample time (conf >= 0.45), alert when >= 5 votes inside 3 s with max conf >= 0.75 and a person nearby; the per-time gun box becomes the alert's box timeline. CLIP is not used for this detector (zero-shot margin 0.2-0.5 for real guns vs 0.2-0.4 for negatives: no signal). Legacy `weapon_yolov8_cctv.pt` flags are used only when the new weights are missing (`weapon_ft=False` forces that) and the person-anchored high-res pass still adds flags. `weapon_hr_mode`/`weapon_ft` control the passes | **Unvalidated.** Held-out test frames (`evals/results/gun_frames.md`): handgun AP 0.96 at 1280 px / 0.98 at the 960 px used in the pipeline vs 0.29 for the old model (best downloaded 0.76); at 1280 px recall 0.74 and 6.7% No_Gun false-positive frames at the val-chosen threshold (frame level; temporal voting removes most of them), machine-gun recall 0.26. Held-out test clips end to end (21 handgun, 15 No_Gun, `scripts/eval_gun_frames.py` + `run_for_video`): 13/21 probable alerts, 0/15 false alarms; the 'possible' tier was 4 true / 7 false so it is switched off. Own CCTV clips (`cctv_gun_*`, Nashville, store counter) are still missed (small guns, different camera): staged dataset footage only |
| 29 | Abandoned object | COCO bag class static and unattended >= 20 s, fixed camera only (default). Opt-in `abandoned_mode='static'`: class-agnostic dual-rate background static-object detector (`detectors/static_object.py`) + owner-leaves logic | COCO rule sees 0 bags in 6/6 left-item clips (recall 0, 0 false alarms). Static detector: best dev-fit setting dev recall 1/4 at 0 false-alarm videos, test 0/2 with 2/40 false-alarm videos; not validated ([flags_abandoned_object.md](../evals/results/flags_abandoned_object.md)) |
| 30 | Fight | Learned pose-interaction window model (`scenarios/rules_violence.py`, `violence_model.json`: 28 features from yolo-pose + COCO + frame-difference energy, boosted trees fit on dev; strict point = sustained mutual altercation >= 2 s); fused with a CLIP zero-shot fight score (50/50, `scenarios/fight_clip.py`); CLIP verifier as second stage | Hi-res held-out test (XD-Violence; low-res clips dropped): P 0.39 / R 0.31, 2/62 false-alarm videos (old motion-burst rule: P 0.07 / R 0.23, 29/62). **Bar not met, candidate** ([evals/validation/30.md](../evals/validation/30.md)) | Movie fights, not CCTV; partly relies on global motion (dataset bias); legacy ingest `fight_alert` CLIP pair-crop tag over-fires on body contact (pickpocketing) SCVD CCTV clips (hi-res, clip-level labels): fused point flags 49/99 train and 6/12 test fights, 8/200 and 0/46 normal clips; the pose-only point flagged none. **Bar not met, candidate**; unvalidated alert |
| 53 | Aggression | Permissive operating point of the same model (one-sided strike / push, >= 1 s), flag tier | Test P 0.29 / R 0.41, 5/62 false-alarm videos. **Candidate** ([evals/validation/53.md](../evals/validation/53.md)) | A person lying on the ground can trigger it; verbal aggression not observable |
| 54 | Vandalism | Person dwelling at a parked vehicle/object with a limb inside its box and strong limb activity >= 6 s (`scenarios/rules_vandal.py`), then CLIP verifier | No hi-res annotated footage: recall unmeasured (1 own clip detected); false alarms 2/48 dev, 1/62 test normal videos. **Candidate** ([evals/validation/54.md](../evals/validation/54.md)) | Cue-based proxy; people at their own parked car are the confuser |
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

### Security flags: weapon, intrusion, dwell, abandoned (design, research, evidence)

Status 2026-11-17. Nothing here is promoted; weapon is a labelled flag tier. Numbers: `evals/results/flags_*.md` (harness `scripts/eval_flags.py`, `scripts/eval_flags_report.py`, `scripts/eval_flags_demo.py`; details in [EVALS.md](EVALS.md) section 3.9).

Literature basis (web research; the sources found are summaries, treat parameters as starting points):
* Weapons: tiny objects (guns, knives) in CCTV are the hard case; published pipelines use person detection first and then search inside each person's box, add temporal information (TYolov5) or pose, and still report confusable objects (phones, torches, staplers, remotes) as the main false-positive source. Trained weights are often available only on request. Hence: person/hand-zone context, per-time voting, a separate verifier, and a flag (not an alert) tier.
* Abandoned object (PETS2006 / i-LIDS AVSS): rule is an item stationary and its owner farther than a distance (3 m in the PETS2006 description) for a time (30 s), found with a slow-decay background model and owner association by the nearest person when the item appears. Hence the dual-background static detector + owner-leaves logic.
* Intrusion / dwell: zone (virtual fence) logic needs a defined polygon or line; dwell is track-based with time thresholds. Hence 26 refuses to run without a zone; 19 is a time-of-day (low-light) track rule.

What changed in code (`scenarios/flags.py`, `detectors/static_object.py`):
* 27: `weapon_flags` (votes, hand zone, tiers), person context from COCO plus the weapon model's own `person` class, verdict `flag`, `flags.json`, `enabled.json` `flag_tier: true`, verifier `flag_threshold`. `detect(..., include_flags=True)` is how flags run; plain `detect(27)` stays gated.
* 26 / 19: `rule_intrusion` (track >= 3 s, >= 3 hits, mean conf >= 0.4, height >= 0.12; 26 zone-required; entry must start outside and stay inside >= 1 s).
* 28: unchanged default (`rule_loiter`); `flags.rule_dwell` (body-height extent, night factor) is available but measured worse.
* 29: unchanged default; `abandoned_mode='static'` opt-in.

Honest limits: the weapon specialist does not separate weapon from non-weapon videos (positive demo clips reach conf 0.72-0.80, negative demo clips 0.39-0.79); the CLIP check is the only discriminator and misses 2 of 3 real-CCTV demo weapon clips. The nonweapon retail clip scores 0.786 against the 0.80 flag threshold (small margin). UCF/XD 'shooting' positives are event labels on movie/news footage, not 'weapon visible', so their recall is a derived-label number. 8 GB / speed: all rules run on cached 2 fps observations; the static detector costs ~0.1 s per second of 320 px video on CPU.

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
| 21-25, 46-50 | Desk occupancy, meeting room, co-working count, posture, lab PPE, garbage, flood, wild animal, streetlight, weather | Dropped by the user (`SKIP` in `build_demo.py`); not in `enabled.json`, so withdrawn by default |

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

## Road accident / vehicle collision flag (event tag `vehicle_collision`)

Not a registry scenario with its own id: the lake tags tracklets of a flagged vehicle pair `vehicle_collision` (search boost for "accident" queries, heuristic `contact_interaction`). Logic in `src/vitasense/lake/collision.py`, following Ijjina et al. (1911.10037: overlap triggers, a speed/trajectory anomaly after the overlap confirms), trajectory-conflict ideas (approach and closing speed as a TTC proxy) and the AI City track-4 stalled-vehicle cue.

1. Candidate: two tracks (vehicle-vehicle overlap >= 0.08 of the smaller box; vehicle-person >= 0.10) in contact for >= 2 sampled frames; tiny boxes (< 0.15% of the frame) and edge-clipped boxes are ignored.
2. They must have been approaching (centre distance shrinking >= 0.3 box widths in the 1.2 s before contact) and one must have been moving (>= 0.5 widths/s): parked cars, a person beside a car and perspective overlaps stop here. Coherent scene-wide motion (camera pan: >= 80% of >= 4 tracks) is subtracted.
3. Confirmation = post-contact anomaly: abrupt deceleration (a lone cue must remove >= 60% of speed, otherwise queueing at traffic lights flags), heading change >= 45 deg, stalled vehicle, or the track vanishing right after contact. Score threshold 0.65 (fit on dev).
4. The old rule (bare overlap + movement) is available with `VITASENSE_COLLISION_LEGACY=1`.

Measured (road_accident eval, test, event IoU >= 0.3): precision 0.09 to 0.43, recall 0.16 to 0.02, false alarms 169 to 2.7 per hour. High precision, low recall; limits in EVALS.md 3.10. The optional CLIP crop veto is a hook only, not enabled.

## Doc/code notes

* `COVERAGE_PLAN.md` is dated 2026-11-16 and predates the VLM removal; its VLM-based verification steps are superseded by `scripts/eval_verifier.py`. It describes a `scripts/validate_scenario.py` and `rules_*.py` split; the script does not exist (promotion uses `eval_verifier.py --promote` or a manual `enabled.json` edit), and `rule_hash` is never filled.
* `enabled.json` statuses and reasons are the source of truth; for 4, 14, 17, 26 and 42 the reason says there is not enough labelled footage to re-validate (see `evals/validation/verifier_labels.json`).
* `specs.py` keeps older notes for some ids (e.g. 28 "0.45-frame extent") that are overwritten later in the file; the later text is current.
* `packs.py` lists scenario 36 (gunshot) support for lake detectors but 36 is withdrawn, so it is in no pack.

## Face identity (3 and 52)

Scenario 3 flags strangers and 52 reports recognised enrolled people (both candidates, ArcFace resolver, `docs/KNOWN_PEOPLE.md`). For a source linked to a gallery, chat queries are answered from the stored stranger-check run (`scenarios/face_events.py`): `stranger` / `unknown person`, `known person` / `recognised`, an enrolled name (`Hannah Cloke`, `where is Hannah`), and `who is in the video`.
