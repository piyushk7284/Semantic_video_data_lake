# VitaSense scenario coverage plan

> **Historical (2026-11-16) planning document.** It predates the removal of the VLM (2026-11-17). Wherever it says "VLM", "VLM stage", `verify.py` or `verify_batch.py`, read: the mandatory lightweight CLIP verifier (`scenarios/verifier.py`, thresholds in `scenarios/verifier_cal.json`, calibrated by `scripts/eval_verifier.py`). Current statuses are in [SCENARIOS.md](SCENARIOS.md) and `src/vitasense/scenarios/enabled.json`: only 6 and 19 are validated. The "Suspicious loitering" name was dropped; scenario 28 is now "Loitering". Scenario packs (`scenarios/packs.py`) and per-source scenario selection were added after this plan.

Date: 2026-11-16. Status: proposal, no code changed. Author: Scenario Coverage Architect (read-only audit).

Policy: a scenario emits alerts only if it is `validated` (documented positive + negative check). Everything else is hidden from alerts and from the UI scenario list.

Caveat on sources: dataset names and licences below come from model knowledge and the repo's own manifests; no download was attempted. Every URL/licence must be re-checked at download time and recorded in `demo_sources/sources.json` (the existing provenance format). Items already on disk are marked `[disk]`.

## 1. Audit of what is on disk

| Location | Size | Usable for |
|--|--|--|
| `demo_sources/` (9 clips) | 693 MB | `locker_room_fire_315s` (11, 38, 45; 14 only "likely"), `home_ring_indoor_break_in_wm` (3, 4), `night_home_invasion_cam11` + `night-intruder` (19, 26), `dogs_cctv_yard` (17), `factory_forklift_aisle_compilation` (43 pos), `factory_press_line_camA_compilation` (41/42, mostly compliant -> negatives), `road_intersection_thailand_fixed` (35, 34/39 weak), `parking_lot_wide_fixed_0_154s` (34) |
| `demo_dataset/` (31 clips, 304 MB, manifest.json) | 304 MB | fall_staged__gmdcsa24_1-3 (6), collapse_staged__gmdcsa24_1-2 (10), sleeping_bed__gmdcsa24_1-2 (8), package_delivery__yt_1-3 (5), night_intrusion__sapol_1-5 + wikimedia_1 (19, 3, 4, 26), unsafe_worker__mendeley_1-4 (42), forklift_overload__mendeley_1-2 + forklift_accident__yt_1 (43), highway_traffic__tmrqld_1 (35, 32), parking_lot__yt_1 (34, 35), protest_rally__wikimedia_1-2 (40), pet_glass_break__furbo_1 (37, has audio?), gunshot_audio_candidate__wikimedia_1 (audio only test), stranger_near_vehicle__ring_1 (28 neg/weak), occupancy_retail__wikimedia_1 |
| `demo_sources_candidates/pet/` | 70 MB | pet clips: dogs_cctv_yard (pos), cats_playfight_bed (neg) |
| `uploaded_videos/` (46 old clips, 1.1 GB) | | Useful: `Explosion005_x264`, `Arson014_x264` (UCF-Crime; research-only licence, do not redistribute), `Robbery032/Stealing002/Arrest005/Assault014/RoadAccidents001-2` (UCF-Crime), `child-balcony-risk`, `03_child_unattended_balcony_window_clear`, `05_abandoned_package_and_loitering_1080p`, `08_weapon_robbery_and_stealing_1080p`, `worker-zone-detection` (PPE compliant = negative), `chemical-fire-smoke`, `sudden-flame-ignition`, `fire-and-smoke-forest`, `highway_traffic_monitoring_1080p`, `traffic_intersection_dense_1080p`, `parking_lot_perimeter_cctv_1080p`, `restricted-zone-intrusion`, `lobby-loitering-anomaly`, `retail-aisle-loitering`, `street-walking`, `people-detection`, `town-center-pedestrians.avi` (Oxford Town Centre, annotated dataset, fixed camera, dense walkers; good for 39/28 negatives/positives), `classroom`, `supermarket_checkout` |

Provenance warning: several `demo_dataset` clips are YouTube-CC flagged and several `uploaded_videos` clips have unknown licence (`sample_videos_demo` mixed). Fine for internal validation; do not ship.

Existing detection assets: YOLOv8 COCO tracks, `yolov8n-pose.pt`, `firedetect-11s.pt`, `fire_smoke_yolov8n.pt`, `ppe_yolov8n.pt`, `weapon_yolov8_cctv.pt`, librosa DSP in `detectors/audio_events.py` (cry/glass heuristics, not trained), `GunshotDetector` (OpenCLIP + onset), Apple Vision OCR in `detectors/ocr.py`, VLM verify (`verify.py`, 4B VLM, contact sheets).

## 2. Per-scenario verdicts

Feasibility classes: **A** doable with current models; **B** needs new/better model (<= 8 GB local); **C** needs per-camera calibration/config; **D** needs audio model; **X** not observable, exclude permanently; **W** already withdrawn by user (stays withdrawn).
Footage rule for all: fixed camera, < 10 min, unannotated (ignore labels), decent quality.

| # | Scenario | (a) Signal needed | (b) In codebase | (c) Class | (d) Footage / sources | Recommendation |
|--|--|--|--|--|--|--|
| 1 | Face unlock | Face embedding match against enrolled gallery | `rule_presence` (person dwelling at door ROI): not face unlock | B + enrolment (InsightFace buffalo_s/l ~0.3 GB, or ArcFace ONNX) | Needs consented own recordings (3+ people enrol, 3 pos clips, 3 stranger clips). No public fixed-camera dataset with identities and licence | Unlock is an actuation, not an alert. EXCLUDE as alert (X). At most a "known person at door" event in a later phase |
| 2 | MFA (face+badge+gesture) | Badge detection + face + gesture | `rule_presence`, VLM guess | X | Badge at CCTV range is not resolvable; gesture undefined | EXCLUDE permanently |
| 3 | Stranger alert | Identity not in household gallery | `rule_new_person` (any new person after empty scene): not identity. Current verified alerts really mean "unfamiliar person at night" | B + enrolment (same InsightFace) | `[disk]` sapol_2/3/4, home_ring_indoor_break_in_wm (pos-like). Negatives: enrolled resident clips, own recordings | HIDE until gallery enrolment exists (WP-9). Existing alerts are relabelled to 19 where night/IR, else dropped |
| 4 | Door/window open | State change of door/window ROI (open vs closed) | `rule_door` ROI frame-diff, noisy without ROI | C (ROI per camera) + VLM check | `[disk]` sapol_2, sapol_4 (pos). Negatives: any static-door clips with people walking past (`demo_dataset/night_intrusion__*` no, use `classroom`, `lobby-loitering-anomaly`). Add 3-5 clips from Pexels/Mixkit of a door opening, fixed shot | Keep, require ROI; whole-frame fallback must not alert |
| 5 | Package delivery | Courier + parcel at door | `rule_package` COCO bags only | B (open-vocab OWLv2/YOLO-World ~0.5 GB, or YOLOv8 fine-tuned on Roboflow "package" datasets) | `[disk]` package_delivery__yt_1-3 (pos). Need 5 neg (porch, person without parcel). Sources: Roboflow Universe package/parcel sets (check licence), Pexels "delivery porch" | Package work (WP-5) |
| 6 | Fall | Pose upright -> lying, stays down | `rule_fall` pose + bbox | A | `[disk]` GMDCSA24 fall_staged_1-3 (MIT). Get more from GMDCSA24 zenodo 10.5281/zenodo.12999906? (verify DOI; the ADL clips are negatives), UR Fall Detection dataset (Univ. Rzeszow, free research, fixed cam, ~70 seqs), Le2i (research request), CAUCAFall (Mendeley/Kaggle) | High value: validate with ADL negatives (sit, lie down deliberately, bend) |
| 7 | Heart attack / abnormal motion | Medical event | reuses fall rule | X for "heart attack" | n/a | EXCLUDE. Fold genuine "person down and unmoving" into 10 |
| 8 | Sleep monitoring | Sleep stage / apnea / restlessness | `rule_sleep` = person lying still 20 s | X for sleep quality. A only for "person lying in bed" | `[disk]` sleeping_bed__gmdcsa24_1-2 | EXCLUDE as claimed. Optional rename "bed occupancy" (low value) |
| 9 | Cry detection | Infant cry audio | `rule_audio` f0 heuristic | D (PANNs CNN14 ~330 MB, or YAMNet 3.7 MB; AudioSet "Baby cry, infant cry") | Audio: ESC-50 `crying_baby` (40 clips, CC BY-NC, 5 s), AudioSet clips (YouTube, skip), Freesound CC0/CC-BY baby cry. Video needs audio muxed; synthetic mux onto a fixed nursery/room clip is a logic test, label it so. Real CCTV with audio rarely public | Feasible audio-only. Alert only if source camera has audio; WP-4 |
| 10 | Sudden collapse | Abrupt fall, no recovery | `rule_fall` (variant) | A | `[disk]` collapse_staged__gmdcsa24_1-2; same ADL negatives | Merge dedupe with 6 so one event is not two alerts |
| 11 | Kitchen smoke/fire | Visible smoke/flame | `rule_fire` fire weights | A (fire weights); "kitchen" = VLM context | `[disk]` chemical-fire-smoke, sudden-flame-ignition, locker_room_fire (not kitchen). Negatives: `[disk]` many benign. Need kitchen: Pexels/Mixkit pan fire / cooking smoke, Wikimedia Commons fire videos, Kaggle fire datasets | Rename "indoor smoke/fire" unless kitchen footage found. Hard-negative needed: steam, cooking vapour, candle |
| 12 | Gas leak | Gas | VLM only | X | n/a | EXCLUDE permanently |
| 13 | Stove left on | Flame on burner + no person for N min | `rule_stove` COCO oven + flame | B (blue-flame detector, fine-tune) + C (stove ROI) | Stove close-ups on Pexels/Mixkit/Pixabay (mostly not fixed CCTV, check). Long unattended case needs > 10 min or compose | Low priority; likely stays hidden |
| 14 | Short-circuit / sparking | Spark/arc | `rule_flash` small bright transient | A weak; lookalikes: welding, lights | `[disk]` locker_room_fire onset (only "likely"). Need: Wikimedia/Pexels electrical spark/arc clips, welding as hard negative | HIDE; reconsider only if >= 5 true arc clips found |
| 15 | Overheating | Thermal | W | W | | stays withdrawn |
| 16 | Child near balcony | Child + balcony/window ROI + unattended | `rule_presence` height heuristics + VLM | A/C: person tall<60%, ROI | `[disk]` child-balcony-risk, 03_child_unattended (VLM said no child: negative-ish or bad pos). Need real fixed footage (Pexels "toddler balcony" unlikely). Staged own recording with consent is the realistic path | Needs staged footage; likely hidden |
| 17 | Pet distress | Animal interaction/burst + VLM | `rule_animal` multi-stage | A | `[disk]` dogs_cctv_yard (1 pos), cats_playfight (neg), `demo_sources_candidates/pet/*` | Validated on n=1 pos; needs more pos for sign-off |
| 18 | Elderly night wandering | | W | W | | withdrawn |
| 19 | Night intrusion | Person in low-light | `rule_perimeter` | A | `[disk]` sapol 1-5, wikimedia_1, night-intruder, night-mode-intrusion, night_home_invasion_cam11 | Validated; add >= 5 negatives at night (empty yard, animals, cars) |
| 20 | Occupancy | | W | W | | withdrawn |
| 26 | Perimeter intrusion | Person crosses ROI/line | `rule_perimeter` | C (ROI) | `[disk]` restricted-zone-intrusion, wikimedia_1, 04_perimeter_fence | Validated only with ROI; no-ROI alerts forbidden |
| 27 | Weapon (knife/gun) | Weapon visible | `weapon_yolov8_cctv.pt`, weak | B (better YOLO gun/knife, e.g. Roboflow gun datasets; VLM crop verify) | `[disk]` 08_weapon_robbery (VLM said no), Robbery032. Public: UCF-Crime (annotated by class only, research), Roboflow "gun detection", Kaggle "Weapon detection" images. Staged replica props only | HIDE until a measured model with real positives exists |
| 28 | Loitering | Person dwell >= 30 s in small area | `rule_loiter` | A | `[disk]` lobby-loitering-anomaly, retail-aisle-loitering, sapol_1, stranger_near_vehicle__ring_1. Negatives: street pedestrians, town-center | Rule exists; VLM could not confirm. Need ROI + annotated-by-eye positives. Medium |
| 29 | Abandoned object | Static bag, owner left | `rule_abandoned` COCO bag | A/B (bags often missed by COCO) | `[disk]` 05_abandoned_package..., 1080p_abandoned_package_4min (0 candidates: rule miss!). Public: PETS 2006 (abandoned luggage, fixed, academic), ABODA, AVSS 2007 / i-LIDS (not free) | Investigate misses first; open-vocab detector may be required |
| 31 | ANPR | Plate localisation + OCR | Apple Vision OCR on vehicle crops | B (YOLO plate detector + fast-plate-ocr / PaddleOCR, < 1 GB) + footage with >= 100 px plates | `[disk]` none usable (plates too small). Public: UFPR-ALPR (video-derived, request licence), CCPD (images), Roboflow plate sets; Wikimedia Commons gate/toll clips; Mendeley | Needs close-range camera; otherwise EXCLUDE |
| 32 | Speeding | Speed in km/h | `rule_speed` relative | C (px/m calibration) | `[disk]` highway_traffic__tmrqld_1. Public: BrnoCompSpeed (fixed cams, GT speeds, request), AI City 2018 speed track. Synthetic: play normal traffic at 2x as positive (logic test only) | Only with calibration; hide uncalibrated |
| 33 | Wrong-way | Direction vs lane direction | `rule_wrongway` inferred flow | C (lane vector) | Synthetic: reversed playback of `[disk]` highway/traffic clips (logic test); real: UCF-Crime none, AI City anomaly track (limited), Wikimedia dashcam excluded (not fixed) | Config lane direction; hide inferred mode |
| 34 | Parking occupancy | Stationary vehicles in slot polygons | `rule_parking` | A (counts) / C (slots) | `[disk]` parking_lot__yt_1, parking_lot_wide_fixed, parking_lot_perimeter_cctv. Public: PKLot / CNRPark+EXT (images, CC BY 4.0 / academic) | Doable now; this is a count, not an "alert". Needs defining alert semantics (lot full / space free) |
| 35 | Vehicle type | COCO class | `rule_vehicle_type` | A (car/truck/bus/motorcycle/bicycle only) | `[disk]` highway_traffic, traffic_intersection_dense, thailand intersection | Keep without "EV"; ok validation on disk |
| 36 | Gunshot | | W | W | | withdrawn (only revisit with a trained audio model + UrbanSound8K `gun_shot`) |
| 37 | Glass break | Glass shatter audio | `rule_audio` DSP heuristic | D (YAMNet "Glass"/"Shatter"; PANNs) | ESC-50 `glass_breaking` (40 clips), UrbanSound8K (no glass class), Freesound CC0; `[disk]` pet_glass_break__furbo_1 (check audio) | Audio-only; alert only on cameras with audio |
| 38 | Firework / explosion | Large flash + smoke/fire region + (audio) | `rule_flash` | A weak | `[disk]` Explosion005 (UCF-Crime), locker fire onset (flash, not firework), sudden-flame-ignition. Public: Wikimedia Commons fireworks (fixed tripod common) | Need 5 fireworks pos + 5 neg (headlights, lightning, camera flash) |
| 39 | Crowd density | Person count / density | `rule_count` >= 8 (YOLO) | A to B for dense (DM-Count / P2PNet ~ 100 MB) | `[disk]` town-center-pedestrians.avi, street_pedestrians, protest_rally__wikimedia. Public: ShanghaiTech (images), Mall dataset (fixed cam video, annotations ignored), UCSD Ped | Doable for medium density now; dense needs density model |
| 40 | Protest / rally | Crowd + banners/signs | `rule_count` >= 12 + VLM | A for "crowd gathering"; intent is semantic | `[disk]` protest_rally__wikimedia_1-2 (confirm fixed camera). Pexels/Wikimedia crowd clips | Rename "large crowd with banners" or hide |
| 41 | PPE compliance | Helmet/vest absent on person | `ppe_yolov8n.pt` + `rule_ppe` | A (models exist) / B (better weights) | `[disk]` worker-zone-detection, factory_press_line (all compliant = neg). Need non-compliant pos: Mendeley xjmtb22pff (CC BY 4.0), SHWD (images), Roboflow PPE, Pexels construction | High value; need 5+ pos |
| 42 | Unsafe worker | Danger-zone entry / no PPE / proximity to vehicle | `rule_proximity` + ROI | C (danger_roi) | `[disk]` unsafe_worker__mendeley_1-4 | Restrict to "worker in configured danger zone"; others dropped |
| 43 | Forklift risk | Forklift detection + person proximity | `rule_proximity` with truck class | B (forklift detector from Roboflow Universe YOLOv8, or OWLv2 "forklift") | `[disk]` factory_forklift_aisle_compilation, forklift_overload__mendeley_1-2, forklift_accident__yt_1 | WP-6; positives exist on disk |
| 44 | Worker fatigue | | W | W | | withdrawn |
| 45 | Construction fire | Fire/smoke on site | `rule_fire` | A | `[disk]` fire-and-smoke-forest, locker fire (not construction) | Validated for fire; "construction" is a VLM context claim: rename "outdoor/site fire" or find site footage (Pexels) |

Tally: A now: 6, 10, 11, 17, 19, 26(C), 28, 34, 35, 39, 41, 45 (plus 4 with C). B: 3, 5, 27, 29?, 31, 43 (1 via enrolment). D: 9, 37. X permanent: 2, 7, 8, 12 (1 as an alert). W: 15, 18, 20, 36, 44. Low value / likely stays hidden: 13, 14, 16, 31, 40.

Audio answer: local audio tagging is feasible. YAMNet (TF/TFLite, ~4 MB, 521 AudioSet classes) or PANNs CNN14 (~330 MB) both run in real time on CPU and include Glass, Shatter, Baby cry/infant cry, Gunshot, Explosion, Fireworks classes. AST (~350 MB) is more accurate but slower. Expect usable glass/cry detection (needs per-class threshold tuned on ESC-50 + negatives such as speech, TV, door slams, dog barks). Gunshot via AudioSet is unreliable; keep withdrawn. The real blocker is footage: most public CCTV clips have no audio, so the camera must have a microphone, and test sets must be (a) ESC-50 clips scored as audio-only, plus (b) at least 3 real clips with audio from Pexels/Wikimedia/own recordings.

Legal footage budget (<= 10 GB total, ~1 GB used): the plan below needs about 2-3 GB (many short clips). Avoid YouTube. Preferred: Wikimedia Commons (PD/CC), Pexels/Pixabay/Mixkit (licence permits use; fixed shots often), Zenodo/Mendeley/Kaggle/HuggingFace CC datasets, academic datasets via request (VIRAT, UCF-Crime already on disk, UCSD, UR Fall, PETS).

## 3. Enabled-scenarios registry (policy enforcement)

Single source of truth: `src/vitasense/scenarios/enabled.json` (checked in) plus a thin loader `scenarios/enabled.py` (new file, owned by WP-0).

```json
{
  "version": 1,
  "scenarios": {
    "4": {
      "status": "validated",            // validated | candidate | withdrawn | needs_revalidation
      "claim": "Door/window ROI changed from closed to open",
      "requires_config": ["roi"],        // alert refused if camera lacks these (no whole-frame fallback)
      "min_score": 0.45,
      "validation": {
        "validated_at": "2026-11-20",
        "reviewer": "initials",
        "rule_hash": "sha1 of rule source + spec defaults",
        "n_pos": 6, "n_neg": 8,
        "pos_clips": ["demo_dataset/night_intrusion__sapol_2.mp4"],
        "neg_clips": ["uploaded_videos/classroom.mp4"],
        "pos_recall": 0.83, "neg_false_alarms": 0,
        "verifier_threshold": 0.5,   // originally "vlm_agreement"
        "audit_file": "evals/validation/4.md"
      }
    }
  }
}
```

Promotion rules (`scripts/validate_scenario.py`, the only writer of status=validated): at least 5 positive and 8 negative clips (3/5 for audio scenarios on ESC-50 clip sets of 40/40), zero false alarms on negatives after the verifier stage (originally the VLM stage), >= 80% of positives alerted, plus a manual audit file listing each alert with a human yes/no and a reviewer name. If `rule_hash` changes, status becomes `needs_revalidation` and is treated as hidden. Any scenario not in the file, or with status != validated, is disabled.

Enforcement points (one function `is_enabled(sid, camera_cfg=None)`):
1. `scenarios/__init__.py::detect()` returns [] if not enabled; `list_scenarios()` filters to enabled (UI list) with `include_hidden=True` for admin only.
2. `specs.py`: replace the hardcoded `DISABLED` dict with registry-derived status (keep reasons in the JSON).
3. Alert read path (`src/vitasense/alerts/` loader, `ui/store.py`, `ui/views_alerts.py`) drops rows whose scenario is not enabled, so stale data cannot leak.
4. Lake write path (`lake/service.py`) refuses to persist alerts for non-enabled scenarios; `scripts/build_demo.py` selects only enabled ids.
5. Chat/search intent matching in `registry.py` excludes hidden scenarios.
6. Test `tests/scenarios/test_enabled_registry.py`: each validated entry has existing audit file, n_pos/n_neg minimums, matching rule_hash; no alert module imports a scenario id not in the registry.

## 4. Work packages (independent, no overlapping files)

Effort: S <= 0.5 day, M 1-2 days, L 3+ days. All verification goes through candidate rule -> VLM stage (`verify.py`/`verify_batch.py`) -> manual audit file, except audio WPs (audio score + manual audit) and calibration WPs (geometry check).

| WP | Scenarios | Approach | Files owned | Footage needed | Effort | Verification / precision proof |
|--|--|--|--|--|--|--|
| WP-0 Enabled registry | all | JSON + loader + enforcement hooks + validate script + test (section 3) | `scenarios/enabled.py`, `scenarios/enabled.json`, `scripts/validate_scenario.py`, `tests/scenarios/test_enabled_registry.py`, small edits to `scenarios/__init__.py`, `specs.py` | none | M | Test suite; unit test that disabled scenario cannot reach UI |
| WP-1 Fall/collapse validation | 6, 10 (merge dedupe) | Existing pose rule; thresholds tuned on ADL negatives; add dedupe between 6 and 10 | `scenarios/rules_fall.py` split out of `candidates.py` (owner of `rule_fall`, `rule_sleep`, `rule_fatigue` only), `evals/validation/6.md,10.md` | GMDCSA24 full set (ADL + falls, MIT), UR Fall (~2 GB subset), 5+ own fixed clips | M | >= 8 fall pos, >= 10 ADL neg, 0 false alarms, VLM agreement + audit |
| WP-2 Fire/smoke family | 11, 45, 38 (and 14 decision) | Fire weights + VLM context (kitchen/site); hard negatives (steam, headlights, welding); firework/explosion flash rule separation | `scenarios/rules_fire.py` (owner of `rule_fire`, `rule_flash`), `evals/validation/11,45,38.md` | Pexels/Mixkit/Wikimedia fireworks (5), kitchen smoke/fire (5), construction/site fire (3), steam/headlight negatives (8) | M | >= 5 pos / 8 neg per scenario; rename claims where context cannot be confirmed |
| WP-3 PPE / unsafe worker | 41, 42 | Run `ppe_yolov8n` on non-compliant footage; danger_roi for 42; evaluate better PPE weights (Roboflow/SHWD fine-tune) | `scenarios/rules_ppe.py` (owner `rule_ppe`, `rule_proximity` for 42 only), `weights/` new PPE file | Mendeley xjmtb22pff full set (CC BY 4.0), Pexels construction, `[disk]` worker-zone neg | M | >= 6 pos / 8 neg; per-class (helmet, vest) recall measured |
| WP-4 Audio events | 9, 37 | Add `detectors/audio_tagger.py` (PANNs CNN14 or YAMNet), per-class thresholds, replace heuristics in `audio_events.py` | `detectors/audio_tagger.py`, `detectors/audio_events.py`, `rule_audio` only in a new `scenarios/rules_audio.py` | ESC-50 (glass_breaking, crying_baby + 38 other classes as neg), Freesound CC0, 3+ real clips with audio | M | 40 pos / 160 neg audio clips from ESC-50; ROC + threshold at <= 2% FP; 3 real video clips manually audited |
| WP-5 Package delivery + abandoned object | 5, 29 | Open-vocab detector (OWLv2 or YOLO-World) for parcel/bag/box; static + owner-left logic; diagnose why `rule_abandoned` fires 0 on disk clips | `detectors/openvocab.py`, `scenarios/rules_objects.py` (owner of `rule_package`, `rule_abandoned`, `static_objects`) | `[disk]` package_delivery__yt_1-3, abandoned clips; PETS 2006 (abandoned luggage), Roboflow package sets, Pexels porch | L | >= 5 pos / 8 neg each; VLM agreement + audit |
| WP-6 Forklift risk | 43 | Forklift detector (Roboflow YOLOv8 forklift or OWLv2), person-forklift proximity + approach velocity | `detectors/forklift.py`, `scenarios/rules_industrial.py` (owner `rule_proximity` for 43) | `[disk]` forklift clips (4); negatives: forklift without people nearby; press-line clips | M | >= 5 pos / 6 neg |
| WP-7 Traffic geometry (speed, wrong-way, parking, vehicle type) | 32, 33, 34, 35 | Per-camera calibration file (`px_per_m`, lane vector, slot polygons); wrong-way and speed require calibration or stay hidden; synthetic positives (reverse/2x playback) for logic tests only | `scenarios/rules_traffic.py` (owner `rule_speed/wrongway/parking/vehicle_type`), `config/cameras.yaml` schema | `[disk]` highway/intersection/parking clips; BrnoCompSpeed (request) for real speed GT | M | 35, 34: validate counts on disk clips. 32/33: >= 5 real positives or stay hidden; synthetic ones labelled as such |
| WP-8 Perimeter/night/loitering/door | 4, 19, 26, 28 | Enforce ROI config; loiter thresholds; hard negatives for night (animals, headlights) | `scenarios/rules_perimeter.py` (owner `rule_perimeter`, `rule_loiter`, `rule_door`) | `[disk]` sapol set + 8 negatives (night yard, cat/fox, wind), 5 door clips from Pexels | M | >= 5 pos / 8 neg each; audit file |
| WP-9 Identity (stranger) | 3 (1 optional) | InsightFace enrolment gallery; "unrecognised face" only when a gallery exists | `detectors/face_id.py`, `scenarios/rules_identity.py`, `ui/` enrolment view (coordinate with UI agent) | Consented own clips (3 enrolled, 3 unknown) | L | >= 5 known pass-by (no alert), >= 5 unknown (alert) |
| WP-10 Crowd / protest | 39, 40 | Add density model (DM-Count/P2PNet) for dense scenes; protest = crowd + banner VLM check | `detectors/crowd.py`, `scenarios/rules_crowd.py` (owner `rule_count` for 39/40) | `[disk]` town-center, protest_rally; Wikimedia/Pexels crowd clips; Mall dataset | M | counts vs by-eye count within 20% on 10 frames; >= 4 pos / 6 neg |
| WP-11 Weapon | 27 | Better gun/knife model (Roboflow YOLOv8 gun, fine-tune), crop verification | `detectors/weapon.py`, `scenarios/rules_weapon.py` | Roboflow/Kaggle weapon images, staged prop clips (consent), `[disk]` Robbery032 | L | Hidden until >= 5 real pos clips; high-risk, last |
| WP-12 ANPR | 31 | Plate detector + fast-plate-ocr | `detectors/plates.py`, `rule_anpr` | UFPR-ALPR, own gate footage | L | CER on 50 plates; otherwise EXCLUDE |
| WP-13 Pet extension | 17 | Validate on more clips (n=1 pos today) | `evals/validation/17.md`, `scenarios/rules_pets.py` (`rule_animal`) | Pexels/Wikimedia pet clips + Mendeley pet datasets | S | >= 5 pos / 5 neg |
| WP-14 Stove / child balcony / sparking | 13, 14, 16 | Likely stay hidden; investigate only if footage found | `scenarios/rules_home.py` | consented staged recordings | L (optional) | same gate |

File collision rule: `candidates.py` is shared today; first step of WP-0/1 is to split it into `rules_*.py` modules (each rule function owned by exactly one WP) with `candidates.py` re-exporting, so WPs run in parallel without write conflicts. `specs.py` entries are changed only via `enabled.json` by WP-0.

## 5. Top-10 highest value / lowest risk

1. WP-0 Enabled registry (policy compliance; prerequisite for everything).
2. WP-8 Night intrusion + perimeter + door (footage on disk; 19/26/4 already alert).
3. WP-2 Fire/smoke (11, 45) with hard negatives; rename claims honestly.
4. WP-1 Fall/collapse (6, 10): staged MIT data on disk, public ADL negatives.
5. WP-3 PPE/unsafe worker (41, 42): Mendeley data CC BY 4.0, models exist.
6. WP-7a Vehicle type + parking counts (35, 34): data on disk, pure counting.
7. WP-4 Audio glass-break/cry (37, 9): ESC-50 gives 40 pos / 160 neg labelled audio at near-zero download cost.
8. WP-6 Forklift risk (43): positives on disk, needs detector only.
9. WP-13 Pet distress extension (17): already working, needs more evidence.
10. WP-5 Package delivery (5): 3 positives on disk, open-vocab detector, plus abandoned-object diagnosis (29).

Defer / probably exclude: 1, 2, 7, 8 (sleep quality), 12, 13, 14, 16, 27, 31, 40 until footage and a model exist; keep 15, 18, 20, 36, 44 withdrawn.

## 6. How to promote a scenario (registry gate)

The gate is implemented in `src/vitasense/scenarios/enabled.json` + `enabled.py` (`is_enabled(sid, include_candidates=False)`, `status(sid)`). Statuses: `validated` (emits alerts, shown in UI), `candidate` (rule exists but `detect()` returns [], alerts are dropped by `alerts.load_alerts`/`merge_alerts`, hidden from the UI scenario list and the New-alert-rule dialog), `withdrawn` (excluded or removed by the reviewer; `stub_rule` entries get a no-op rule), `needs_revalidation`. To promote a candidate: run it on labelled clips with `scripts/build_demo.py --include-candidates --videos ...` (validation runs only), have a reviewer audit every alert into `evals/validation/<id>.md` (yes/no per alert, reviewer name, >= 5 positive and >= 8 negative clips, zero false alarms after the verifier stage, >= 50% of positives alerted as implemented by `scripts/eval_verifier.py`; the original plan said >= 80% and a VLM stage), then edit the scenario entry in `enabled.json`: set `status` to `validated`, update `reason`, and fill `validation_evidence` (audit file path) and optionally `rule_hash`. If the rule source changes later, set the status to `needs_revalidation`. Per-video withdrawals stay in `alerts.SUPPRESSED_PAIRS`.
