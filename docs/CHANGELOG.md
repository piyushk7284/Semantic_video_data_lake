# Changelog

Plain-language record of changes, newest first. Dates come from git history and file/document dates; items marked "(reported)" were described to the documentation owner without a commit or artefact in the repo, so the exact day may differ. Nothing below was committed by the documentation pass itself.

## 2026-11-18

* **Hardcoding removed.** One query router (`answers.json` + registry keywords + sentence embeddings, measured on held-out queries) replaces five per-scenario word lists and the scenario-id literals in the UI; thresholds, prompts and id blocks moved to `tuning.json` with provenance; class lists to `taxonomy.json`; the duplicated inline specialist code in the legacy ingest path (which still created orphan weapon / PPE / pose rows) was deleted in favour of `ingest_specialists`; the dead 2,100-line legacy UI file (with a hardcoded demo-video table) was removed.
* **Fights on CCTV clips.** The fight point now averages the pose-interaction model with a CLIP zero-shot fight score (`scenarios/fight_clip.py`, no training; thresholds chosen on SCVD train only). On SCVD it flags 6/12 held-out fights with 0/46 normal clips flagged (the pose-only point flagged none); clip-level labels, short clips, small test. Two SCVD clips are demo sources and appear in Alerts as unvalidated fight alerts. The vandalism clip is also a demo source.
* **Cats are found.** A new `pets` specialist re-runs the COCO detector on cat/dog at up to 1280 px and adds only animals the primary pass missed; the yard video now returns its one clearly visible cat (48.3 to 56.4 s) for "cat". Cat and dog queries are exclusive: "cat" never returns dogs. Pet queries scan unseen sources on demand, like "gun". Limitation: species is the detector's call, and a few small pale animals are still called dogs.
* **Stage-record fix.** Recording a secondary pass on a video ingested before stage tracking used to create a "primary not done" record, so the next scan re-ingested the whole video and duplicated its rows. New records are now seeded from the stored rows.

## 2026-11-17 (VitaSense local-first overhaul)

* **Eval report added**: [EVALS.md](EVALS.md) documents every eval run so far (datasets, methods, reproduce commands, results, limitations, gaps). Headline: no scenario meets the promotion bar on held-out data (fall recall 0.00 to 0.28 on the larger sets), lake label wrong rate 48% on 200 audited crops, search headline P@1 0.150.

* **VLM removed entirely.** Qwen3-VL-4B and MLX (`mlx`, `mlx-vlm`) are gone from the pipeline, UI (the "Verify with VLM" button, automatic VLM check and settings; replaced by a CLIP relevance badge), service (`search(verify=...)`, `verify_event`), scripts (`bench_vlm.py` deleted) and `requirements.txt`. The VLM cost ~4 s per call and ~3.9 GB peak memory on the 8 GB M1.
* **New mandatory lightweight verifier** (`scenarios/verifier.py`, thresholds in `scenarios/verifier_cal.json`): temporal persistence, saved evidence crops, specialist-detector agreement, zero-shot OpenCLIP margin of positive against hard-negative prompts, optional few-shot probe. Alerts and `audit_rejected.json` rows carry `verifier_score`, `verifier_threshold`, `verifier_method`, `verifier_reason`. Calibrated with `scripts/eval_verifier.py` (calibration and evaluation on the same clips, so results are optimistic).
* **Re-gate.** All previously validated scenarios were re-validated without the VLM. Validated now: **6 fall** (16/25 positives alerted, 0/36 negatives, recall 64%) and **19 night intrusion** (5/6 positives, 0/31 negatives). Everything else is `needs_revalidation`, `candidate` or `withdrawn` (see `enabled.json`). The 21 older alerts in the demo lake are hidden until re-validated.
* **Scenarios.** One scenario named "Loitering" (28; the "Suspicious loitering" name and wording were removed). Weapon (27) stays a hidden candidate until real footage exists; a `weapon_mode: flag_any` option was added. New scenario packs in `scenarios/packs.py`: indoor_residential, outdoor, parking, industrial, office.
* **Per-source scenarios and staged ingest.** Sources > Scenarios selects a pack and scenarios per source (saved in `.vitasense/sources.json`). Upload starts only the primary ingest silently (`service.ingest_primary`); **Save and analyse** runs `ingest_secondary` (only needed specialists) and `scenarios.run_for_video`. `service.indexed_stages` reports completed stages.
* **LanceDB tuning.** `event_id` column with BTREE and other scalar indices, explicit Arrow schema, dedupe on `write_records`, batched writes (`VITASENSE_WRITE_CHUNKS`), `optimize` at the end of each video, narrow column scans, ingest state file `_ingest_state.json`, `nprobes`/`refine_factor` on vector search. `scripts/bench_lake.py` (run 2; machine loaded, timings noisy): `get_event_row` p50 13.8 -> 4.2 ms, `list_videos` 23.6 -> 3.6 ms, ANN query p50 12.4 -> 7.6 ms, fragments 104 -> 1 after optimize, 0 duplicates on re-ingest.
* **Model benchmark round 2** ([MODEL_SELECTION.md](MODEL_SELECTION.md) section 7): ViT-B-32 openai kept (best mean verifier AUC, 4-5x faster than SigLIP B/16 and MobileCLIP-S1/S2 on MPS); yolo11s kept over yolo11n, yolo26n and yolo26s.
* **Rename.** Package `blue_lakehouse` -> `vitasense` (`src/vitasense`), env vars `BLUE_*` -> `VITASENSE_*` (old names still read by a shim in `src/vitasense/__init__.py`; `LAKE_SPECIALIST_FPS`, `LAKE_GATE_*`, `LAKE_SPEC_THREADS` keep their names).
* **Docs updated** to match (README, ARCHITECTURE, OPERATIONS, SCENARIOS, COVERAGE_PLAN marked historical, MODEL_SELECTION, KNOWN_PEOPLE, scenario deep dives).

Entries below this one that mention the VLM, Qwen3-VL or `BLUE_*` are historical and describe the project as it was on that date.

## 2026-11-17 (earlier, before the overhaul)

* **Documentation rewrite.** README is now the front door (quick start, UI tour, pipeline, current models, rates, env vars, limitations). New: [ARCHITECTURE.md](ARCHITECTURE.md), [SCENARIOS.md](SCENARIOS.md), [OPERATIONS.md](OPERATIONS.md), this changelog. `Video_Lakehouse_MVP.md` is marked as the original design.
* **Site and traffic scenarios** (34 parking occupancy, 35 vehicle type, 39 crowd density, 29 abandoned object, 5 package delivery, 32 speeding, 33 wrong-way, 31 ANPR, 28 loitering): rules rewritten with boxes and timelines, validated against 17 fresh fixed-camera clips. No scenario met the promotion bar; all stay candidates and 28 moved to `needs_revalidation` because the old "validated" basis was invalid ([scenarios/site_traffic.md](scenarios/site_traffic.md)).
* **Person-safety scenarios** (6 fall, 10 collapse, 41 PPE, 43 forklift): new pose-based fall rule validated on staged clips (16 of 25 detected, 0 of 36 negatives alerted, recall about 62%); 10, 41 and 43 stay candidates for lack of footage ([scenarios/person_safety.md](scenarios/person_safety.md)).
* **Audio tagger**: infant-cry and glass-break detection moved from DSP heuristics to the EfficientAT `mn10_as` ONNX model; evaluated on ESC-50 (cry precision 0.97 / recall 0.75, glass 0.79 / 0.375). Scenarios 9 and 37 remain candidates.
* **Known people / stranger alert (scenario 3)** redesigned as enrolment-based with YuNet + SFace faces, galleries stored locally, a "Known people" dialog and a "Stranger check results" panel. Evaluated on own footage; most tracks stay unresolved at CCTV face sizes, so it remains a candidate ([KNOWN_PEOPLE.md](KNOWN_PEOPLE.md)).
* **Per-video withdrawals (reported, day not recorded)** added for IR flashes (scenario 38 on two night clips) and for two factory-compilation alerts (26, 28).

## 2026-11-16

* **Enabled-scenarios registry.** `scenarios/enabled.json` + `enabled.py` became the single source of truth: only `validated` scenarios emit alerts; alerts of other scenarios are dropped on load. User-withdrawn scenarios recorded: overheating (15), elderly wandering (18), occupancy (20), gunshot (36), fatigue (44). Policy and promotion steps in [COVERAGE_PLAN.md](COVERAGE_PLAN.md) and [SCENARIOS.md](SCENARIOS.md).
* **Scenario coverage plan** written (feasibility class per scenario, footage plan, work packages).
* **Model selection research** written ([MODEL_SELECTION.md](MODEL_SELECTION.md); vendor numbers, not run locally).
* **VLM benchmark outcome**: Qwen3.5-4B and 2B (non-thinking) missed real fire, explosion and pet-aggression positives on 44 cached groups, so Qwen3-VL-4B-Instruct-4bit stays the verifier.
* **Optimisation pass (reported)**: ingest bug fix and speed-ups (6.8x, now about 0.24x realtime); specialists at ~1.5 fps; audio and night-intrusion pass moved to a background thread; cached bboxes, thumbnails and CLIP features; search cache; VLM short prompt and 0.75 contact-sheet downscale (~4 s per call), with full resolution kept for fire, flash, explosion and pet scenarios; shared-sheet batching and a contact-sheet prefetch thread in the alerts build.
* **Streamlit UI rebuilt (reported; files are untracked, day not recorded)** around Home / Alerts / Investigations / Sources / Settings, with background auto-ingest of uploads, alert Inspect with bounding box, saved prompts and a New alert rule dialog. `scripts/serve_ui.sh` added.
* **Rejected after evaluation (reported)**: two parallel VLM workers (memory), small-model cascade, alternative trackers, YOLO26s, motion gating. See the log in [ARCHITECTURE.md](ARCHITECTURE.md#4-optimisation-log).

## 2026-11-15 (git history)

* `d34c7f1` Split `src/` from `tests/` and `scripts/`.
* `2d9ef55` Fixed a batch-tracking IndexError, silenced a QuickGELU warning, handled AV1 audio extraction, indexed the full 315 s fire clip.
* `5f378f9` LanceDB push-down filtering for `get_all_tracklets` and `get_indexed_classes`.
* `eeb6251` Video snippet duration aligned with the event window.
* `c9f72a4` Duplicate temporal windows removed; settings popover for accuracy and confidence.
* `c9a0fcf` YOLO11s promoted to default detector; optical-flow tracking added.
* `eafec86` Missing bounding boxes resolved by on-demand YOLO inference; box-less cache purged.
* `9e861de` Overlapping and <= 5 s proximate query windows merged; boxes hidden in detection gaps.

## Before 2026-11-15

Earlier work (2026-11-13/14): query caching for sub-25 ms retrieval, audio-visual gunshot fusion and night intrusion detectors, bounded video snippets in results, demo feeds, lazy-loading search. See `git log`.
