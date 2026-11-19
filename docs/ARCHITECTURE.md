# VitaSense architecture

Product: VitaSense. Internal package: `vitasense` (`src/vitasense/`); env vars `VITASENSE_*` (old `BLUE_*` still read by a shim; three `LAKE_*` names remain). No VLM, no MLX. Target: Apple Silicon M1, 8 GB unified memory, everything local. See the [README](../README.md) for setup and the model table.

## 1. Layers

```
 video file
   |-- (A) Lake ingest, 5 fps ---------> LanceDB table `video_tracklets` + crops + CLIP sidecars
   |                                         |
   |                                         v
   |                                  (B) Search service (lake/service.py) --> UI chat / Home
   |
   |-- (C) Scenario engine, 2 fps -----> obs_cache -> rules -> candidates -> (D) verifier -> alerts.json
                                                       |
                                          registry gate (enabled.json: validated only)
                                                       v
                                            (E) Streamlit UI: Alerts / Inspect
```

### A. Lake ingest (`lake/data_lake.py`, `SemanticVideoDataLake`)

Ingest is split into two stages so the UI can start indexing the moment a file is added.

* **Primary** (`service.ingest_primary`): YOLO11s + ByteTrack + OpenCLIP only, no specialists and no post detectors. Starts silently on upload. Resumes from the last committed chunk and is a no-op when already complete.
* **Secondary** (`service.ingest_secondary(path, scenarios=..., enabled_detectors=...)`): adds only the specialist rows (fire/hazard, weapon, pose, PPE) and post detectors (gunshot, night intrusion) that the selected scenarios need (`detectors_for_scenarios`, `scenarios/packs.detectors_for`) and that are not yet indexed; never redoes primary work. `service.indexed_stages(path)` reports which stages are complete. The stage state is kept in `<db>/_ingest_state.json` (legacy videos are inferred from row coverage).
* Both go through `ingest_video_stream` (20 s chunks, each committed so search works while ingest runs). The absolute frame index is carried across chunks.
* Frames are sampled at 5 fps directly from the container (`cap.grab()` skips non-sampled frames), batched by 8, detected and tracked with YOLO11s + ByteTrack (conf 0.22, image size scaled to the video: 320 to 640).
* One representative crop per track (largest box) is saved as a jpg (<= 384 px) and embedded with OpenCLIP ViT-B-32 (batches of 32). Tracklet vector = `norm(0.60*crop + 0.40*class text)`.
* **Pets pass** (`pets` specialist, scenario 17 and any cat/dog query): the primary 640 px input loses small animals (a cat lying on the ground is ~55 px on 1080p, ~18 px after downscaling), so this pass re-runs the COCO detector on cat/dog at up to 1280 px (`VITASENSE_PETS_IMGSZ`). It only adds animals that no stored row already owns (a dog the model calls a cat at high resolution is skipped, not stored twice) and needs >= 3 detections with one >= 0.30 (`labels.pet_orphan_ok`). The UI queues it on demand for an unscanned source when a query names the pet scenario (`ui/data.lake_scan_scenario`, registry match). Species are the detector's call; CLIP ViT-B/32 does not separate cat from dog reliably on these crops.
* Specialists run on a subsample, default ~1.5 fps (`LAKE_SPECIALIST_FPS`; code takes every `round(5/1.5)` = 3rd sampled frame, i.e. ~1.67 fps). Specialists have ONE implementation (`ingest_specialists`): the legacy all-in-one ingest (`ingest_video_direct` / `ingest_video_stream` with specialists enabled) runs the primary pass and hands the requested specialists to it, so a weapon, PPE or pose detection can never become an object of its own on either path. Person gating and the specialist thread pool of the old inline code were removed with it. Implausibly large specialist tracklets are dropped (`is_implausible_specialist`).
* A reader thread and an inference thread overlap decode and detection; crop writes and specialists use small thread pools.
* Whole-file detectors (audio gunshot, night intrusion) tag already-committed rows. `VITASENSE_NO_POST=1` disables them; the night-intrusion pass skips well-lit video unless `VITASENSE_INTRUSION_ALWAYS=1`. (Gunshot, scenario 36, is withdrawn as an alert; the tag pass is still available.)
* At the end of a video `finalize_ingest(optimize=True)` compacts the table (see "LanceDB design" below).
* `lake/codec_ingest.py` (stale-pixel codec, VideoToolbox HEVC) is the optional layer 1 from the original design; it is not on the default path.

### B. Search service (`lake/service.py` over `data_lake.search`)

* Facade used by the UI: `search`, `list_videos`, `ingest` (all-in-one), `ingest_primary`, `ingest_secondary`, `indexed_stages`, `get_event`. Events carry `event_id` (sha1 of video|track|start), merged time window, `bbox`, `bbox_timeline`, crop and thumbnail paths.
* Query path: CLIP text embedding -> LanceDB vector search with SQL filters -> class alignment (Gaussian kernel on the class-similarity gap) -> optional contrastive attribute scoring ("person with a hat") -> temporal merge of overlapping windows (<= 5 s apart) -> rerank. No decoding, YOLO or VLM runs at query time. The UI shows the CLIP score as a relevance badge; the former VLM `verify` option and `verify_event` were removed.
* Caches: LRU search cache (128 entries, cleared on any write), text-embedding cache, attribute-prompt cache, per-crop CLIP feature sidecars, bbox cache.

### C. Scenario engine (`scenarios/`)

* `registry.py` defines 50 scenarios (id, name, env, category, CLIP prompts). `specs.py` binds each to a rule function, the observation passes it needs and an honesty note (`implemented`, `proxy`, `disabled`).
* **Observations** (`observations.py`): one decode per video at 2 fps; model passes `coco` (YOLO11n + ByteTrack, 640 px), `fire`, `weapon`, `ppe`, `pose`, plus gray frames (<= 320 px), a 10 fps flash scan and audio events. Cached on disk as `obs_<hash>_v3_fps2_<passes>.pkl.gz` in `<db>/obs_cache/`, so rules re-run in milliseconds. The forklift pass is registered outside `ALL_PASSES`. Site scenarios use a separate 960 px pass (`evals/site_obs_cache`).
* **Rules** (`candidates.py`, `rules_person.py`, `rules_site.py`, `rules_audio.py`, `rules_stranger.py`): each returns `Candidate` objects with time window, score, reason, evidence timestamps, `box` and `meta.bbox_timeline`. Every rule is wrapped so a box is attached (`alerts/boxes.py`; if none can be derived the alert carries `bbox_source=fallback_full_frame`). Weapon (27) requires the specialist at conf >= 0.5 in >= 3 samples over >= 1 s; `weapon_mode='flag_any'` (config) flags any single confirmed hit at conf >= 0.6 instead (off by default).
* **Packs** (`packs.py`): `indoor_residential`, `outdoor`, `parking`, `industrial`, `office` map a site type to scenario ids and, via `SPECS[sid].passes`, to the passes and lake detectors that must run (`passes_for`, `detectors_for`). Only validated scenarios are offered in the UI.
* **Verifier** (`verifier.py`, thresholds in `verifier_cal.json`) replaces the former VLM and is mandatory: there is no rules-only path. Cascade, cheapest first: (1) persistence (minimum duration / hits per scenario); (2) up to 3 evidence frames or crops are extracted, saved as alert evidence and embedded with the same open_clip model as the lake (embeddings cached in `<db>/verifier_cache/`); (3) specialist agreement where a detector or audio tagger produced the candidate (its confidence must reach `specialist_min`); (4) zero-shot image-text check: per-scenario positive prompts against hard-negative prompts, score = probability mass on the positives after a softmax over both sets, averaged over the crops; (5) optional few-shot logistic-regression probe (`verifier_probes.json`) for scenarios whose calibration mode is `probe`. Whole-scene scenarios (fire, flash, ...) use full frames; identity and audio scenarios (3, 9, 37) are specialist-only. Any failure becomes verdict `uncertain`, never an alert. Each alert and audit row records `verifier_score`, `verifier_threshold`, `verifier_method`, `verifier_reason`. `scripts/eval_verifier.py` calibrates thresholds (lowest value giving 0 false-alarm clips) and writes the validation records.
* **Registry gate** (`enabled.json`, `enabled.py`): `validated` scenarios emit alerts; `candidate`, `withdrawn` and `needs_revalidation` do not. Enforced in `detect()`, `list_scenarios(include_hidden=False)`, `alerts.load_alerts` / `merge_alerts` (stale rows are dropped), `run_for_video`, `build_demo.py` and the UI. Unknown ids count as withdrawn. See [SCENARIOS.md](SCENARIOS.md). After the VLM removal every previously validated scenario was re-gated; only 6 and 19 passed.
* **Run** (`scenarios.run_for_video(video, scenario_ids, ...)`): observations for only the needed passes -> rules (top candidates per scenario) -> verifier -> alerts for one video. It replaces that video's entries in `alerts.json` and `audit_rejected.json` (other videos untouched, atomic writes). `scripts/build_demo.py` calls it once per clip. Rejected and uncertain candidates, with verifier scores and reasons (for example "zeroshot margin 0.47 < 0.50"), go to `audit_rejected.json`.

### D. UI flow (per-source scenarios)

Upload -> `ui/data.py:start_ingest` queues the primary ingest silently (one at a time). Sources > card menu > Scenarios opens a dialog (pack plus individual scenarios); **Save and analyse** stores the choice in `.vitasense/sources.json` (`ui/store.py`) and starts a background job: `ingest_secondary` for only the needed detectors, then `run_for_video`.

### E. UI (`ui/`, Streamlit)

`ui/main.py` (entry via `app.py`): top bar and one active view (`views_home`, `views_chat`, `views_alerts`, `views_invest`, `views_sources`, `views_settings`) plus `dialogs`. `ui/data.py` owns the lake warm-up thread, source registry (curated + uploads), cached search keyed by (query, video, table version), the background ingest queue (semaphore, default 1) and the secondary-plus-scenario job. A local threaded media server (`media_server.py`) streams video with range requests to the custom player (`player.py`) that draws boxes. `ui/store.py` persists small JSON state. A FastAPI alternative lives in `web/` and talks to the lake only through `web/backend.py`.

## 2. Data stores

| Store | Location | Contents | Reset |
|---|---|---|---|
| LanceDB table `video_tracklets` | `<VITASENSE_LAKE_DB>/video_tracklets.lance` | One row per tracklet: ids, `event_id` (BTREE-indexed), class, time span, bbox + `bbox_timeline` (<= 120 samples), CLIP vector, crop and thumb paths, hazard/pose/PPE/threat/intrusion/gunshot tags | delete the directory (re-ingest) |
| Crops and thumbs | `<VITASENSE_LAKE_CROPS>/` (`*.jpg`, `*.jpg.clip.npy` CLIP feature sidecars, `thumbs/`) | Evidence crops <= 384 px, scene thumbs, cached features | delete (search degrades until re-ingest) |
| Observation cache | `<db>/obs_cache/*.pkl.gz` (demo: 9 files); `evals/site_obs_cache/` (423 MB) | Per-video model detections at 2 fps, gray frames, flash scan, audio events; keyed by video content hash + passes | safe to delete; recomputed |
| Candidates cache | `<db>/candidates.json` | Rule output per `video|scenario` (older builds; `run_for_video` recomputes rules from `obs_cache`) | delete to force re-detection |
| Verifier cache | `<db>/verifier_cache/` | Per-evidence-image CLIP embeddings used by the verifier | safe to delete; recomputed |
| Ingest state | `<db>/_ingest_state.json` | Which ingest stages (primary, secondary detectors) are complete per video | delete to re-derive from row coverage |
| Alerts | `<db>/alerts.json`, `audit_rejected.json`, `alert_failures.json`, `alerts_evidence/` (`*.bak` copies) | Published alerts, rejected/uncertain candidates with verifier scores and reasons, errors, evidence crops and frames | rebuilt by `run_for_video` / `build_demo.py` |
| Ingest metadata | `<db>/ingest_log.json`, `lake_videos.json` | Per-video ingest summary | rebuilt |
| UI state `.vitasense/` | next to `vitasense_uploads/` (`VITASENSE_STATE_DIR`) | `investigations.json`, `probe.json`, `settings.json`, `rules.json`, `sources.json` (per-source pack and scenarios), `thumbs/`, `galleries/` | delete to reset UI |
| Galleries (biometric) | `.vitasense/galleries/` (`VITASENSE_GALLERY_DIR`) incl. `_runs/` stranger-check evidence, `_cands/` | Enrolled photos, embeddings, stranger-check runs | delete a person/gallery in the UI |
| Uploads | `vitasense_uploads/` | Videos uploaded in the UI | delete files |

All of `.vitasense/`, `vitasense_uploads/` and video files are git-ignored.

## 3. Memory and latency design

Budget: UI plus models under ~6 GB on an 8 GB machine; macOS swap growth is the failure signal.

* **No large language/vision model.** Removing Qwen3-VL (about 3.9 GB peak) frees most of the memory budget. The heaviest loaded models are now YOLO11s and OpenCLIP ViT-B-32 (about 1.6 GB peak on MPS at batch 64 in the round-2 benchmark). Models still load lazily and are freed between stages (`observations.free_models()`, `verifier.unload()`). UI ingest is serialised (`VITASENSE_INGEST_CONCURRENCY=1`), as is the stranger check.
* **Device choice measured**: YOLO on MPS is 2.1x faster than ultralytics' default CPU path with identical detections; CoreML export measured 1.2x slower than MPS. CLIP runs on MPS in FP16.
* **Cheap first, expensive last**: detection and rules run on cached 2 fps observations; the verifier runs only on rule hits, rejects on persistence or specialist disagreement before any embedding work, and embeds only the saved evidence crops (cached on disk).
* **Primary first**: the search index is available after the primary stage; specialist models run only for scenarios the source actually selected.
* **Precompute at ingest**: bbox timelines, scene thumbnails, CLIP features and exact video ids are stored, so search does no per-query vision work.

### LanceDB design

* Explicit Arrow schema for `video_tracklets` (no inference from the first batch); legacy tables are upgraded by `migrate_schema()` (adds columns, backfills `event_id`, builds indexes).
* `event_id` column (sha1 of video|track|start) with scalar BTREE indices on `video_id`, `event_id`, `class_name`, `start_ts`, so `get_event_row` and `list_videos` are indexed lookups instead of table scans; narrow column scans elsewhere.
* `write_records` dedupes on `event_id` (insert-if-absent; `upsert=True` merges), so re-ingesting a video writes 0 duplicates. Writes are batched (`VITASENSE_WRITE_CHUNKS`, default 3 chunks per write) to cut fragments, and `table.optimize()` runs at the end of each video.
* Vector search uses `nprobes=20, refine_factor=10` (approximate-index queries).
* Measured with `scripts/bench_lake.py` (legacy vs current paths on a copy of a lake; run 2; the machine was loaded so timings are noisy): `get_event_row` p50 13.8 -> 4.2 ms, `list_videos` 23.6 -> 3.6 ms, ANN query p50 12.4 -> 7.6 ms, fragments 104 -> 1 after optimize, 0 duplicates on re-ingest.

## 4. Optimisation log

"Source" says where the evidence is. Items marked *reported* come from the project's benchmark runs; their raw logs are not in the repo (reproduce with `scripts/bench_*.py`, see [OPERATIONS.md](OPERATIONS.md)).

### Done

| Change | Effect | Source |
|---|---|---|
| Ingest bug fix (per-chunk timestamp / over-read: absolute frame index across chunks) plus the changes below | combined ingest speed-up 6.8x; now about 0.24x realtime | reported; fix visible in `ingest_video_direct` |
| Direct frame sampling with `cap.grab()`, batches of 8 (tracking) and 32 (CLIP) | less decode and fewer GPU calls | code, README history |
| Specialists at ~1.5 fps instead of every sampled frame (`LAKE_SPECIALIST_FPS`) | removes the largest share of ingest cost | code comment, reported |
| Whole-file audio and night-intrusion pass moved to a background thread after the last chunk | search is usable as soon as the last chunk commits | code (`start_post_worker`) |
| YOLO and CLIP pinned to MPS (YOLO 2.1x vs CPU) | faster detection | code docstring |
| LanceDB push-down filtering for `get_all_tracklets` / `get_indexed_classes` | commit 5f378f9 | git |
| Cached bboxes, scene thumbs, CLIP feature sidecars, exact video ids | no per-query decoding | code |
| Search LRU cache (128) + text/attribute prompt caches | repeat queries near-instant; benchmark target <25 ms | code, commit d740133 |
| Scenario observations cached per video (`obs_cache`), one decode for all rules | rules in milliseconds; passes: COCO 0.12x, pose 0.06x, PPE 0.14x, forklift 0.12x realtime | `person_pass_timing.json` |
| **VLM removed** (2026-11-17): Qwen3-VL (~4 s per call, ~3.9 GB peak) replaced by the CLIP verifier | alert verification is embedding arithmetic on cached crops; frees about 3.9 GB | `scenarios/verifier.py` |
| Primary/secondary ingest split; specialists only for selected scenarios | search is available sooner; no unused specialist work | `lake/service.py` |
| LanceDB tuning (event_id + BTREE, explicit schema, dedupe, batched writes, optimize, narrow scans, nprobes/refine) | see "LanceDB design"; `get_event_row` 13.8 -> 4.2 ms, `list_videos` 23.6 -> 3.6 ms, fragments 104 -> 1 | `scripts/bench_lake.py` |
| Verifier embedding cache (`<db>/verifier_cache/`) | re-runs do not re-embed evidence | code |

### Tried and not adopted

Rows about the VLM are historical: the VLM was removed afterwards.

| Option | Result | Source |
|---|---|---|
| (historical) Qwen3.5-4B and Qwen3.5-2B (MLX 4-bit, non-thinking) as the VLM | tested on 44 cached groups; missed real fire, explosion and pet-aggression positives. Moot: the VLM was removed | `bench_vlm.py` (deleted) |
| (historical) Two-stage VLM cascade; two parallel VLM workers; `--combine` shared-sheet questions | not adopted; moot after the VLM removal | reported |
| CLIP alternatives (ViT-B-32 laion2b, ViT-B-16-SigLIP, MobileCLIP-S1/S2, MobileCLIP2-S0/S2) | round-2 benchmark: ViT-B-32 openai has the best mean verifier AUC (0.851) and is 4-5x faster than SigLIP B/16 and MobileCLIP-S1/S2 on MPS; kept | MODEL_SELECTION section 7 |
| yolo11n / yolo26n / yolo26s instead of yolo11s | nano loses 14 pts person recall and 11 pts vehicle recall; yolo26s +1.3/+1.6 pts but 14% slower; yolo11s kept | MODEL_SELECTION section 7 |
| CoreML (ANE) for YOLO | measured 1.2x slower than MPS | code docstring |
| Tracker alternatives (OC-SORT, BoT-SORT, Hybrid-SORT ...) | ByteTrack kept; `scripts/bench_track.py` provides the harness. Research numbers only in MODEL_SELECTION section 2 | reported; no result artefact in repo |
| Motion gating (skip detection on static frames) | evaluated as a what-if (`bench_track.py gating`); not adopted | reported; no result artefact in repo |

Any CLIP model change invalidates the LanceDB embeddings and `verifier_cache/`; any threshold change needs `scripts/eval_verifier.py calibrate`.

## 5. Known limitations and honesty notes

* **No labelled accuracy numbers** for search or alerts, except where a document states them (fall 62% recall on staged clips; ESC-50 audio; stranger ROC on 36 faces). `evals/metric_history.json` and `scripts/run_evals.py` evaluate retrieval on the downloaded test set, not alert quality.
* **"Validated" is a process label**, not a benchmark: 6 and 19 met the bar (>= 5 pos, >= 8 neg, 0 false-alarm clips, recall >= 50%) but verifier thresholds were calibrated and evaluated on the same clips, so the figures are optimistic and there is no held-out split.
* **Proxy scenarios** look at an indirect cue; some alert names claim more than the footage shows (kitchen / construction fire on a locker-room fire clip).
* **Fall detection**: 16/25 staged GMDCSA24 positives alert (64%), 0/36 negatives, real-world falls untested.
* **Stranger detection** is mostly unresolved at CCTV face sizes (80% unresolved at the default threshold; 2/60 strangers flagged), candidate only.
* **Same-camera compilations**: two demo sources are concatenations of short clips from one camera.
* **Licences unrecorded** for `locker_room_fire_315s.mp4` and `road_intersection_thailand_fixed.mp4`; do not redistribute.
* **Detectors**: COCO classes only (no parcel, no EV type); specialist weights are third-party YOLOv8-nano models of unknown training data and unreliable on small or night objects; YOLO11n saturates at ~12-15 persons in dense crowds.
* **Verifier**: a zero-shot CLIP margin is a weak judge for small or ambiguous cues (for example scenarios 11/45 fire clips reach recall 0.444 with 1/22 false-alarm clips, so they stay unvalidated); it cannot judge speed, direction, identity or audio (those are specialist-only or unavailable).
* Several modules still use cwd-relative default paths (`config.py` says so): run commands from the repo root.

## Configuration, routing and taxonomy (no hardcoded lists)

* **Query routing** (`scenarios/router.py`, `scenarios/answers.json`): which scenario a free-text query is about and where its answer comes from (`identity` = enrolled-face tracks, `events` = a per-source event provider module, `alerts` = stored alerts, `lake` = ordinary search plus an optional on-demand scan). Stage 1 matches the registry keywords and the table's phrases (stemmed, typo-corrected against the route vocabulary, priority then phrase length). Stage 2 is a sentence-embedding fallback (`scenarios/text_embed.py`, all-MiniLM-L6-v2, CPU) accepted only above an absolute similarity, a margin over generic class names ("person", "black car" stay ordinary searches) and a margin over the runner-up route; thresholds are fit on the dev queries of `evals/router/queries.jsonl` by `scripts/eval_router.py`. CLIP's text tower was tried first and rejected (its text-text similarity does not separate paraphrases). Without the embedding model the router degrades to stage 1. Held-out result: `evals/results/router_eval.md` (57/80 routed correctly, 1 wrong, 22 fall back to ordinary search, 1/40 generic queries routed; stage 1 alone 36/80).
* **Generic dispatch** (`ui/data.py`): `search_cached`, `ensure_scans`, `start_secondary`, the filters menu and the cache key (`events_ver`) all read the route table; adding a scenario with its own result store is a table entry plus a provider module (`events`, `compute`, `version`), not a code branch.
* **Tunables** (`vitasense/tuning.json`, `tuning.py`): every threshold, prompt list and specialist track-id block, each section with a `_provenance` note; override with `VITASENSE_TUNE__<section>__<key>=<json>`; `python -m vitasense.tuning` validates. **Taxonomy** (`lake/taxonomy.json`, `lake/taxonomy.py`): COCO names and class groups (animals, pets, handheld, look-alikes). `tests/test_tuning.py` guards against the old literals reappearing.
* **One specialist implementation**: see the specialist note above; the legacy inline copy (with its orphan-row bug) was deleted.
