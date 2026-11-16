# VitaSense architecture

Product: VitaSense. Internal package: `blue_lakehouse` (`src/blue_lakehouse/`); env vars `BLUE_*` / `LAKE_*`. Target: Apple Silicon M1, 8 GB unified memory, everything local. See the [README](../README.md) for setup and the model table.

## 1. Layers

```
 video file
   |-- (A) Lake ingest, 5 fps ---------> LanceDB table `video_tracklets` + crops + CLIP sidecars
   |                                         |
   |                                         v
   |                                  (B) Search service (lake/service.py) --> UI chat / Home
   |
   |-- (C) Scenario engine, 2 fps -----> obs_cache -> rules -> candidates -> (D) VLM verify -> alerts.json
                                                       |
                                          registry gate (enabled.json: validated only)
                                                       v
                                            (E) Streamlit UI: Alerts / Inspect
```

### A. Lake ingest (`lake/data_lake.py`, `SemanticVideoDataLake`)

* Entry: `service.ingest(path, progress_cb)` -> `ingest_video_stream` (20 s chunks, each committed to LanceDB so search works while ingest runs) -> `ingest_video_direct`.
* Frames are sampled at 5 fps directly from the container (`cap.grab()` skips non-sampled frames), batched by 8, detected and tracked with YOLO11s + ByteTrack (conf 0.22, image size scaled to the video: 320 to 640). The absolute frame index is carried across chunks.
* One representative crop per track (largest box) is saved as a jpg (<= 384 px) and embedded with OpenCLIP ViT-B-32 (batches of 32). Tracklet vector = `norm(0.60*crop + 0.40*class text)`.
* Specialists (fire, weapon, PPE, pose) run on a subsample, default ~1.5 fps (`LAKE_SPECIALIST_FPS`; code takes every `round(5/1.5)` = 3rd sampled frame, i.e. ~1.67 fps). Optional person gating (`LAKE_GATE_PERSON`, `LAKE_GATE_WEAPON`) and a specialist thread pool (`LAKE_SPEC_THREADS`) are off by default. Implausibly large specialist tracklets are dropped (`is_implausible_specialist`).
* A reader thread and an inference thread overlap decode and detection; crop writes and specialists use small thread pools.
* After the last chunk, a background "post" thread runs whole-file detectors (audio gunshot, night intrusion) and tags already-committed rows. `LAKE_NO_POST=1` disables it; the night-intrusion pass skips well-lit video unless `LAKE_INTRUSION_ALWAYS=1`. (Gunshot, scenario 36, is withdrawn as an alert; the tag pass still runs by default.)
* `lake/codec_ingest.py` (stale-pixel codec, VideoToolbox HEVC) is the optional layer 1 from the original design; it is not on the default path.

### B. Search service (`lake/service.py` over `data_lake.search`)

* Facade used by the UI: `search`, `list_videos`, `ingest`, `get_event`, `verify_event`. Events carry `event_id` (sha1 of video|track|start), merged time window, `bbox`, `bbox_timeline`, crop and thumbnail paths.
* Query path: CLIP text embedding -> LanceDB vector search with SQL filters -> class alignment (Gaussian kernel on the class-similarity gap) -> optional contrastive attribute scoring ("person with a hat") -> temporal merge of overlapping windows (<= 5 s apart) -> rerank. No decoding, YOLO or VLM runs at query time; `verify=True` runs the VLM on the top results.
* Caches: LRU search cache (128 entries, cleared on any write), text-embedding cache, attribute-prompt cache, per-crop CLIP feature sidecars, bbox cache.

### C. Scenario engine (`scenarios/`)

* `registry.py` defines 50 scenarios (id, name, env, category, CLIP prompts, VLM prompt). `specs.py` binds each to a rule function, the observation passes it needs, a VLM scope and an honesty note (`implemented`, `proxy`, `disabled`).
* **Observations** (`observations.py`): one decode per video at 2 fps; model passes `coco` (YOLO11n + ByteTrack, 640 px), `fire`, `weapon`, `ppe`, `pose`, plus gray frames (<= 320 px), a 10 fps flash scan and audio events. Cached on disk as `obs_<hash>_v3_fps2_<passes>.pkl.gz` in `<db>/obs_cache/`, so rules re-run in milliseconds. The forklift pass is registered outside `ALL_PASSES`. Site scenarios use a separate 960 px pass (`evals/site_obs_cache`).
* **Rules** (`candidates.py`, `rules_person.py`, `rules_site.py`, `rules_audio.py`, `rules_stranger.py`): each returns `Candidate` objects with time window, score, reason, evidence timestamps, `box` and `meta.bbox_timeline`. Every rule is wrapped so a box is attached (`alerts/boxes.py`; if none can be derived the alert carries `bbox_source=fallback_full_frame`).
* **VLM verify** (`verify.py`, `verify_batch.py`): a contact sheet of up to 4 frames (cropped around the box when small) is sent to Qwen3-VL-4B with a strict yes/no/uncertain JSON prompt. Scope `sanity` candidates (the VLM cannot judge them, e.g. speed, direction, identity, audio) never call the VLM and cannot become alerts. Pets (17) use a two-pass describe+classify prompt. Verdicts are cached by sheet content hash, scenario and prompt version.
* **Registry gate** (`enabled.json`, `enabled.py`): `validated` scenarios emit alerts; `candidate`, `withdrawn` and `needs_revalidation` do not. Enforced in `detect()`, `list_scenarios(include_hidden=False)`, `alerts.load_alerts` / `merge_alerts` (stale rows are dropped), `build_demo.py` and the UI. Unknown ids count as withdrawn. See [SCENARIOS.md](SCENARIOS.md).
* **Build** (`scripts/build_demo.py`): ingest -> detect -> VLM verify -> assemble. An alert needs verdict `yes` and confidence >= 0.6, top 4 candidates per (video, scenario), same-scenario windows within 3 s merged. Everything else goes to `audit_rejected.json`; sanity-scope rule hits go to `unconfirmed.json`.

### D. VLM (`vlm/agent_query.py`)

`VLMVerifierM1` loads `mlx-community/Qwen3-VL-4B-Instruct-4bit` lazily, one instance per process, behind a global lock; after each call it runs `mx.synchronize()`, `mx.clear_cache()` and `gc.collect()`. Fallback order if a model is not cached: Qwen3-VL-8B, Qwen2.5-VL-7B, Qwen2.5-VL-3B (all 4-bit). Chat-side verification stores verdicts in `<db>/_verifications.sqlite` keyed by (event_id, query).

### E. UI (`ui/`, Streamlit)

`ui/main.py` (entry via `app.py`): top bar and one active view (`views_home`, `views_chat`, `views_alerts`, `views_invest`, `views_sources`, `views_settings`) plus `dialogs`. `ui/data.py` owns the lake warm-up thread, source registry (curated + uploads), cached search keyed by (query, video, table version) and the background ingest queue (semaphore, default 1). A local threaded media server (`media_server.py`) streams video with range requests to the custom player (`player.py`) that draws boxes. `ui/store.py` persists small JSON state. A FastAPI alternative lives in `web/` and talks to the lake only through `web/backend.py`.

## 2. Data stores

| Store | Location | Contents | Reset |
|---|---|---|---|
| LanceDB table `video_tracklets` | `<BLUE_LAKE_DB>/video_tracklets.lance` | One row per tracklet: ids, class, time span, bbox + `bbox_timeline` (<= 120 samples), CLIP vector, crop and thumb paths, hazard/pose/PPE/threat/intrusion/gunshot tags | delete the directory (re-ingest) |
| Crops and thumbs | `<BLUE_LAKE_CROPS>/` (`*.jpg`, `*.jpg.clip.npy` CLIP feature sidecars, `thumbs/`) | Evidence crops <= 384 px, scene thumbs, cached features | delete (search degrades until re-ingest) |
| Observation cache | `<db>/obs_cache/*.pkl.gz` (demo: 9 files); `evals/site_obs_cache/` (423 MB) | Per-video model detections at 2 fps, gray frames, flash scan, audio events; keyed by video content hash + passes | safe to delete; recomputed |
| Candidates cache | `<db>/candidates.json` (351 groups in the demo) | Rule output per `video|scenario` | delete to force re-detection |
| Verdict cache | `<db>/verdicts.json` (304 in the demo), key `video|scenario|hash`; `_verifications.sqlite` for chat | VLM verdict, confidence, reason, evidence paths, model | delete to force re-verification (needed after changing model or prompt) |
| Alerts | `<db>/alerts.json`, `audit_rejected.json`, `unconfirmed.json`, `alert_failures.json`, `alerts_evidence/` (`*.bak` copies) | Published alerts, rejected candidates, sanity-scope hits, errors, contact sheets and frames | rebuilt by `build_demo.py` |
| Ingest metadata | `<db>/ingest_log.json`, `lake_videos.json` | Per-video ingest summary | rebuilt |
| UI state `.vitasense/` | next to `vitasense_uploads/` (`BLUE_STATE_DIR`) | `investigations.json`, `probe.json`, `settings.json`, `rules.json`, `thumbs/`, `galleries/` | delete to reset UI |
| Galleries (biometric) | `.vitasense/galleries/` (`BLUE_GALLERY_DIR`) incl. `_runs/` stranger-check evidence, `_cands/` | Enrolled photos, embeddings, stranger-check runs | delete a person/gallery in the UI |
| Uploads | `vitasense_uploads/` | Videos uploaded in the UI | delete files |

All of `.vitasense/`, `vitasense_uploads/` and video files are git-ignored.

## 3. Memory and latency design

Budget: UI plus models under ~6 GB on an 8 GB machine; macOS swap growth is the failure signal.

* **One heavy model at a time.** Models load lazily and are freed between stages (`observations.free_models()`, `unload_vlm()`); the build runs ingest, then detection, then a single VLM process. Ingest in the UI is serialised (`BLUE_INGEST_CONCURRENCY=1`), as is the stranger check.
* **VLM about 3.9 GB peak** (weights ~3.1 GB). It can coexist with the UI but not with a second VLM process or a heavy detection pass; `bench_vlm.py` aborts when swap grows by more than 500 MB.
* **Device choice measured**: YOLO on MPS is 2.1x faster than ultralytics' default CPU path with identical detections; CoreML export measured 1.2x slower than MPS. CLIP runs on MPS in FP16.
* **Cheap first, expensive last**: detection and rules run on cached 2 fps observations; the VLM runs only on rule hits; sanity-scope candidates never reach it; shared contact sheets are batched.
* **Prefill dominates VLM latency** (~120 tokens/s on this machine), so cost is cut by shrinking the prompt and the image, not the output.
* **Precompute at ingest**: bbox timelines, scene thumbnails, CLIP features and exact video ids are stored, so search does no per-query vision work.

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
| VLM short prompt (~40% fewer prompt tokens) | prefill is the bottleneck | code comment |
| VLM contact-sheet downscale 0.75 (`BLUE_VLM_SCALE`) | ~1.5x faster per call; ~4 s per call overall | code comment, reported |
| Exceptions to the downscale: scenarios 11, 12, 13, 14, 15, 17, 36, 38, 45 stay full-res | 0.75 lost a real fire (45) and a real explosion (38) in the 44-group benchmark | code comment |
| Shared-sheet batching and sanity-scope skip (`verify_batch.py`) | fewer VLM calls for identical verdict bar | code docstring |
| Contact-sheet prefetch thread in `build_demo.py` | sheets built while the VLM is busy | code |
| Verdict and sheet caching by content hash | reruns do not repeat VLM work | code |

### Tried and not adopted

| Option | Result | Source |
|---|---|---|
| Qwen3.5-4B and Qwen3.5-2B (MLX 4-bit, non-thinking) as the VLM | tested on 44 cached groups; missed real fire, explosion and pet-aggression positives, so Qwen3-VL-4B stays the default | `vlm/agent_query.py` comment, `bench_vlm.py` |
| Two-stage VLM cascade (small model first, escalate uncertain) | not adopted; depends on a small model that missed positives | reported; research in MODEL_SELECTION section 1 |
| Two VLM workers in parallel | not adopted: second ~3-4 GB model pushes the machine into swap on 8 GB | reported (memory) |
| `--combine` (ask all questions that share one sheet in one call) | ~9% faster, 87% alert-level agreement with single-question verdicts, so off by default | `build_demo.py` help text |
| CoreML (ANE) for YOLO | measured 1.2x slower than MPS | code docstring |
| Tracker alternatives (OC-SORT, BoT-SORT, Hybrid-SORT ...) | ByteTrack kept; `scripts/bench_track.py` provides the harness. Research numbers only in MODEL_SELECTION section 2 | reported; no result artefact in repo |
| YOLO26s instead of YOLO11s | not adopted; research only (MODEL_SELECTION section 3) | reported; no result artefact in repo |
| Motion gating (skip detection on static frames) | evaluated as a what-if (`bench_track.py gating`); not adopted | reported; no result artefact in repo |
| Bigger/other VLMs (Qwen3.5-9B, Gemma 4 E4B, Qwen3-VL-8B) | exceed the 8 GB budget | MODEL_SELECTION |

Any VLM or prompt change invalidates `verdicts.json`; any CLIP change invalidates the LanceDB embeddings.

## 5. Known limitations and honesty notes

* **No labelled accuracy numbers** for search or alerts, except where a document states them (fall 62% recall on staged clips; ESC-50 audio; stranger ROC on 36 faces). `evals/metric_history.json` and `scripts/run_evals.py` evaluate retrieval on the downloaded test set, not alert quality.
* **"Validated" is a process label**, not a benchmark: nine of ten validated scenarios rest on a manual review of existing alerts without an audit file (see the mismatch list in [SCENARIOS.md](SCENARIOS.md)).
* **Proxy scenarios** look at an indirect cue; some alert names claim more than the footage shows (kitchen / construction fire on a locker-room fire clip).
* **Fall detection**: ~62% recall on staged GMDCSA24 clips, 0/36 false alarms, real-world falls untested.
* **Stranger detection** is mostly unresolved at CCTV face sizes (80% unresolved at the default threshold; 2/60 strangers flagged), candidate only.
* **Same-camera compilations**: two demo sources are concatenations of short clips from one camera.
* **Licences unrecorded** for `locker_room_fire_315s.mp4` and `road_intersection_thailand_fixed.mp4`; do not redistribute.
* **Detectors**: COCO classes only (no parcel, no EV type); specialist weights are third-party YOLOv8-nano models of unknown training data and unreliable on small or night objects; YOLO11n saturates at ~12-15 persons in dense crowds.
* **VLM** can be wrong in both directions (e.g. said "yes" on a false forklift candidate in the 43 audit); it cannot judge speed, direction, identity or audio.
* Several modules still use cwd-relative default paths (`config.py` says so): run commands from the repo root.
