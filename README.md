# VitaSense

VitaSense is a local CCTV analytics tool. It ingests video files, indexes every tracked object into a searchable store, and turns *validated* rule-based detectors plus a lightweight CLIP verifier into alerts. There is no VLM and no MLX in the pipeline. Everything runs on one Apple Silicon Mac (target: M1, 8 GB unified memory). No video, face or audio leaves the machine.

> **Naming.** The product is VitaSense. The Python package is `vitasense` (`src/vitasense/`) and the environment variables are `VITASENSE_*`. The old `BLUE_*` variables are still read through a compatibility shim in `src/vitasense/__init__.py` (one release). `LAKE_SPECIALIST_FPS`, `LAKE_GATE_*` and `LAKE_SPEC_THREADS` keep their `LAKE_` names. The old package name `blue_lakehouse` no longer exists.

The original MVP design document is kept in [Video_Lakehouse_MVP.md](Video_Lakehouse_MVP.md) (historical; superseded by the docs listed at the bottom of this page).

## What it does

1. **Ingest** a video: sample frames, detect and track objects, crop the best frame of each track, embed the crop with CLIP, store a row per tracklet in LanceDB.
2. **Search** in plain language ("person entering through door at night", "fire or smoke"). Results are tracklets with a time window, a bounding box and a relevance score. Retrieval does no video decoding and runs no model besides the CLIP text encoder.
3. **Alerts**: a separate scenario pass runs rule-based detectors on cached observations and passes every candidate through the mandatory lightweight verifier (`scenarios/verifier.py`): temporal persistence, saved evidence crops, specialist-detector agreement, and a zero-shot CLIP margin of positive against hard-negative prompts (optional few-shot probe). Only scenarios marked `validated` in `src/vitasense/scenarios/enabled.json` can produce alerts. Today only fall (6) and night intrusion (19) are validated (see [docs/SCENARIOS.md](docs/SCENARIOS.md)).
4. **Per-source scenarios**: each source has its own scenario selection (Sources card menu > Scenarios, optionally from a pack: indoor/residential, outdoor, parking, industrial, office). Uploading a video starts only the *primary* ingest, silently in the background; **Save and analyse** runs the *secondary* stage (only the specialists the chosen scenarios need) and then the scenario run.
5. **Known people** (optional): enrol people, then flag anyone who is not enrolled. This rule is a candidate and does not emit alerts yet.

## Quick start

Requirements: Apple Silicon Mac, macOS 12+, Python 3.10+ (3.11 or 3.12 in use here), `ffmpeg`.

```bash
brew install ffmpeg pkg-config
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python scripts/setup_models.py          # YOLO11s (+CoreML export) and ViT-B-32 weights
scripts/serve_ui.sh                     # http://localhost:8501
```

* `scripts/serve_ui.sh` runs Streamlit on port 8501 against the demo lake (`demo_lancedb/`, `demo_lancedb_crops/`). Override the port with `PORT=8600 scripts/serve_ui.sh`.
* Restart: stop the server with Ctrl-C, or `pkill -f streamlit` if it was left in the background, then run `scripts/serve_ui.sh` again. Restart after changing any file under `src/` (Streamlit caches imported modules and background threads).
* The face ONNX models download on first use; the audio model (`models/mn10_as.onnx`) is not fetched by `setup_models.py` (see "Doc/code notes" in [docs/OPERATIONS.md](docs/OPERATIONS.md)). Specialist weights in `weights/` and ONNX files in `models/` must be present locally.
* Tests: `python -m pytest` (see [docs/OPERATIONS.md](docs/OPERATIONS.md)).
* Alternative UI: a FastAPI + static-page UI exists in `src/vitasense/web/` (`scripts/serve_demo.sh`, default `http://127.0.0.1:8000`). The Streamlit UI above is the primary one.

## UI tour

The top bar has Home, Alerts, Investigations, Sources and Settings. A lake warm-up runs in the background on start; the first query is faster once the "Warming up" pill clears.

| View | What it does |
|---|---|
| **Home** | Overview counters (sources indexed, events indexed, active alerts), a chat-style search box, saved prompts, source picker, filters (minimum confidence, indoor/outdoor, category), a **+** button to upload a video. Searching opens a chat with ranked results, each with a playable snippet and bounding box; each result shows a CLIP relevance badge (the VLM "verify" button was removed). |
| **Sources** | A curated list of demo sources (from `demo_sources/videos.txt`; a curated source is shown only if it has at least one verified alert) plus anything you uploaded. Uploading a file saves it to `vitasense_uploads/` and starts the **primary ingest** silently in the background (no toast; one ingest at a time, the rest queue). Cards show status (indexed / ingesting % / queued / failed), duration, event count and a "Scenarios: N" chip. Card menu: Use in chat, Open, **Scenarios**, **Known people**, Re-ingest, Remove from list. The Scenarios dialog offers a pack and individual validated scenarios; **Save and analyse** runs the secondary ingest and the scenario run. Selections are stored per source in `.vitasense/sources.json`. | |
| **Alerts** | Verified alerts as cards grouped by scenario, with confidence. **Inspect** opens the clip around the event with the evidence **bounding box** drawn over the video (held across the event, following the track where a timeline exists). Each card shows the verifier score, threshold and reason. Filters, plus **Alert rule** to choose which scenarios are monitored. A "Stranger check results" panel appears when known-people checks have run. |
| **Investigations** | Saved search threads (auto-saved when you ask something on Home); reopen or delete. |
| **Known people** (Sources card menu) | Create a gallery (a use case such as "Household"), enrol people from uploaded photos or by picking a detected person from the video, then **Run stranger check**. Biometric data stays in `.vitasense/galleries/`. Details: [docs/KNOWN_PEOPLE.md](docs/KNOWN_PEOPLE.md). |
| **New alert rule** | The Alerts view "Alert rule" dialog: tick which validated scenarios are shown. Candidate scenarios do not appear here (the stranger option appears only when a gallery exists). |
| **Settings** | Default confidence, clear caches. |

## Pipeline at a glance

```mermaid
flowchart LR
    V[Video file] --> P
    subgraph P["Primary ingest (lake/service.ingest_primary)  5 fps, on upload"]
        D[YOLO11s detect + ByteTrack] --> C[best crop per track]
        C --> E[OpenCLIP ViT-B-32 embed]
    end
    E --> L[(LanceDB video_tracklets)]
    V --> S2
    subgraph S2["Secondary ingest (ingest_secondary), on Save and analyse"]
        S[Specialists fire / weapon / PPE / pose ~1.5 fps + audio gunshot / night intrusion, only those the scenarios need]
    end
    S2 --> L
    L --> Q[Search service (lake/service.py)\nCLIP text query + class alignment + rerank]
    Q --> UI[Streamlit UI]
    V --> O
    subgraph O["Scenario run (scenarios.run_for_video)  2 fps"]
        OB[observations: COCO yolo11n, pose, fire, weapon, PPE, audio, flash] --> R[rule candidates]
        R --> G{enabled.json gate\nvalidated only}
        G --> VF[Verifier: persistence, crops, specialist agreement,\nCLIP margin vs hard negatives]
    end
    VF --> A[alerts.json + evidence]
    A --> UI
```

Two separate passes read the same video: the *lake ingest* (search index, 5 fps; primary on upload, secondary per selected scenarios) and the *scenario pass* (alerts, 2 fps, cached per video in `obs_cache`). Details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Models in use

| Model | Size on disk | Role | Licence note | Used in |
|---|---|---|---|---|
| **YOLO11s** (Ultralytics, COCO, 80 classes) | ~19 MB (`yolo11s.pt`) | Main object detector for lake ingest, run on MPS (CoreML measured 1.2x slower) | AGPL-3.0 (Ultralytics) | `lake/data_lake.py` |
| **YOLO11n** | ~5.6 MB | COCO person/vehicle/bag/animal pass of the scenario engine (640 px; 960 px for site scenarios) | AGPL-3.0 | `scenarios/observations.py`, `rules_site.py` |
| **ByteTrack** (Ultralytics `bytetrack.yaml`, conf 0.22 in ingest) | none | Multi-object tracking, tracklet ids | AGPL-3.0 with Ultralytics | ingest and scenario pass |
| **OpenCLIP ViT-B-32** (OpenAI weights, FP16, 512-d) | ~340 MB | Crop and text embeddings for search; class-anchored relevance; also the alert verifier's image-text model (same open_clip model, no extra download) | OpenAI CLIP weights are MIT | `lake/data_lake.py`, `scenarios/verifier.py` |
| **Fire / smoke** (`firedetect-11s.pt`, `fire_smoke_yolov8n.pt`) | 19 MB / 6 MB | Specialist detectors | Third-party weights, licences not recorded here | scenarios 11, 38, 45 (not validated); ingest hazard tags |
| **Weapon** (`weapon_yolov8_cctv.pt`) | 6 MB | Specialist (known weak; scenario 27 is a hidden candidate until real weapon footage exists) | licence not recorded | ingest threat tags, scenario 27 |
| **PPE** (`ppe_yolov8n.pt`) | 5.6 MB | Helmet/vest items (no "missing" classes) | licence not recorded | scenario 41 (candidate) |
| **Pose** (`yolov8n-pose.pt`) | 6.8 MB | Keypoints for fall rule | AGPL-3.0 | scenario 6 (validated), 10 (candidate) |
| **Forklift** (`forklift_yolov8n.pt`, keremberke) | 6 MB | Specialist forklift detector | licence not stated on model card | scenario 43 (candidate) |
| **EfficientAT mn10_as** (AudioSet MobileNetV3, ONNX, CPU) | 24 MB | Audio tagging: infant cry, glass break (~15 ms per 2 s window) | MIT | `detectors/audio_events.py`, scenarios 9, 37 (candidates) |
| **YuNet + SFace** (OpenCV Zoo ONNX, CPU) | 0.2 MB + 39 MB | Face detection and 128-d embedding for known people | MIT / Apache-2.0 code; SFace training-data provenance to check | `detectors/faces.py`, scenario 3 (candidate) |
| **Apple Vision OCR** (`pyobjc-framework-Vision`) | system | Plate text on large vehicle crops | system framework | `detectors/ocr.py`, scenario 31 (candidate/hidden) |

The CLIP model can be changed with `VITASENSE_CLIP_MODEL` / `VITASENSE_CLIP_PRETRAINED` (default `ViT-B-32` / `openai`); changing it requires re-embedding the lake. The Qwen3-VL verifier and MLX were removed entirely. Weights and models (`weights/`, `models/`, `*.pt`, `*.onnx`, `*.mlpackage`) are large and git-ignored. Benchmarks and rejected alternatives (including the round-2 CLIP/YOLO benchmark that kept ViT-B-32 openai and yolo11s) are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md).

## Sampling rates and performance

| Stage | Rate |
|---|---|
| Lake ingest sampling | 5 fps (`sample_fps=5`, frames skipped with `cap.grab()`), batches of 8 |
| Specialists (fire, weapon, PPE, pose) during ingest | ~1.5 fps (`LAKE_SPECIALIST_FPS`; in code every 3rd sampled frame, so effectively ~1.67 fps) |
| Scenario observation pass | 2 fps, cached per video |
| Audio tagger window | 2 s window, 0.5 s hop |

Measured in this project on an M1 8 GB (figures supplied from the project's benchmark runs; reproduce with the scripts in [docs/OPERATIONS.md](docs/OPERATIONS.md); raw logs are not in the repo):

| Metric | Value |
|---|---|
| Ingest speed | about 0.24x realtime (a 100 s clip takes ~24 s), after the optimisation pass (6.8x faster than before) |
| Search | tens of milliseconds, cached repeat queries near-instant (retrieval benchmark target <25 ms) |
| LanceDB tuning (`scripts/bench_lake.py`, run 2; machine was loaded so timings are noisy) | `get_event_row` p50 13.8 -> 4.2 ms; `list_videos` 23.6 -> 3.6 ms; ANN query p50 12.4 -> 7.6 ms; fragments 104 -> 1 after optimize; re-ingest writes 0 duplicates |
| Alert verifier | CLIP margin on cached embeddings; target of about 10-30 ms per candidate (design target, not separately benchmarked). The former VLM took ~4 s per call and ~3.9 GB peak |
| Extra scenario passes | pose 0.06x, COCO 0.12x, PPE 0.14x, forklift 0.12x realtime (`evals/validation/person_pass_timing.json`) |
| Audio tagger | ~5 ms per 5 s clip on ESC-50 (`evals/audio_esc50.json`) |

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `VITASENSE_LAKE_DB` | `./vitasense_lancedb` (service); `serve_ui.sh` sets `demo_lancedb` | LanceDB directory; also holds `alerts.json`, `audit_rejected.json`, `obs_cache/`, `verifier_cache/`, `_ingest_state.json` |
| `VITASENSE_LAKE_CROPS` | `./lake_crops`; `serve_ui.sh` sets `demo_lancedb_crops` | Crops and thumbnails |
| `VITASENSE_CLIP_MODEL`, `VITASENSE_CLIP_PRETRAINED` | `ViT-B-32`, `openai` | open_clip model and weights for ingest and the verifier |
| `VITASENSE_YOLO_WEIGHTS` | `yolo11s.pt` | Lake detector weights (`LAKE_YOLO_WEIGHTS` is the older alias) |
| `LAKE_SPECIALIST_FPS` | `1.5` | Specialist detector rate during ingest |
| `LAKE_GATE_WEAPON` / `LAKE_GATE_PERSON` | `0` | `1` = gate the weapon specialist / the pose and PPE specialists on a person being detected in the frame |
| `LAKE_SPEC_THREADS` | `0` | `>1` runs specialists in a thread pool of that size |
| `VITASENSE_YOLO_DEVICE`, `VITASENSE_CLIP_DEVICE` | `mps` if available else `cpu` | Torch device for YOLO / CLIP (`LAKE_YOLO_DEVICE` / `LAKE_CLIP_DEVICE` older aliases) |
| `VITASENSE_NO_POST` | `0` | `1` = skip the background audio-gunshot and night-intrusion pass |
| `VITASENSE_INTRUSION_ALWAYS` | `0` | `1` = run the night-intrusion pass on well-lit video too (default skips it) |
| `VITASENSE_WRITE_CHUNKS` | `3` | Chunks buffered per LanceDB write during ingest, to cut fragment count (`LAKE_WRITE_CHUNKS` older alias) |
| `VITASENSE_UPLOAD_DIR` | `vitasense_uploads` | Where uploads are stored |
| `VITASENSE_DEMO_DIR` | `demo_sources` | Curated sources folder |
| `VITASENSE_SOURCES_LIST` | `demo_sources/videos.txt` | Curated source list file |
| `VITASENSE_STATE_DIR` | `<parent of VITASENSE_UPLOAD_DIR>/.vitasense` | UI state (investigations, rules, per-source `sources.json`, galleries, thumbs) |
| `VITASENSE_INGEST_CONCURRENCY` | `1` | Parallel UI ingests |
| `VITASENSE_GALLERY_DIR` | `.vitasense/galleries` | Known-people galleries |
| `VITASENSE_MODELS_DIR` | `./models` | Face ONNX models |
| `VITASENSE_FACE_MODEL` | `sface` | `sface` or `insightface` (non-commercial weights, not installed) |
| `VITASENSE_INSIGHT_PACK` | `buffalo_s` | InsightFace pack |
| `VITASENSE_AUDIO_MODEL` | `models/mn10_as.onnx` | Audio tagger ONNX path |
| `VITASENSE_MEDIA_HOST`, `VITASENSE_MEDIA_PORT` | `127.0.0.1`, random | Local media server for the UI player |
| `VITASENSE_UI_DEBUG` | unset | Print a debug line per UI run |
| `VITASENSE_WEB_*` | see `src/vitasense/web/` | Settings of the FastAPI alternative UI (`_HOST`, `_PORT`, `_VIDEO_DIRS`, `_ONLY_INGESTED`, `_UPLOADS`, `_CACHE`, `_NO_BROWSER`, `_FAKE`, `_NO_APP`) |

## Known limitations and honesty notes

Full evaluation report (datasets, results, what fails): [docs/EVALS.md](docs/EVALS.md).

* **Detection quality is mostly not measured with labels.** Alerts are rule candidates confirmed by a lightweight CLIP verifier. "Validated" means the promotion bar (>= 5 positive and >= 8 negative clips, 0 false-alarm clips, recall >= 50%) was met on the footage available here. Thresholds were calibrated and evaluated on the same clips, so the numbers are optimistic. After the VLM was removed all scenarios were re-gated: only fall (6, 16/25 positives, 0/36 negative alerts) and night intrusion (19, 5/6 positives, 0/31 negatives) are validated; every other scenario is `needs_revalidation`, `candidate` or `withdrawn` and emits nothing. The 21 older alerts in the demo lake are hidden until their scenarios are re-validated.
* **Proxy scenarios.** Several scenarios are indirect cues (for example scenario 11 "kitchen" fire is matched on a locker-room fire; scenario 45 "construction site" likewise). The alert name can claim more than the footage shows.
* **Fall detection**: with the verifier, 16 of 25 staged positives alert (recall 64%), 0 of 36 negative clips alerted, staged data only (GMDCSA24, four actors). Real elderly falls are untested.
* **Stranger detection is mostly unresolved at CCTV face sizes.** Faces are usually under 40 px; at the default operating point 80% of tests end "unresolved" and only 2 of 60 stranger tests were flagged. It is a candidate and emits no alerts.
* **Same-camera compilations.** Two demo clips (`factory_press_line_camA_compilation`, `factory_forklift_aisle_compilation`) are concatenations of many short clips from one camera, not continuous recordings; one clip counts as one site in validation.
* **Licences unrecorded** for two demo clips (`locker_room_fire_315s.mp4`, `road_intersection_thailand_fixed.mp4`). Do not redistribute them. Other clips: Wikimedia public domain or CC BY 4.0 (see `demo_sources/sources.json`).
* **Audio** (cry, glass): tested on ESC-50 audio only (cry precision 0.97 / recall 0.75; glass precision 0.79 / recall 0.375 at the configured thresholds); both scenarios are candidates.
* **Weapon (27)** has one low-resolution positive clip on disk; the scenario is a candidate and hidden. A `weapon_mode: flag_any` option (flag any single confirmed detection) exists in `candidates.rule_weapon` but is off by default.
* Per-camera calibration is required for speeding (32), wrong-way (33) and ANPR (31); nothing ships calibrated.
* Vendor-reported benchmark numbers in [docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md) were not run locally unless stated.

## Repository layout

```text
.
├── app.py                     # `streamlit run app.py` entry (runs src/vitasense/ui/main.py)
├── requirements.txt           # dependencies
├── pyproject.toml             # package "vitasense", pytest config (testpaths=tests, pythonpath=src)
├── src/vitasense/             # the package
│   ├── config.py              # shared paths (some modules still use cwd-relative paths: run from repo root)
│   ├── lake/                  # data_lake (ingest+search), service (facade), gallery, ids,
│   │                          #   codec_ingest (optional layer 1), video_snippet_generator
│   ├── scenarios/             # registry (50 scenario defs), specs, enabled.json/.py (gate), observations,
│   │                          #   candidates + rules_{person,site,audio,stranger}, packs (scenario packs),
│   │                          #   verifier + verifier_cal.json (alert verifier), stranger_check
│   ├── detectors/             # audio_events, faces, ocr, gunshot_detector, intrusion_detector
│   ├── alerts/                # alert reader/merger, SUPPRESSED_PAIRS, bbox derivation (boxes.py)
│   ├── ui/                    # Streamlit UI: main.py + views_*.py, dialogs, data, store, player, media_server
│   │                          #   (app.py / ui_components.py are the older monolithic UI)
│   ├── web/                   # FastAPI + static page alternative UI
│   └── evals/                 # eval_engine, metric_tracker (retrieval benchmark)
├── scripts/                   # setup_models, serve_ui.sh, serve_demo.sh, build_demo, bench_* (ingest, lake, clip, yolo, track),
│                              #   eval_* (incl. eval_verifier), 
│                              #   backfill_alert_boxes, migrate_lake, run_evals, download_test_dataset
├── tests/                     # pytest suites (alerts, lake, scenarios, ui, web, top-level) + benchmarks/
├── docs/                      # ARCHITECTURE, SCENARIOS, OPERATIONS, CHANGELOG, COVERAGE_PLAN, MODEL_SELECTION,
│                              #   KNOWN_PEOPLE, scenarios/*.md
├── evals/                     # metric_history.json, validation/ (per-scenario audits), result JSONs
├── demo_sources/              # curated demo clips, videos.txt, sources.json (provenance); git-ignored
├── demo_sources_candidates/   # footage collected for validation (person/, site/, pet/, audio/); git-ignored
├── demo_lancedb/              # demo lake: LanceDB table, alerts.json, audit_rejected.json, caches, evidence; git-ignored
├── weights/  models/          # specialist .pt weights; ONNX models (audio, faces)
└── Video_Lakehouse_MVP.md     # original MVP design document (historical)
```

Git-ignored (see `.gitignore`): video files, `.venv/`, `weights/`, `models/`, `*.pt`, `*.onnx`, `*.mlpackage`, `demo_sources*/`, `demo_dataset/`, `demo_lancedb*/`, `uploaded_videos/`, `vitasense_uploads/`, `.vitasense/`, `evals/site_obs_cache/`, `evals/site_evidence/`, `evals/validation/_cache/`, `*.log`. Because `demo_sources/` is ignored, `videos.txt` and `sources.json` are not versioned.

## Documentation index

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layers, data stores, memory and latency decisions, optimisation log, rejected options |
| [docs/SCENARIOS.md](docs/SCENARIOS.md) | Every scenario id, status, cue, validation footage, limitations; promotion policy |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | Adding sources, rebuilding alerts, audit workflow, tests, benchmarks, privacy |
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | Dated changes |
| [docs/EVALS.md](docs/EVALS.md) | Every eval done: datasets, methods and reproduce commands, results, honest reading, gaps |
| [docs/COVERAGE_PLAN.md](docs/COVERAGE_PLAN.md) | Scenario feasibility audit, footage plan, promotion process (section 6) |
| [docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md) | Model research (vendor numbers, not run locally) |
| [docs/KNOWN_PEOPLE.md](docs/KNOWN_PEOPLE.md) | Enrolment-based stranger rule, thresholds, evaluation, privacy |
| [docs/scenarios/person_safety.md](docs/scenarios/person_safety.md), [docs/scenarios/site_traffic.md](docs/scenarios/site_traffic.md) | Rules and validation notes for scenarios 6/10/41/43 and 34/35/39/29/5/32/33/31/28 |
| [Video_Lakehouse_MVP.md](Video_Lakehouse_MVP.md) | Original MVP design (historical) |
