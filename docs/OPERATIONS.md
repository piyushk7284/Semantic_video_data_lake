# Operations guide

Run every command from the repository root with the venv active (`source .venv/bin/activate`). Scripts that import the package need `PYTHONPATH=src` unless you ran `pip install -e .`. Product name VitaSense; package `vitasense`; env vars `VITASENSE_*` (full table in the [README](../README.md#environment-variables)). Old `BLUE_*` variables are still honoured through a shim in `src/vitasense/__init__.py`; `LAKE_SPECIALIST_FPS`, `LAKE_GATE_*` and `LAKE_SPEC_THREADS` keep their `LAKE_` names.

## 1. Adding a source

### A. Through the UI (any video)

Sources > **+ New source** (or the **+** on Home) > pick files. The file is copied to `vitasense_uploads/` and the **primary** ingest (YOLO + ByteTrack + CLIP) starts silently in the background; one ingest runs at a time and the rest queue (`VITASENSE_INGEST_CONCURRENCY`). A card shows progress; when it reads "Indexed" the video is searchable (search works while ingest is still running, chunk by chunk).

To get alerts, open the card menu > **Scenarios**, pick a pack (indoor/residential, outdoor, parking, industrial, office) and/or individual validated scenarios, then **Save and analyse**. That runs the **secondary** ingest (only the specialists and post detectors the selected scenarios need) and the scenario run (`scenarios.run_for_video`), which writes `alerts.json`. The selection is saved per source in `.vitasense/sources.json`. Only validated scenarios (today 6 fall and 19 night intrusion) are offered. The same steps are available from code: `service.ingest_primary`, `service.ingest_secondary`, `service.indexed_stages`.

### B. Curated demo source (shows in Sources with alerts)

1. Put the file in `demo_sources/` (this folder is git-ignored).
2. Add a line to `demo_sources/videos.txt`: `demo_sources/<file>.mp4<TAB>comma-separated scenario ids` (ids are hints, e.g. `11,14,38,45`). Lines starting with `#` are ignored. `VITASENSE_SOURCES_LIST` points the UI at a different list.
3. Add an entry to `demo_sources/sources.json` with `file`, `title`, `source_url`, `licence`, `indoor_outdoor` and notes. This is the provenance record; the UI reads `title` and `indoor_outdoor` from it. Record the licence before sharing anything.
4. Ingest and build alerts:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_demo.py --videos demo_sources/videos.txt
```

   Without `--videos` the script uses the older built-in clip set (`demo_dataset/manifest.json` plus a few extras), not `videos.txt`.
5. Restart the UI (`pkill -f streamlit; scripts/serve_ui.sh`). A curated source is listed only if it has at least one verified alert once any alerts exist.

### Expected times (M1 8 GB; reported project measurements)

| Step | Cost |
|---|---|
| Ingest (index for search) | ~0.24x realtime: a 5-minute video takes about 1.2 minutes |
| Scenario observation passes (cached afterwards) | COCO 0.12x, pose 0.06x, PPE 0.14x realtime; fire and weapon passes not measured separately here |
| Rules on cached observations | milliseconds to seconds per clip |
| Verifier | embedding of up to 3 evidence crops per candidate, cached in `<db>/verifier_cache/`; design target ~10-30 ms per candidate (not separately benchmarked). The former VLM took ~4 s per call |
| Secondary ingest | specialists at ~1.5 fps, only those the selected scenarios need |

## 2. Re-running the alerts build safely

```bash
# everything: ingest (skips indexed videos), detect, verify, write alerts
PYTHONPATH=src .venv/bin/python scripts/build_demo.py --videos demo_sources/videos.txt

# only re-detect / re-verify using the existing lake (one scenarios.run_for_video per clip)
PYTHONPATH=src .venv/bin/python scripts/build_demo.py --alerts-only --videos demo_sources/videos.txt

# only (re)ingest
PYTHONPATH=src .venv/bin/python scripts/build_demo.py --ingest-only --videos demo_sources/videos.txt
```

| Flag | Effect |
|---|---|
| `--ingest-only` / `--alerts-only` | Run one stage only |
| `--videos PATH...` | Explicit clips, or a text file (one path per line, optional `path<TAB>1,2,3`) |
| `--include-candidates` | Also run `candidate` scenarios; for validation runs only, alerts stay hidden until promoted |
| `--limit-clips N` | First N clips only |

Memory rules (8 GB machine):

* Run **one build at a time**. There is no VLM any more, so peak memory is YOLO plus CLIP (about 1.6 GB peak for CLIP on MPS at batch 64); models are freed at the end of each clip.
* Quit other heavy apps; stopping the Streamlit UI during a long build avoids competing for memory. If macOS swap grows by hundreds of MB, stop.
* The build is **resumable**: observations in `demo_lancedb/obs_cache/` cache the model passes, so rules re-run in milliseconds, and `demo_lancedb/verifier_cache/` caches evidence embeddings. Delete `obs_cache/` only if a detector changed and `verifier_cache/` only if the CLIP model changed. Each clip replaces only its own entries in `alerts.json` / `audit_rejected.json`.
* Output: `alerts.json`, `audit_rejected.json`, `alert_failures.json`, evidence crops and frames under `alerts_evidence/`. `alerts.json.bak` / `audit_rejected.json.bak` are earlier copies.
* Only `validated` scenarios run unless `--include-candidates` is given.
* To add missing evidence boxes to existing alerts without re-running anything: `PYTHONPATH=src python scripts/backfill_alert_boxes.py [--db demo_lancedb] [--force] [--dry]` (idempotent, writes `alerts.json.bak` once). `scripts/migrate_lake.py` upgrades older lake tables.

## 3. Audit workflow

| File (`demo_lancedb/`) | Meaning |
|---|---|
| `alerts.json` | Published alerts: verifier verdict `yes` (score >= the scenario's threshold in `verifier_cal.json`), scenario validated, not suppressed. Fields `verifier_score`, `verifier_threshold`, `verifier_method`, `verifier_reason`. This is what the Alerts view reads (`alerts.load_alerts`). The 21 alerts built before the VLM removal are hidden until their scenarios are re-validated |
| `audit_rejected.json` | Every other candidate with the verifier verdict and reason (for example `zeroshot margin 0.47 < 0.50`, `persistence: 1.2s < 2.0s`, `specialist conf 0.41 < 0.50`). Read it to find missed alerts or over-strict thresholds |
| `alert_failures.json` | Errors per video/scenario |

Procedure:

1. Open Alerts, **Inspect** each new alert, and compare the box and the verifier reason with the footage.
2. Skim `audit_rejected.json` for `uncertain` entries and for `no` verdicts on clips you know contain the event.
3. To **withdraw one alert** (a false positive on one video), add an entry to `SUPPRESSED_PAIRS` in `src/vitasense/alerts/__init__.py`: `("<video file name>", <scenario id>): "withdrawn by reviewer: <reason>"`. It applies at load and merge time, so no rebuild is needed. Restart the UI.
4. To **withdraw a whole scenario**, set its status to `withdrawn` (or `candidate`) in `src/vitasense/scenarios/enabled.json` with a `reason`.
5. For promotion or demotion run `scripts/eval_verifier.py` (`scores`, then `calibrate`; `--promote` updates `enabled.json`) and keep the record in `evals/validation/<id>.md` ([SCENARIOS.md](SCENARIOS.md#how-to-promote-a-scenario)). Thresholds in `src/vitasense/scenarios/verifier_cal.json` were calibrated and evaluated on the same clips, so the bar results are optimistic.

Current suppressed pairs are listed in [SCENARIOS.md](SCENARIOS.md#per-video-withdrawals-alertssuppressed_pairs).

## 4. Testing

```bash
python -m pytest                       # all suites (pyproject: testpaths=tests, pythonpath=src)
python -m pytest tests/scenarios -q    # enabled gate, rules (person, site, audio, stranger), verifier
python -m pytest tests/alerts tests/lake tests/ui tests/web -q
```

Suites: `tests/alerts`, `tests/lake`, `tests/scenarios`, `tests/ui` (Streamlit smoke, known people, media server), `tests/web` (FastAPI, supports `VITASENSE_WEB_FAKE=1`), and top-level pipeline, snippet, temporal-dedup and parallel-detector tests. `tests/test_pipeline.py` and some top-level tests need real video and model weights; they are slow and memory-hungry on an 8 GB machine, so run the lighter folders first. This documentation pass did not run the tests.

## 5. Benchmarks

All run from the repo root; none of them writes into the live lake unless stated.

| Script | Purpose | Example |
|---|---|---|
| `scripts/bench_ingest.py` | Ingest a video into a temp lake; prints wall seconds, x-realtime, tracklets, per-stage thread time and top results for a few queries | `PYTHONPATH=src python scripts/bench_ingest.py demo_sources/dogs_cctv_yard.mp4 --out /tmp/ingest.json` |
| `scripts/bench_lake.py` | LanceDB micro-benchmark: ingest rows/s, query p50/p95, `get_event_row`, `list_videos`, fragments. Run on a **copy** of a lake: `--mode legacy` (old access paths) vs `--mode current` | `cp -R demo_lancedb /tmp/lake_copy; PYTHONPATH=src python scripts/bench_lake.py --db /tmp/lake_copy --mode current` |
| `scripts/bench_clip.py`, `scripts/bench_yolo.py` | Round-2 image-text model and detector benchmark (see [MODEL_SELECTION.md](MODEL_SELECTION.md) section 7); raw JSON in `bench_work/` | `PYTHONPATH=src python scripts/bench_clip.py run --model ViT-B-32 --pretrained openai` |
| `scripts/eval_verifier.py` | Validate scenarios without a VLM: stages `scores`, `calibrate`, `probe`; writes `verifier_cal.json`, `evals/validation/<id>.md` | `PYTHONPATH=src python scripts/eval_verifier.py calibrate --ids 6,19` |
| `scripts/bench_track.py` | Tracker and detector benchmark (stages `detect`, `track`, `detbench`, `gating`) on cached detections | `PYTHONPATH=src .venv/bin/python scripts/bench_track.py detect --model yolo11s.pt` |
| `scripts/run_evals.py` | Retrieval benchmark (mAP, P@1, P@5, MRR, tIoU) on `test_dataset/`; history in `evals/metric_history.json` | `python scripts/run_evals.py --quick`, `--compare`, `--history` |
| `scripts/eval_audio.py`, `eval_audio_mix.py` | Audio tagger on ESC-50 clips and on clips mixed into demo video audio | results in `evals/audio_*.json` |
| `scripts/eval_person_scenarios.py` | Scenarios 6, 10, 41, 43: stages `obs`, `rules`, `sheets`, `verify` (CLIP verifier on a few candidates per clip) | writes `evals/validation/*` |
| `scripts/eval_site_scenarios.py` | Scenarios 34, 35, 39, 29, 5, 32, 33, 31, 28 | writes `evals/site_results.json`, `evals/validation/*` |
| `scripts/eval_scenarios.py` | Early rule report over demo clips (originally with a VLM) | `evals/scenario_report.md` |
| `scripts/eval_stranger.py` | Face ROC and stranger decisions on labelled own footage (local only) | `evals/stranger_eval.json` |

`bench_track.py` has a hard-coded default `--work` directory under a temporary path of a past session; pass `--work <dir>` explicitly. Measured numbers quoted in the README (0.24x realtime) came from project benchmark runs; reproduce them with `bench_ingest.py`. LanceDB numbers come from `bench_lake.py` (the machine was loaded, so timings are noisy).

## 6. Privacy and sensitive data

* **Everything is local.** No video, crop, embedding, face or audio is sent to an external service by the app. Model weights download from Hugging Face / GitHub on first use only.
* **Faces are biometric data.** Galleries (photos, embeddings, stranger-check evidence crops) live under `.vitasense/galleries/` (`VITASENSE_GALLERY_DIR`). Delete a person or gallery in the UI to remove its files. Do not copy `.vitasense/` off the machine. Details: [KNOWN_PEOPLE.md](KNOWN_PEOPLE.md).
* **Sensitive footage must not be published.** `home_ring_indoor_break_in_wm.mp4` is a real break-in recording and `night_home_invasion_cam11.mp4` is police-released robbery footage; do not publish them, their crops, evidence sheets or alert exports, even though the sources are public domain. `dogs_cctv_yard.mp4` has graphic content.
* **Licences.** `locker_room_fire_315s.mp4` and `road_intersection_thailand_fixed.mp4` have no recorded licence; UCF-Crime clips in `uploaded_videos/` are research-only. Do not redistribute.
* **Git-ignored** (`.gitignore`): all video files, `weights/`, `models/`, `*.pt`, `*.onnx`, `*.mlpackage`, `demo_sources/`, `demo_sources_candidates/`, `demo_sources_removed/`, `demo_dataset/`, `demo_lancedb*/` (lake, crops, alert evidence), `uploaded_videos/`, `vitasense_uploads/`, `.vitasense/` (galleries, UI state), `evals/site_obs_cache/`, `evals/site_evidence/`, `evals/validation/_cache/`, `evals/validation/**/*.jpg`, `*.log`. Untracked but **not** ignored at the time of writing: result JSONs under `evals/` (for example `evals/stranger_eval.json`, `evals/stranger_labels.json`, `evals/validation/sheets`). Check `git status` before committing and keep biometric or break-in derived files out of commits.

## 7. Doc/code notes for maintainers

* `scripts/setup_models.py` fetches YOLO11s (and exports CoreML), ViT-B-32 weights; it no longer checks `mlx-vlm` (removed); it does not download `models/mn10_as.onnx` (URL constant in `detectors/audio_events.py`, no fetch call found) or the specialist weights in `weights/`. Face ONNX files are fetched by `detectors.faces.ensure_models()`.
* The lake uses `yolo11s.pt` (MPS), not the CoreML package, even though `setup_models.py` exports `yolo11s.mlpackage`.
* The root `README` previously stated that the FastAPI web UI replaces Streamlit; `scripts/serve_ui.sh` (Streamlit) is the current primary entry.
