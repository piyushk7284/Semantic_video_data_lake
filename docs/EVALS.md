# VitaSense evaluation report

Status: 2026-11-17, branch `vitasense/local-first-overhaul`. This is a plain, honest account of every evaluation done so far, written for the project owner. All numbers are copied from files in the repo (`evals/results/*`, `evals/datasets/*`, `evals/validation/*`, `docs/MODEL_SELECTION.md` section 7, the scripts). Nothing was re-run for this document. Where a number or a before/after comparison is not in any file, it is marked **GAP** rather than guessed.

Short version:

* **No scenario currently meets the promotion bar on held-out data.** The two scenarios flagged `validated` (fall 6, night intrusion 19) were validated on small staged sets with thresholds fitted and scored on the same clips. On the larger dataset built later, fall fails (recall 0.00 to 0.28 depending on the run, see 3.1).
* **Search is weak on natural-language queries** (headline P@1 0.150, recall 0.220 on 254 queries) and good only on trivial "a person walking" style queries.
* **Class labels in the lake are unreliable**: 48% of 200 audited crops had the wrong top label (target was under 5%).
* **Tracking is moderate**: IDF1 0.29 to 0.79, many ID switches on crowded or moving-camera sequences.
* **Model choices (ViT-B-32 openai, yolo11s) were confirmed** by benchmark, within noise limits.
* **Many pipeline changes have no recorded before/after measurement** (section 3.8).

Contents: 1 Datasets, 2 Methods and reproduce commands, 3 Results, 4 What the numbers say, 5 Limitations, 6 Gaps.

---

## 1. Datasets

Location: `evals/datasets/<scenario>.jsonl`, one JSON line per video (or audio clip); media is git-ignored (`eval_data/`, `test_dataset/`, `demo_*`). Schema and rebuild instructions: `evals/datasets/README.md`. Source, licence, size and caveats per dataset: `evals/datasets/MANIFEST.md`. Network downloads total about 33 GB of a 100 GB budget (about 21.7 GB on disk).

### 1.1 Split rule

`split` is dev or test, chosen by the md5 of the video **basename**, roughly 50/50. A source video is never split across dev and test. Intent: calibrate on dev, report on test. A video can appear in several scenario files (for example a fire clip that is also a negative for weapon). `normal.jsonl` negatives (471 videos) are added to every scenario's negative pool by `eval_pipeline.py`.

### 1.2 Per-scenario counts (counted from the .jsonl files)

"coarse" = interval is an approximation (whole clip or window from notes); "review" = flagged `needs_review`, a human has not confirmed it.

| file | videos | pos dev / test | neg dev / test | coarse | needs_review | main sources |
|---|---|---|---|---|---|---|
| fall | 767 | 244 / 199 | 163 / 161 | 35 | 35 | OmniFall OF-Syn 400, GMDCSA24 160, CAUCAFall 100, UR Fall 100, demo clips 7 |
| fire | 34 | 13 / 16 | 4 / 1 | 20 | 25 | Bilkent VisiFire 24, UCF-Crime 9, demo_sources 1 |
| explosion | 125 | 57 / 68 | 0 / 0 | 18 | 22 | XD-Violence 103, UCF-Crime 21, demo_sources 1 |
| weapon | 139 | 63 / 67 | 4 / 5 | 45 | 45 | XD-Violence 104, UCF-Crime 23, demo_sources 3 positives and 9 negatives |
| burglary_intrusion | 22 | 8 / 14 | 0 / 0 | 9 | 8 | UCF-Crime 13, demo_dataset 6, demo_sources 2, MEVA 1 |
| robbery_assault | 152 | 84 / 68 | 0 / 0 | 22 | 25 | XD-Violence 137, UCF-Crime 15 |
| person_vehicle | 136 | 71 / 65 | 0 / 0 | 15 | 20 | XD-Violence 106, UCF-Crime 23, MEVA 5, demo_sources 2 |
| crowd_count | 12 | 9 / 3 | 0 / 0 | 3 | 3 | MOT17 3, MOT15 6, demo 3 |
| loitering_dwell | 5 | 3 / 2 | 0 / 0 | 5 | 5 | MOT17 and MOT15 gt-derived dwell |
| abandoned_object | 6 | 4 / 2 | 0 / 0 | 6 | 5 | UniDataPro 5, MEVA 1 |
| cry_glass_audio | 162 | 33 / 49 | 36 / 44 | 82 | 2 | ESC-50 160 (audio), demo 2 |
| normal (negatives for all) | 471 | 0 / 0 | 230 / 241 | 0 | 0 | XD-Violence 300, UCF-Crime 150, CUHK Avenue 16, demo 5 |

Scenarios with no open annotated video (PPE, forklift proximity, pet activity, night intrusion, weapon from real CCTV): hand-annotation list in `evals/datasets/manual_todo.md` (nothing filled in yet; candidate intervals there are rule outputs marked `needs_review`, not ground truth).

### 1.3 Sources and licences (summary of MANIFEST.md)

| dataset | scenarios | licence | notes |
|---|---|---|---|
| UCF-Crime test (290 annotated videos: 150 Normal + mapped abnormal classes) | fire, explosion, weapon, burglary, robbery, person_vehicle, normal | research / non-commercial | 320x240; 7.84 GB. Shoplifting, Stealing, Vandalism, Arrest have no scenario |
| UCA captions | NL search queries on 45 UCF records | Apache-2.0 | queries only for the subset UCA annotated |
| XD-Violence test (800 videos) | explosion, weapon (shooting), robbery_assault (fighting/abuse), person_vehicle (car accident), normal | research / non-commercial | 10.87 GB; mostly movie and YouTube footage, not CCTV |
| UR Fall Detection | fall | CC BY-NC-SA 4.0 | cam0: 30 falls + 40 ADL; cam1 adds 30 falls with assumed-sync labels (coarse) |
| GMDCSA24 | fall | MIT repo, labels CC BY-NC-SA | 160 videos, 4 subjects |
| CAUCAFall | fall | CC BY 4.0 | 100 videos, 10 subjects |
| OmniFall OF-Syn | fall | CC BY-NC-SA 4.0 | synthetic (diffusion generated), deterministic subset 250 fall + 150 non-fall |
| MEVA | person_vehicle, abandoned_object, burglary | CC BY 4.0 | only 5 five-minute clips and 2 example clips (throttled S3) |
| MOT17 (3 sequences), MOT15 (6 sequences) | crowd_count, loitering_dwell | CC BY-NC-SA 3.0 | dwell intervals derived from gt by a heuristic (coarse) |
| Bilkent VisiFire | fire | research, no explicit licence | 13 fire + 6 smoke + 5 assumed-negative clips; whole-clip labels |
| UniDataPro abandoned-object | abandoned_object | CC BY-NC-ND 4.0 (evaluation only) | 5 clips, no drop time labelled |
| ESC-50 | cry_glass_audio | CC BY-NC 3.0 | 5 s clips, whole interval coarse |
| CUHK Avenue (training) | normal | research use | 16 normal-only videos |
| Local demo clips (`demo_dataset`, `demo_sources`) | various | per clip (see manifests) | positives are coarse whole-clip or visual-note windows |

All of these licences are non-commercial or research-only in the main. The eval data must not be redistributed or used commercially.

### 1.4 Not available (from MANIFEST.md)

Original PETS2009/AVSS/PETS2006 (dead links), FIRESENSE (host too slow), MEVA beyond 5 clips (throttled), ShanghaiTech and Avenue test (no anomaly-type labels), OmniFall staged videos (not hosted), open weapon video sets (image-only), open loitering video, and any open PPE, forklift, pet or night-intrusion video with temporal labels.

### 1.5 Coarse-label caveats

* Many positives are whole-clip intervals (see coarse counts above). Strict temporal IoU against a whole clip rewards any detection inside the clip, and punishes tight predictions; recall and precision for those scenarios are indicative only.
* XD-Violence multi-label videos share one segment list across scenario files (coarse, `needs_review`).
* Bilkent negatives are assumed, not verified.
* MOT dwell intervals are a heuristic (pedestrian within one body-height for at least 10 s).
* The fall set is dominated by synthetic videos (400 of 767).

---

## 2. Methods and reproduce commands

General conventions (from `scripts/eval_pipeline.py`): event-level matching with temporal IoU >= 0.3; threshold fitted on dev only (lowest verifier score giving 0 false-alarm negative videos on dev), then reported on test; **promotion bar** is at least 5 positive and 8 negative videos, 0 false-alarm videos, recall >= 0.5, all on test. Heavy runs take `/private/tmp/claude-501/heavy.lock`, must not run while Streamlit is up, and use isolated dbs and caches in `evals/results/_cache` (resumable). `demo_lancedb` is never written. Scenario name to id: fall 6, fire 11, weapon 27, explosion 38, burglary_intrusion 26 (ALIASES in the script).

### 2.1 Alerts eval

For each video in the scenario's positives plus negatives, runs the scenario rule and the lightweight verifier in an isolated lake and compares the resulting alerts with ground-truth intervals. Reports "current verdict" (the pipeline's own threshold) and "fit" (dev-fitted threshold). Metrics: TP/FP/FN, precision, recall, false-alarm videos, false alarms per hour of negative video, video-level recall.

```
for s in fall fire weapon explosion burglary_intrusion; do
  PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py alerts --scenario $s --split dev,test
done
```

Offline verifier calibration (fall): run `eval_pipeline.py alerts --scenario fall --raw --refresh` once (stores every candidate with its CLIP score, rule facts and colour/flicker features), then `PYTHONPATH=src .venv/bin/python scripts/eval_fit.py --scenario fall [--write] [--max-duration 150]`. It simulates the cascade (persistence, specialist, feature gates, threshold), greedily searches gates on dev (maximise dev event recall at 0 false-alarm negative videos, ties to fewest gates), reports dev and test, and with `--write` stores the winner in `src/vitasense/scenarios/verifier_cal.json`. Test is never used for choices.

Older validation (before the unified harness): `scripts/eval_verifier.py` (calibration and evaluation on the same clips, so optimistic) and `scripts/eval_person_scenarios.py`; per-scenario records in `evals/validation/<id>.md`.

### 2.2 Search eval

Per-video search: each query from the dataset files (UCA natural-language captions, `queries` field) and from templates in `evals/datasets/queries_templates.py` ("a person falling", "a person walking", "a car") is run against that video's lake with k=10 and min relevance 50. Metrics: precision at 1, 5, 10, event recall, fragmentation (segments per hit event), returned and display clip durations, latency p50/p95, peak RSS.

```
PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py search --split dev,test
```

Round 3 adds report splits in `search.json` (`summary.groups`) by whether the query is coarse and whether its target is an indexable lake class (person / car vs `not_lake`). The target is derived from the query text by keywords, which is crude.

### 2.3 Tracking eval

MOT15 and MOT17 pedestrians, ByteTrack, yolo11s, about 5 fps, up to the first 600 source frames, scored with IDF1, ID switches, MOTA against `bboxes` ground truth. Run once on 2026-11-17.

```
PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py tracking
```

### 2.4 Lake statistics

Read-only copy of `demo_lancedb`: tracklet duration distribution, by class, by track-id range, small boxes (normalised area below 0.005). Reproduces an earlier investigation into short fragments.

```
PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py lake-stats --db demo_lancedb
```

### 2.5 Wrong-label audit (crop audit)

200 random rows from `demo_lancedb` (seed 0). Contact sheets (indices only, predicted label hidden) were viewed and labelled by the model in a single pass, not by a human. Labels are in `evals/datasets/crop_labels.jsonl`; computed with `metrics.wrong_label_rate` (in `src/vitasense/evals/metrics.py`). Target was a wrong rate under 5%.

### 2.6 Model benchmark (docs/MODEL_SELECTION.md section 7)

M1, 8 GB, MPS, fp32, torch 2.15, open_clip 4.2.1, ultralytics 8.4.208. Scripts: `scripts/bench_clip.py`, `scripts/bench_yolo.py` (helpers in `scripts/bench_track.py`); raw JSON in `bench_work/` (clip/res_*.json, yolo_results.json, yolo_detect.log). Models ran one at a time under the heavy lock.

* CLIP candidates: ViT-B-32 openai (current), ViT-B-32 laion2b, ViT-B-16-SigLIP webli, MobileCLIP-S1, MobileCLIP2-S0, MobileCLIP2-S2. Speed on batch of 64 crops; text-to-crop retrieval on 578 crops from `demo_lancedb_crops` (18 classes, query "a photo of a {class}"); zero-shot verifier AUC for fall (25 pos / 36 neg clips, 8 frames each, max over frames) and fire (12 positive frames vs 186 other frames).
* YOLO candidates: yolo11n, yolo11s (current), yolo26n, yolo26s, with yolo11m pseudo-labels (conf >= 0.40) as reference on 4 demo videos at 5 fps, first 120 s (2,193 frames); precision/recall at IoU 0.5.

### 2.7 Motion-gate A/B and ingest benchmark

* `src/vitasense/detectors/motion_gate.py` implements frame-difference gating (env `VITASENSE_MOTION_GATE`, default off; threshold 1.5, changed-pixel fraction 0.01, heartbeat 0.4 s) with tests in `tests/lake/test_motion_gate.py`.
* `scripts/bench_ingest.py VIDEO [--db DIR] [--queries ...] [--out result.json] [--sample-fps N]` is the reproducible ingest benchmark (wall seconds, x-realtime, tracklets, per-stage thread time). `scripts/bench_lake.py` benchmarks LanceDB operations. `scripts/bench_track.py gating` was the earlier gating what-if.
* **GAP**: no result artefact for a motion-gate A/B or a post-change ingest benchmark exists in the repo (see 3.7 and 6).

---

## 3. Results

### 3.1 Alerts

**Round 1 (partial data, small sets)** (BASELINE.md; unchanged for fire, weapon, explosion and burglary afterwards):

| scenario | thr (dev fit) | test n_pos / n_neg | operating point | TP/FP/FN | precision | recall | FA videos | FA/h | verdict |
|---|---|---|---|---|---|---|---|---|---|
| fall (6) | 0.783 | 3 / 5 | current = fit | 2/0/1 | 1.00 | 0.67 | 0 | 0 | not yet (n_pos 3 < 5, n_neg 5 < 8) |
| fire (11) | 0.312 | 1 / 4 | current | 0/0/2 | 0 | 0 | 0 | 0 | not yet |
| fire (11) | | | fit | 0/8/2 | 0 | 0 | 1 | 86.9 | not yet (dev: 2/5/3, recall 0.40 at the fit) |
| weapon (27) | 0.733 | 1 / 9 | current = fit | 0/0/1 | 0 | 0 | 0 | 0 | not yet |
| explosion (38) | 0.364 | 5 / 4 | current | 0/0/5 | 0 | 0 | 0 | 0 | not yet |
| explosion (38) | | | fit | 0/10/5 | 0 | 0 | 1 | 49.5 | not yet |
| burglary_intrusion (26) | none (no scored dev negatives) | 9 / 4 | current | 0/0/13 | 0 | 0 | 0 | 0 | not yet |

Fire, weapon, explosion and burglary files (`evals/results/alerts_*.md`, 12:58 on 2026-11-17) still show these small sets; **the datasets have since grown** (for example fire 34 videos, weapon 139, explosion 125, section 1.2), so these results have **not been refreshed** on the full sets (GAP). Verifier best-score distributions per video are in `alerts_<scenario>.md`; two features of note: explosion test positives score high (min 0.906, p50 0.956) but the pipeline's current verdict still rejected all 5 (0/0/5), and test negatives reach 0.445, so the dev-fitted 0.364 raises 10 false alarms; weapon test positive has best score 0.

**Round 2: fall on the larger set (77 videos)** (BASELINE.md):

| split | op | n_pos / n_neg | TP/FP/FN | precision | recall | FA videos | FA/h |
|---|---|---|---|---|---|---|---|
| dev | current verdict | 15 / 25 | 1/5/14 | 0.17 | 0.07 | 5 | 61.8 |
| dev | fit thr 0.951 | 15 / 25 | 0/0/15 | 0 | 0 | 0 | 0 |
| test | current verdict | 20 / 22 | 3/0/17 | 1.00 | 0.15 | 0 | 0 |
| test | dev-fitted 0.951 | 20 / 22 | 0/0/20 | 0 | 0 | 0 | 0 |

Verdict then: not promotable. Most UR Fall and GMDCSA24 falls got no candidate (best verifier score p50 = 0); five ADL negatives raised alarms at the current threshold (one at 0.95), so no threshold separated them. The earlier 2/0/1 on 8 clips was small-sample optimism.

**Later fall runs on the full fall dataset** (files written later in the day; code state of each run is not recorded, see 6):

| file | written | split | n_pos / n_neg | TP / FP / FN | precision | recall | FA videos | FA/h |
|---|---|---|---|---|---|---|---|---|
| `fit_fall.md` (gated, calibration fitted on dev: zeroshot threshold 0.6401 plus rule_score >= 0.6415) | 14:39 | dev | 95 / 93 | 27 / 4 / 68 | 0.871 | 0.284 | 0 | 7.9 |
| | | test | 68 / 109 | 17 / 3 / 51 | 0.850 | 0.250 | 0 | 4.9 |
| `fit_fall.md` threshold-only reference (0.8363, no gates) | 14:39 | dev | 95 / 93 | 19 / 2 / 76 | 0.905 | 0.200 | 0 | 3.9 |
| | | test | 68 / 109 | 13 / 1 / 55 | 0.929 | 0.191 | 0 | 1.6 |
| `alerts_fall.md` (current verdict and dev-fit thr 0.472) | 15:56 | dev | 60 / 43 | 0 / 0 / 60 | 0 | 0 | 0 | 0 |
| | | test | 60 / 49 | 0 / 0 / 60 | 0 | 0 | 0 | 0 |

`fit_fall` verdict: **NOT YET** (recall 0.25 < 0.5). `alerts_fall.md` verdict: **NOT YET** (recall 0.00 < 0.5). In `alerts_fall.md` best verifier score is 0 for the median positive and negative alike (positives max 0.419 dev / 0.432 test; negatives max 0.471 dev / 0.435 test), i.e. the rule yields no candidate for most clips. The n_pos of 60 per split differs from the 95/68 in `fit_fall`; the reason for the smaller n is not documented in the files I read (GAP).

**Earlier "validated" records (small staged sets, same clips for calibration and scoring, optimistic)** (`evals/validation/6.md`, `19.md`):

| scenario | clips | positives alerted | negatives with alert | threshold | recall | promotion bar |
|---|---|---|---|---|---|---|
| 6 fall (GMDCSA24 staged + ADL) | 25 pos / 36 neg | 16 / 25 (rule alone 16/25) | 0 / 36 | 0.5 | 0.64 | MET (optimistic) |
| 19 night intrusion (demo night clips) | 6 pos / 31 neg | 5 / 6 (rule alone 6/6) | 0 / 31 (rule alone 11/31) | 0.939 | 0.833 | MET (optimistic) |

These are the only basis for the two `validated` flags in `enabled.json`. They have no held-out split.

### 3.2 Search

Four generations of the same eval. They are **not directly comparable**: the query set and the search path changed between them.

| run | file / source | queries | P@1 | P@5 | P@10 | event recall | frag mean | returned clip p50 / share < 2 s | display p50 | latency p50 / p95 | peak RSS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Round 1 | BASELINE.md | 14 (UCA explosion only) | 0.357 | 0.275 | 0.268 | 0.500 | 1.43 | 1.2 s / 59% | not reported | 54 / 150 ms | 1791 MB |
| Round 2, before display padding | `search_old.md` | 53 | 0.208 | 0.186 | 0.184 | 0.245 | 1.545 | 1.2 s / 61% (19% exactly 0 s) | 1.8 s (58% < 2 s) | 13.2 / 69.6 ms | 1512 MB |
| Round 2, after | BASELINE.md | 53 | 0.208 | 0.187 | 0.187 | 0.226 | 1.33 | 5.0 s / 19% (0% zero) | 7.5 s (0% < 2 s) | 11 / 69 ms | 1738 MB |
| Round 3, all queries | `search.md` | 730 | 0.060 | 0.057 | 0.056 | 0.085 | 1.08 | 14.0 s / 10.3% (0.2% zero) | 16.5 s (0% < 2 s) | 15.9 / 78.5 ms | 1794 MB |

Round 2 by source: UR Fall "a person falling" 30 queries, recall 0 and P@5 0 (fall is not a lake class); GMDCSA24 falls 0/3; UCA explosion 14 queries recall 0.43, P@5 0.28; MOT17, retail and protest "a person walking" 5/5 hits.

**Round 3 report splits (730 queries, k=10, min relevance 50)**:

| group | n | P@1 | P@5 | P@10 | recall |
|---|---|---|---|---|---|
| **headline: non-coarse + lake-class target** | 254 | 0.150 | 0.139 | 0.139 | 0.220 |
| all queries (old definition) | 730 | 0.060 | 0.057 | 0.056 | 0.085 |
| non-coarse lake-class: UCA / natural language | 245 | 0.122 | 0.111 | 0.111 | 0.196 |
| non-coarse lake-class: template | 9 | 0.889 | 0.889 | 0.889 | 0.889 |
| coarse + lake-class | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| target not a lake class (fall + text-only) | 473 | 0.006 | 0.006 | 0.006 | 0.006 |
| of which fall | 446 | 0.002 | 0.002 | 0.002 | 0.002 |
| of which text-only | 27 | 0.074 | 0.074 | 0.074 | 0.074 |

The drop from 0.21 (53 queries) to 0.06 is composition: 446 "a person falling" template queries (fall is not an indexable lake class) pull the all-query mean down; it is not a regression. The returned-clip statistics changed because display padding / min length was added to `search`, so round 1 and later are not comparable on duration.

### 3.3 Tracking

Round 2 (MOT17 only; MOT15 was empty because of a loader bug, below):

| sequence | split | frames | IDF1 | ID switches | MOTA |
|---|---|---|---|---|---|
| MOT17-02 | test | 100 | 0.304 | 31 | 0.185 |
| MOT17-04 | test | 100 | 0.469 | 25 | 0.310 |
| MOT17-09 | dev | 88 | 0.496 | 61 | 0.420 |

**MOT15 bug fix (Round 3).** `load_mot_gt` treated column 7 as the MOT17 class id and kept only class 1. MOT15 gt has 10 columns (`frame,id,x,y,w,h,conf,x3d,y3d,z3d`), so column 7 is x3d and every row was dropped: empty ground truth, all predictions counted as false positives (IDF1 about 0, MOTA -76). The class filter now applies only to 9-column (MOT17) rows. Tests: `tests/evals/test_eval_pipeline.py`. The fetch and conversion were correct. The tracking command also dedupes videos shared by crowd_count and dwell records.

Current results (`tracking.md`):

| sequence | split | frames | IDF1 | ID switches | MOTA |
|---|---|---|---|---|---|
| MOT15 PETS09-S2L1 | dev | 795 | 0.736 | 18 | 0.803 |
| MOT15 TUD-Stadtmitte | dev | 36 | 0.791 | 9 | 0.755 |
| MOT15 TUD-Campus | dev | 15 | 0.451 | 10 | 0.280 |
| MOT15 ADL-Rundle-6 | dev | 88 | 0.497 | 65 | 0.419 |
| MOT15 ADL-Rundle-8 | dev | 109 | 0.290 | 135 | 0.276 |
| MOT15 Venice-2 | dev | 100 | 0.552 | 27 | 0.411 |
| MOT17-02 | test | 100 | 0.304 | 31 | 0.185 |
| MOT17-04 | test | 175 | 0.429 | 36 | 0.287 |
| MOT17-09 | dev | 88 | 0.496 | 61 | 0.420 |

MOT17-04 changed from 100 to 175 frames because the mp4 was regenerated at full length (IDF1 0.469 to 0.429, ID switches 25 to 36); MOT17-02 and 09 are unchanged. The first-round tracker figure in `docs/MODEL_SELECTION.md` 7.3 is a proxy (tracks per concurrent object, short-track fraction) with no ground truth; HOTA/IDF1 against MOT15 was not run in that benchmark (download aborted for budget).

### 3.4 Lake statistics (`demo_lancedb`, read-only copy)

2,874 rows: median 2.6 s, p25 0.2 s, p75 15.8 s, share under 2 s 45.6%, exactly 0 s 22.1%.

| track-id range | n | median s | share < 2 s | share 0 s |
|---|---|---|---|---|
| 0-10 | 393 | 19.8 | 0.059 | 0.018 |
| 10-100 | 412 | 16.4 | 0.177 | 0.056 |
| 100-1000 | 806 | 2.2 | 0.459 | 0.102 |
| 1000-20000 | 541 | 1.4 | 0.556 | 0.137 |
| 20000 and above | 722 | 0.0 | 0.753 | 0.622 |

Top classes (n, median s, share < 2 s, share 0 s): car 975 (3.8, 0.385, 0.082), person 537 (1.8, 0.518, 0.326), truck 173 (2.4, 0.422), fire 151 (0.0, 0.748, 0.675; 76% small boxes), chair 149 (19.8, 0.141), smoke 143 (1.8, 0.531), weapon 138 (0.0, 0.790, 0.659), gloves 74 (0.9, 0.662), cell phone 32 (1.0, 0.750; 75% small boxes), helmet 19 (0.0, 0.947). Small-box rows are dominated by car 336, fire 115, person 114, weapon 60. Full tables: `lake_stats.md`.

These statistics are the "before" for the stitching and min-evidence changes (3.6). **GAP**: `lake_stats.md` was written at 13:10 on 2026-11-17 and has not been re-run after stitching, so no "after" exists in the repo.

### 3.5 Wrong-label audit (200 crops, `demo_lancedb`, `evals/datasets/crop_labels.jsonl`)

Overall wrong 96 / 200 = **48.0%** strict; 46.0% with car/truck/bus merged; 29.4% (45 / 153) after excluding the 47 crops (23.5%) in which no recognisable object is visible (those are counted as wrong in the 48%). Target was under 5%.

| top label | n | wrong | rate |
|---|---|---|---|
| car | 76 | 10 | 13% (truck/vehicle confusion included; 7 of the 9 "fire" errors are car taillights) |
| person | 38 | 21 | 55% (13 on crops with no person: dashcam mounts, seat belts, backgrounds; 6 are cars or motorcycles) |
| fire | 10 | 9 | 90% (7 are car brake lights) |
| truck | 9 | 3 | 33% |
| gloves | 9 | 9 | 100% (dogs, background) |
| weapon | 9 | 9 | 100% (persons, backgrounds) |
| chair | 8 | 2 | 25% |
| smoke | 6 | 6 | 100% |
| suitcase | 5 | 5 | 100% |
| dog | 4 | 0 | 0% |
| all other labels (28 crops: laptop, bowl, handbag, couch, hair drier, helmet, bench, tv, refrigerator, backpack, toothbrush, toilet, traffic light, microwave, vest) | 28 | 26 | 93% |

This audit is the "before" for label gating. The label-gating code (`src/vitasense/lake/labels.py`, per-label calibration in `src/vitasense/lake/label_cal.json`) was fitted on 355 crops: 155 hand-labelled by another agent plus these 200 (`label_cal.json` field `fit_on`). **GAP**: no wrong-label rate after gating was measured on held-out crops; and because the audit crops were also used to fit the calibration, an "after" on the same 200 would be optimistic.

### 3.6 Model benchmark (docs/MODEL_SELECTION.md section 7)

**CLIP candidates, speed and accuracy** (on 578 crops and fall/fire sets as above):

| model | img crops/s (b64) | e2e crops/s | MPS MB | hit@1 | hit@5 | p@10 | img-to-class | fall AUC | fire AUC | mean AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| ViT-B-32 openai (current) | 158 | 117 | 1613 | 0.33 | 0.61 | 0.36 | 0.486 | 0.822 | 0.880 | **0.851** |
| ViT-B-32 laion2b | 151 | 124 | 1613 | 0.44 | 0.72 | 0.47 | 0.445 | 0.772 | 0.757 | 0.764 |
| ViT-B-16-SigLIP webli | 38 | 36 | 2572 | 0.44 | 0.83 | 0.41 | 0.436 | 0.849 | 0.756 | 0.802 |
| MobileCLIP-S1 | 41 | 36 | 3363 | 0.39 | 0.61 | 0.34 | 0.460 | 0.839 | 0.731 | 0.785 |
| MobileCLIP2-S0 | 73 | 58 | 4386 | 0.61 | 0.72 | 0.48 | 0.464 | 0.814 | 0.802 | 0.808 |
| MobileCLIP2-S2 | 30 | 26 | 4481 | 0.39 | 0.72 | 0.45 | 0.467 | 0.819 | 0.810 | 0.815 |

Weapon AUC was not scored (no valid weapon positive frame on disk; computed values 0.06-0.12 are meaningless and were excluded). SigLIP2 variants were not tested (download budget). With 18 queries one query equals 0.056 of hit@k and fire has 12 positives (AUC CI roughly +-0.1), so differences of a few points are noise. Decision: keep ViT-B-32 openai (best mean verifier AUC, 4-5x faster than SigLIP B/16 and MobileCLIP-S1/S2 on MPS; switching requires re-embedding the lake). MobileCLIP was not faster on MPS in fp32; Core ML / ANE and fp16 were not tested.

**YOLO candidates** (4 demo videos, 2,193 frames, pseudo-labels from yolo11m, so favouring the YOLO11 family):

| weights | ms/frame | FPS | person P | person R | vehicle P | vehicle R |
|---|---|---|---|---|---|---|
| yolo11n | 12.6 | 79 | 86.4 | 73.6 | 71.1 | 84.9 |
| yolo11s (current) | 22.8 | 44 | 76.4 | 87.4 | 67.7 | 95.8 |
| yolo26n | 12.8 | 78 | 88.5 | 62.5 | 83.1 | 69.1 |
| yolo26s | 25.9 | 39 | 78.0 | 88.7 | 70.5 | 97.4 |
| yolo11m (reference) | 51.5 | 19 | - | - | - | - |

ByteTrack proxy (tracks per concurrent object / short-track fraction under 1 s, mean over four videos): yolo11n 5.3 / 0.21, yolo11s 6.0 / 0.31, yolo26n 6.4 / 0.29, yolo26s 6.2 / 0.27; no clear winner. Decision: keep yolo11s (nano loses 14 points of person recall and 11 of vehicle recall; yolo26s is +1.3 / +1.6 recall but 14% slower). yolo11n is 1.8x faster if throughput matters more than recall. Other recorded results: CoreML (ANE) for YOLO measured 1.2x slower than MPS (code docstring); alternative trackers (OC-SORT, BoT-SORT, Hybrid-SORT): ByteTrack kept, no result artefact (reported only).

**Verifier-related earlier evals** (outside the unified harness, calibrated and scored on the same clips): ESC-50 audio tagger, cry precision 0.97 / recall 0.75, glass 0.79 / 0.375 (`evals/audio_esc50.json`, per `docs/CHANGELOG.md`); stranger / known-people eval on 36 faces (`evals/stranger_eval.json`, `docs/KNOWN_PEOPLE.md`; not re-summarised here); site and traffic scenarios on 17 fixed-camera clips with no scenario meeting the bar (`docs/scenarios/site_traffic.md`).

### 3.7 Motion gate A/B and ingest benchmark

* Motion gate: **GAP**. `docs/ARCHITECTURE.md` lists it as "evaluated as a what-if (`bench_track.py gating`); not adopted (reported; no result artefact in repo)". The new `motion_gate.py` module is off by default; no A/B numbers (speed saved, recall lost) are stored.
* Ingest benchmark: `scripts/bench_ingest.py` exists but **no result file is stored**. Figures recorded elsewhere, not re-measured here: ingest about 0.24x realtime after the optimisation pass (reported, `docs/CHANGELOG.md`, 2026-11-16, "6.8x" speedup); LanceDB tuning (`scripts/bench_lake.py`, run 2, machine loaded so timings noisy): `get_event_row` p50 13.8 to 4.2 ms, `list_videos` 23.6 to 3.6 ms, ANN query p50 12.4 to 7.6 ms, fragments 104 to 1 after optimize, 0 duplicates on re-ingest (`docs/CHANGELOG.md`, 2026-11-17). Specialist pass speeds: pose 0.06x, COCO 0.12x, PPE 0.14x, forklift 0.12x realtime (`evals/validation/person_pass_timing.json`).

### 3.8 Before / after per pipeline change

Honest status: only some changes can be tied to numbers in files. "After" here means the next number the repo stores; the stored files do not isolate each change, so attribution is inferred from timing.

| change | before (stored) | after (stored) | status |
|---|---|---|---|
| Display padding and minimum clip length in search | clips returned: p50 1.2 s, 61% under 2 s, 19% exactly 0 s; display p50 1.8 s, 58% under 2 s (`search_old.md`, 53 queries) | returned p50 5.0 s, 19% under 2 s, 0% zero; display p50 7.5 s, 0% under 2 s (BASELINE round 2, same 53 queries). P@1 unchanged 0.208; recall 0.245 to 0.226; fragmentation 1.545 to 1.33 | measured, but the round-2 result also contains the union-merge / min-duration changes (below), not separable |
| Union merge of overlapping segments and min duration (search path) | fragmentation 1.545 (`search_old.md`) | fragmentation 1.33 (round 2), 1.08 (round 3, 730 queries) | partly measured; recall fell 0.245 to 0.226 on the same 53 queries; the exact contribution of merge vs min-dur vs padding is **GAP** |
| Stitching (continuation, re-link, specialist grouping) | lake-stats: 45.6% of rows under 2 s, 22.1% exactly 0 s (2,874 rows) | **GAP** (lake-stats not re-run; `scripts/migrate_lake.py --stitch` exists; tests in `tests/lake/test_stitch.py`) | not measured |
| Min-evidence (drop rows with too few hits or too short span) | same lake-stats | **GAP** | not measured |
| Label gating (hide/keep/relabel by CLIP support, `labels.py`) | 48.0% wrong on 200 audited crops | **GAP** (calibration fitted on the same audit crops; no held-out re-audit) | not measured |
| Fight-scenario throttle | **GAP** | **GAP** | no artefact found |
| Fall rule rewrite (pose-based rule, then calibrated gates) | validated record: 16/25 pos, 0/36 neg (optimistic, `evals/validation/6.md`) | on larger sets: 3/0/17 test (round 2), gated 17/3/51 test (`fit_fall.md`), 0/0/60 test (`alerts_fall.md`) | measured; direction is down as the data got larger and independent; which code state produced each file is **GAP** |
| Collision-tag fix | **GAP** | **GAP** | no artefact found |
| MOT15 loader fix (eval harness) | IDF1 about 0, MOTA -76 (empty gt) | IDF1 0.29 to 0.79 (3.3) | measured; this was a bug in the eval, not the tracker |
| LanceDB tuning | see 3.7 | see 3.7 | measured (noisy, loaded machine) |

---

### 3.9 Security-event flags: weapon (27), intrusion (19, 26), dwell (28), abandoned (29)

Harness: `scripts/eval_flags.py extract` (one bounded 2 fps pass per video: yolo11n ByteTrack + weapon specialist, windowed around the labelled interval for positives, first 90 s for negatives; 185 videos, about 153 minutes of video, cached in `evals/results/_cache/flags_obs`), `scripts/eval_flags.py static` (CPU static-object events), `scripts/eval_flags.py report` (offline; event-level IoU >= 0.3 plus any-overlap video hit; parameters fitted on DEV only, TEST reported), `scripts/eval_flags_demo.py` (demo clips through `run_for_video`). Outputs: `evals/results/flags_{weapon,burglary_intrusion,loitering_dwell,abandoned_object}.{md,json}`, `flags_weapon_demo.json`. Negatives: the dataset's own negatives plus 40 normal-sample videos per split (md5-ordered). Windowed positives: recall only counts events inside the window.

Label honesty (read before the numbers): weapon positives are 3 real-CCTV demo clips (coarse windows, 2 dev / 1 test) and 60 UCF-Crime / XD-Violence 'shooting' videos (30 per split), whose labels are EVENT labels on mostly movie/news footage (a visible weapon is not guaranteed): derived. Burglary positives: night demo clips (whole-clip, coarse) and UCF burglary windows (derived, not night). Dwell positives are MOT15/17 intervals derived by a heuristic from ground truth; abandoned positives are 6 whole-clip left-item clips (drop time unlabelled). Whole-clip labels punish short predictions at IoU 0.3, so video-level hit is shown too.

Weapon, TEST (31 pos incl. 1 real demo; 45 neg videos), rule level, no verifier:

| variant | event recall | precision | FA videos /45 | video hit |
|---|---|---|---|---|
| BEFORE strict (3 hits, conf >= .5, >= 1 s) | 0.123 | 0.067 | 27 | 0.516 |
| BEFORE flag_any (single hit >= .6) | 0.053 | 0.013 | 38 | 0.645 |
| AFTER tiered (possible + probable) | 0.123 | 0.053 | 28 | 0.613 |
| AFTER probable tier only (pre person-fallback run) | 0.088 | 0.143 | 13 | 0.226 |
| loose tiers + CLIP flag verifier (thr 0.80, fit on dev: 0 FA videos on dev) | 0.018 | 0.091 | 3 | 0.161 |

Reading: the specialist weapon weights do not separate weapon from non-weapon footage (rule-level false-alarm videos 27-38 of 45; the dev-fit grid over 24 tier settings never got below 16 of 44 dev false-alarm videos). Tiers and voting trade recall for precision but cannot create signal. The CLIP verifier gives 0 false-alarm videos on dev and 3/45 on test (3.5 per hour) but event recall 0.018 (video hit 0.161 incl. coarse labels). Real-CCTV demo clips through the real pipeline (`flags_weapon_demo.json`): weapon_nashville_church_hall_rifle flagged (`possible`, CLIP 0.968), weapon_nashville_lobby_rifle not (CLIP 0.449), weapon_store_counter_handgun_robbery not (0.277); all 9 nonweapon_* clips unflagged (closest: retail_occupancy at 0.786 vs the 0.80 threshold, i.e. a thin margin). Promotion bar: not met (recall << 0.5); stays a flagged-not-validated tier.

Intrusion 19, TEST (14 pos: 6 night-demo + 8 derived UCF; 40 neg), after the CLIP verifier at its calibrated threshold 0.94:

| rule | event recall | precision | FA videos /40 | video hit |
|---|---|---|---|---|
| BEFORE rule_perimeter (any low-light person) | 0.333 | 0.273 | 2 | 0.714 |
| AFTER rule_intrusion (track >= 3 s, >= 3 hits, conf >= .4) | 0.333 | 0.353 | 0 | 0.714 |

Rule-level false-alarm videos fall from 29/40 to 26/40 (the verifier does the real work). Night-demo subset only: event recall 0.125, video hit 0.83, 0 false-alarm videos (AFTER), 2 (BEFORE). Whole-clip labels make event recall look low; the bar's event definition is not met either way, so the earlier `validated` status rests on small, same-clip calibration. Scenario 26 without a zone: BEFORE rule fires in 36/40 negatives at rule level (recall 0.56); AFTER returns nothing by design; a zone-annotated set does not exist, so no recall figure.

Dwell 28, TEST (2 derived MOT positives, 40 normal negatives; positives are labelled by a 10 s heuristic, so the 30 s production rule is mismatched to them): BEFORE rule_loiter 30 s recall 0.00, 3 FA videos; body-height `rule_dwell` 30 s recall 0.055 / video hit 1.0, 17 FA videos (rule level), and 2-6 FA videos after the CLIP verifier at dev-fit/cal thresholds with recall 0-0.04. Dev-fit grid (extent 0.75-2.5 body heights, 10-30 s) never reached 0 FA videos at rule level (best 18/40). Not adopted. Caveat: normal negatives contain movie scenes where people legitimately stand around, so some 'false alarms' are ambiguous.

Abandoned 29, TEST (2 pos, 40 neg): COCO rule (current default) recall 0 with 0 FA, because yolo11n sees 0 bag-class boxes in 6/6 left-item clips; owner-leaves variant of the COCO rule identical; class-agnostic static detector: dev-fit (abandon 10 s, owner > 5 body heights) dev recall 1/4 at 0 FA videos, test 0/2 with 2/40 FA videos (1 after CLIP). The PETS 30 s rule cannot be tested on 30-50 s clips. n_pos 6 < 8 overall; not validated.

Gaps: no real weapon-visible CCTV set beyond 3 clips; third-party gun/knife YOLO weights (HF `cosgun99/gun-knife-yolo11n`, `Tunahan445/Gun_and_Knife_dedection_YOLO8n`, `Subh775/Firearm_Detection_Yolov8n`) were downloaded but NOT evaluated because loading an unvetted pickle checkpoint was refused by the permission layer: needs the user's explicit approval (or a trusted convert); YOLO-World / YOLOE need the `clip` package that is not installed (`pip install git+https://github.com/ultralytics/CLIP.git`) and are not evaluated. These are the most likely route to real weapon recall; the harness takes any weights via MODEL_SPECS in `scenarios/observations.py` plus a re-extract (`eval_flags.py extract --only weapon`).

### 3.10 Road accident / vehicle collision flag (`event_tag = vehicle_collision`)

Added 2026-11-17. Code: `src/vitasense/lake/collision.py` (pure functions over per-track box timelines), called from `data_lake.py` after the frame loop (step 5b). The old rule (overlap sustained >= 4 sampled frames and one vehicle moved > 0.5 widths) is kept as `collision.legacy_flag` and behind `VITASENSE_COLLISION_LEGACY=1`.

**Dataset** `evals/datasets/road_accident.jsonl` (built by `scripts/eval_collision.py build`): positives = `person_vehicle.jsonl` road_accident intervals (UCF RoadAccidents, XD-Violence car crashes; XD intervals are coarse, fragmented movie/web footage); negatives = `normal.jsonl` sample (XD/UCF normal, Avenue), demo `package_delivery_*`, `parking_lot`, `highway_traffic`, plus MEVA/demo traffic and parking clips without an accident. Clips <= 130 s (demo clips always kept), <= 45 per split and class: 90 positive videos (154 GT intervals), 87 negative videos; dev 87 videos, test 90. Split = existing md5 rule.

**Method** (`scripts/eval_collision.py eval`): yolo11n + ByteTrack at 6 fps (cached in `_cache/collision_tracks`), rules replayed from cache. Event-level, temporal IoU >= 0.3, greedy 1:1. Operating point fit on dev only (max lenient recall subject to <= 10 FA/h and <= 10% false-alarm negative videos on dev); test reported once. CIs are a video-level bootstrap (1000). "lenient" = prediction midpoint within a GT interval +- 2 s. Full table: `evals/results/collision_eval.md` / `.json`.

| rule | split | TP | FP | FN | precision (CI) | recall (CI) | FA videos | FA/h | lenient P / R |
|---|---|---|---|---|---|---|---|---|---|
| old (overlap + moved) | test | 24 | 247 | 130 | 0.089 (0.05-0.13) | 0.156 (0.10-0.21) | 15/45 | 168.7 | 0.269 / 0.378 |
| new, shipped defaults | test | 3 | 4 | 151 | 0.429 (0.00-0.80) | 0.019 (0.00-0.04) | 1/45 | 2.7 | 0.429 / 0.019 |
| new, dev-fitted (v_move 0.35) | test | 5 | 7 | 149 | 0.417 (0.08-0.67) | 0.032 (0.01-0.06) | 1/45 | 4.8 | 0.583 / 0.045 |
| old | dev | 22 | 192 | 129 | 0.103 | 0.146 | 11/42 | 130.1 | 0.336 / 0.371 |
| new, shipped defaults | dev | 4 | 8 | 147 | 0.333 | 0.026 | 2/42 | 5.4 | 0.583 / 0.046 |

Test by source (new, shipped): UCF RoadAccidents 0 TP (9 positive videos); XD 3 TP (36 videos). Old rule on UCF: 2 TP, 125 FP.
Ablations (test, dev-fitted parameters): dropping the approach test, the edge/tiny filter or the ego-motion guard changes FA/h to 9.6, 9.6 and 4.8 (vs 4.8) and recall by at most 1 event; the stall cue shows no measurable effect. The sample is too small to separate them.

**Honest reading.** The new rule cuts false alarms about 60x (168.7 to 2.7 per hour; 15 to 1 negative videos flagged) and precision rises from 0.09 to about 0.4, but recall falls from 0.16 to about 0.02-0.03 (confidence intervals wide: 45 positive videos, 3-5 TPs). It is a high-precision, low-recall flag. Recall is limited by the detector/tracker at 6 fps on low-resolution CCTV and edited movie clips (tracks born at contact, ID loss after impact, cuts and camera shake), not only by the rule: 209 contact runs fall inside GT intervals but about 3/4 fail the pre-contact motion or post-contact anomaly check.
**Demo clips:** with the shipped defaults none of the demo clips (`demo_dataset/*`, `demo_sources/nonweapon_*`, `parking_lot_wide`, `highway_traffic`, `road_intersection_thailand`) is flagged (old rule: 34 flags on `road_intersection_thailand_fixed.mp4`, 5 on `parking_lot_wide`). `strong_decel=0.6` was set after seeing 3 stop-and-go flags on the intersection clip (it also lowers dev false alarms), so demo safety is partly tuned on those clips.
**Not validated:** the optional CLIP crop check is a hook (`crop_check` callable), not wired and not evaluated; the lake path (data_lake tracklets, motion-gate carried boxes, chunked streaming) was not re-run end to end, only the pure module on yolo11n/ByteTrack 6 fps tracks; XD labels are coarse.

### 3.11 Fall and fight flagging redesign (rules_fall.py, rules_fight.py, lake/fight.py)

**Reconciling `fit_fall.md` and `alerts_fall.md`.** `fit_fall.md` (recall 0.25-0.28) is the credible one; `alerts_fall.md` (recall 0.00) was a harness artefact: `merge_alerts()` -> `alerts._suppressed()` drops every alert of a scenario that is not enabled, and the eval runs scenarios that are not enabled, so every verified `yes` vanished (reproduced on `Subject_4_Fall_11`: rule candidate present, `run_for_video` returned 0 alerts / 0 rejected). `eval_pipeline.run_video_candidates` now disables `_suppressed` for validation runs. The `n_pos` 60 versus 95 difference is `--cap 60`. This closes the GAP noted in 3.1 for the fall rows.

**Fall (6), multi-cue rule v2** (literature: pose height ratio / torso angle / head-hip velocity / lying persistence are fused; a static "person is lying" is not a fall). Dev/test, source-stratified cap 60, <= 150 s, IoU >= 0.3, calibration on dev only:

| stage | split | n_pos / n_neg | recall | precision | false-alarm videos |
|---|---|---|---|---|---|
| rule v2 only | dev / test | 60 / 52, 60 / 55 | 0.483 / 0.400 | 0.630 / 0.615 | 11 / 7 |
| rule v2 + verifier | dev / test | 60 / 52, 60 / 55 | 0.300 / 0.250 | 1.000 / 0.833 | 0 / 2 |
| rule v1 only (previous), cached-obs subset | dev / test | 55 / 55, 55 / 57 | 0.364 / 0.345 | 0.606 / 0.679 | 7 / 4 |
| rule v2 only, same subset | dev / test | 55 / 55, 55 / 57 | 0.564 / 0.418 | 0.721 / 0.622 | 8 / 6 |

Not promoted (bar: recall >= 0.5 and 0 false-alarm videos on test). Details and per-source numbers: `evals/validation/6.md`. Offline rule-only scorer with bootstrap CIs over videos: `scripts/eval_rules.py --scenario fall --cap 60 --impl v2` (cached observations, no model).

**Fight (30), pose + motion-energy cue** (CLIP pair-crop is only a second stage). Dataset `evals/datasets/fight.jsonl` (XD-Violence fighting/abuse, UCF fighting/assault/abuse; robbery excluded), <= 60 s:

| stage | split | n_pos / n_neg | recall | precision | false-alarm videos |
|---|---|---|---|---|---|
| old proxy (`rule_count`) only | dev / test | 32 / 60, 28 / 60 | 0.195 / 0.095 | 0.100 / 0.060 | 22 / 15 |
| new rule only | dev / test | 32 / 60, 28 / 60 | 0.268 / 0.167 | 0.268 / 0.226 | 9 / 8 |
| new rule + verifier | dev / test | 25 / 21, 26 / 24 | 0.276 / 0.086 | 0.727 / 0.600 | 0 / 0 |

Not promoted. Honest limits: movie/YouTube footage, coarse labels, the motion cue fires on camera shake and partly reflects dataset bias, pose cues alone have video-level AUC ~0.6. Details: `evals/validation/30.md`. Reproduce: `scripts/eval_pipeline.py alerts --scenario fight --raw --refresh --cap 60 --max-duration 60` then `scripts/eval_fit.py --scenario fight --cap 60 --max-duration 60`; rule-only: `scripts/eval_rules.py --scenario fight --cap 60 --max-duration 60 [--impl legacy]`.

### 3.9 Fire, smoke and explosion flagging (round 2, 2026-11-17)

Scope: scenarios 11, 45 (fire/smoke) and 38 (explosion). Full tables: `evals/results/fire_cues_fit.md` (cue study, 358 videos), `evals/results/fit_fire.md` / `fit_explosion.md` (real pipeline), `evals/results/fire_demo.md` and `fire_demo_pipeline.md` (22 demo clips), per-scenario records `evals/validation/11.md`, `38.md`, `45.md`. Event-level IoU >= 0.3, dev-fit / test-report, 95% bootstrap CI over positive videos; coarse (whole-clip) and non-coarse positives are reported separately. Negatives: `normal.jsonl` capped at 100 per split (first 300 s of each video, none dropped) + 5 Bilkent hard negatives.

Method (research basis: colour + flicker + motion cues, temporal persistence, flame-vs-lamp / static-colour rejection from the classical video fire detection literature; YOLO fire/smoke detectors trained on D-Fire-style data): `detectors/fire_cues.py` computes per-sample orange/yellow mask, red-lamp ratio, mask flicker, smoke motion, global brightness jump and grey correlation (hard-cut detector) in a 160 px decode at 4 fps; events need hits persisting inside one shot, two detectors agreeing, and no lamp signature.

Fire (test split; recall in brackets is the 95% CI):

| rule | recall | precision | false-alarm videos | FA / hour |
|---|---|---|---|---|
| BEFORE: firedetect-11s conf >= 0.4, >= 3 hits | 0.65 (0.39-0.88); coarse 0.92, non-coarse 0.00 | 0.44 | 47 / 101 | 29.5 |
| BEFORE with fire_smoke_yolov8n | 0.59 (0.31-0.82) | 0.39 | 32 / 101 | 23.6 |
| AFTER cue redesign (dev-fit) | 0.35 (0.12-0.56); coarse 0.50, non-coarse 0.00 | 0.67 | 0 / 101 | 0.0 |
| AFTER in the real pipeline (+ CLIP 0.716, >= 11.9 s, red gate) | 0.59 (16 pos / 90 neg); coarse 0.83, non-coarse 0/5 events | 0.83 | 0 / 90 | 0.67 |

Demo clips: the old rule raises false fire events on 5 of 21 non-fire clips including 5 events on the road-intersection clip (car lights); the redesign raises none. The only real fire (locker room) is found by the cue redesign (97-285 s) but not by the CLIP stage (margin 0.44-0.57 below 0.716).

Explosion: pipeline test recall 0.07 (1 false-alarm video); flash-only 0.25 recall with 32/101 false-alarm videos; cue redesign at 0 FA recalls 0.01. Not usable; an open, labelled CCTV explosion set is the missing piece (XD-Violence/UCF clips are mostly movie footage).

Open weights check: both specialist models are already on disk and fit 8 GB easily (`weights/firedetect-11s.pt` 19 MB trained on a Roboflow fire set, `weights/fire_smoke_yolov8n.pt` 6 MB trained on D-Fire); neither alone is good enough (47% and 32% false-alarm videos), but their agreement is the strongest single suppressor. No new weights were downloaded. Licences were not checked (not a constraint).

Honest limits: positives are mostly coarse whole-clip labels (Bilkent) and 9 low-resolution UCF Arson clips; negatives are mostly movie/UCF normal footage (hard cuts dominate the false alarms, lamps are rare), only 5 CCTV hard negatives; the thresholds were fit on DEV positives numbering 13 (fire) so CIs are wide; the standalone cue study uses 2 fps detector samples while the pipeline uses its own sampling, so the two tables are not interchangeable. No kitchen, construction or night-time brake-light-heavy footage beyond the demo road clip was available.

Needed outside this task (`lake/data_lake.py` ingest, not edited): the lake's `fire`/`smoke` tracklet labels (fire 90% wrong, 7 of 9 wrong labels were brake lights) come from single detector hits. Suggested change: before writing a `fire`/`smoke` tracklet, require hysteresis of >= 10 s of hits inside one shot (reset on `fire_cues.shot_ids` hard cuts) and drop it when `fire_cues.window_features(video, t0, t1)["cue_red_ratio"] > 0.5`; optionally require the second detector (`verifier._second_fire_conf`). Reproduce: `scripts/heavy.sh .venv/bin/python scripts/eval_fire.py extract`, then `scripts/eval_fire.py fit`, `scripts/eval_fire.py demo`, `scripts/eval_fire_demo.py --ids 11 38`.

### 3.13 Fire / smoke: independent held-out check on FIRESENSE (2026-11-18)

Detectors are the standard public D-Fire-trained YOLO weights (`weights/firedetect-11s.pt` YOLO11s, `weights/fire_smoke_yolov8n.pt` D-Fire
YOLOv8n, Hugging Face rabahdev/fire-smoke-yolov8n lineage); the pipeline is unchanged from section 3.9 (>= 3 hits, persistence >= 11.9 s,
red-lamp gate, CLIP verifier 0.716, all fit on DEV of `fire.jsonl`). New evidence: FIRESENSE (Zenodo 836749, CC BY 4.0), 49 real
surveillance-style videos fetched after the pipeline was frozen (`evals/datasets/fire_firesense.jsonl`, all `test`):

| set | n_pos / n_neg | TP / FP / FN | precision | recall | false-alarm videos |
|---|---|---|---|---|---|
| FIRESENSE flame | 11 / 16 | 8 / 0 / 3 | 1.00 | 0.73 | 0 |
| FIRESENSE smoke | 13 / 9 | 9 / 0 / 4 | 1.00 | 0.69 | 0 |
| **FIRESENSE all** | **24 / 25** | 17 / 0 / 7 | **1.00** | **0.71** | **0** |
| fire.jsonl test (section 3.9) | 16 / 90 | 10 / 2 / 7 | 0.83 | 0.59 | 0 |

The registry bar (>= 5 pos, >= 8 neg, 0 false-alarm videos, recall >= 0.5) is met on both held-out sets, so scenario 11 is promoted to
`validated`. Caveats: labels are video-level; fine-labelled low-resolution UCF Arson events are still missed (0/5); the real locker-room
demo fire scores below the CLIP threshold; no kitchen footage. Reproduce: `scripts/eval_pipeline.py alerts --scenario fire --dataset
fire_firesense --no-normal --split test`.

### 3.14 Low-resolution clips out of scope; hi-res fire re-check; fall state machine (2026-11-18)

Decision: footage under 300 px tall (UCF-Crime, FIRESENSE flame, UR Fall, ...) is not a target and is dropped by `eval_pipeline.load_dataset`
(`VITASENSE_EVAL_MIN_HEIGHT`, 0 = keep all). Consequences: fire positives drop to FIRESENSE smoke >= 300 px (5/5 detected) plus the new hi-res set
`fire_hires.jsonl` (9 whole-clip 1080p smoke clips: 6/9 alerted, 0 false-alarm videos in 23 negatives, `evals/results/alerts_fire_hires__s11.md`).
**No hi-res flame video is available, so flame is unvalidated; scenario 11 is validated for smoke** (`evals/validation/11.md`). Fall (hi-res only, 170 pos /
181 neg): precision 0.81, recall 0.65, 16 false-alarm videos; the optional upright -> drop -> lying-still state machine (`rules_fall_ml.event_state`,
`scripts/fall_sm.py`, `evals/results/fall_sm.md`) cuts false-alarm videos by ~40% (sensitive point 41 -> 23) for ~15 points of recall.

### 3.12 Fall v3: learned pose-sequence classifier (`rules_fall_ml.py`, `scripts/eval_fall_ml.py`)

**Method.** State-of-the-art lightweight fall detection is skeleton-sequence classification (keypoint sequences into a temporal
model: ST-GCN / LSTM / 1D-CNN / boosted trees on engineered dynamics). Within the M1-8 GB, no-VLM constraints we use the cached
yolov8n-pose + COCO person tracks (6 fps, no extra model) and classify every 0.5 s window [t-1 s, t+2 s] of every person track with
a ~48 KB gradient-boosted-tree model (`scenarios/fall_model.json`, numpy inference, no sklearn at runtime). 35 scale-free features
(box height / aspect / torso angle / head-to-hip height at window start vs end, downward speed and acceleration of the box top and
centre, post-impact stillness, lying fraction, still-down 1.5-4 s later, bed/sofa overlap, scene-cut flag, clipped-box fraction,
upright history), decoded into events with hysteresis (open at p >= hi, keep while >= 0.7 hi, merge <= 1 s, pad). **Clip-position
features** (time since track start / to track end, clip-end flag) were tried: dev OOF P 0.84 / R 0.69 with them vs P 0.82 / R 0.63
without; they let the model learn dataset trimming conventions, so the shipped model is trained **without** them.
**Training / protocol.** Fit on the DEV split only (all of `fall.jsonl` dev + the cached normal-footage negatives: 480 videos, 19.5k
windows, 1.2k positive windows; window positive = centre within the labelled fall interval +-0.25 s). Threshold `hi` and decode `pad`
chosen by grouped (by video) 5-fold out-of-fold F0.5 on dev; TEST never used for a choice. Event-level (IoU >= 0.3), 95% bootstrap
CIs over videos. Reproduce: `scripts/eval_fall_ml.py extract|train|eval|verify|verify_report` (extract needs `scripts/heavy.sh`).

Held-out TEST (199 positive / 237 negative videos: CAUCAFall, GMDCSA24, OmniFall OF-Syn, UR Fall, demo clips; negatives also UCF-Crime
Normal, XD-Violence, CUHK Avenue that already had cached observations; videos <= 150 s). The two ML rows are the SAME model at two
operating points:

| impl | TP / FP / FN | precision | recall | false-alarm videos | FA / hour |
|---|---|---|---|---|---|
| rule_fall_v2 (hand-set, previous default) | 78 / 37 / 122 | 0.678 (0.58-0.78) | 0.390 (0.32-0.46) | 26 / 237 | 22.9 |
| ML, box features only (no keypoints) | 108 / 27 / 92 | 0.800 | 0.540 | 18 / 237 | 16.7 |
| **ML precise (hi 0.8, shipped, dev-chosen)** | 128 / 30 / 72 | **0.810 (0.75-0.87)** | **0.640 (0.58-0.71)** | **18 / 237 (7.6%)** | 18.6 |
| ML sensitive (hi 0.5, demo point; informational) | 145 / 79 / 55 | 0.647 | 0.725 | 43 / 237 | 49.0 |

By source (precise, positives hit / negative FA videos): GMDCSA24 27/31, 3/41; OmniFall OF-Syn 79/119, 12/70; UR Fall 11/29, 0/17;
CAUCAFall 8/17, 0/32; UCF-Crime Normal 0/33 FA; XD-Violence 3/28 FA; CUHK Avenue 0/11 FA (v2: UCF 5/33, XD 7/28, CAUCAFall 3/32).
Pose keypoints add ~10 points of recall (0.54 -> 0.64) at the same false-alarm count. Operating curve on test (informational):
hi 0.9 -> P 0.86 / R 0.45 / 7 FA videos; hi 0.95 -> P 0.89 / R 0.20 / 2 FA videos; 0 FA videos only at R ~0.03.
**CLIP verifier as stage 2** (scenario-6 prompts, threshold fit on dev candidates): no threshold beat "no verifier" on dev F0.5, so the
shipped scenario-6 verifier is the model score itself (`verifier_cal.json`: specialist mode, threshold = model `hi`).
**Promotion: NOT met.** Bar = 0 false-alarm videos with recall >= 0.5; the model has 18 false-alarm videos at R 0.64 (hard negatives:
sit-down / kneel / pick-up / lie-down clips, mostly OmniFall synthetic). Scenario 6 stays `needs_revalidation`; it is surfaced for the
demo only as a labelled candidate (`scenarios/fall_events.py`, source pack `fall_care`) at the sensitive operating point.
Demo clip (`eval_data/fall_demo`, 75 s, five GMDCSA24 ADL clips + four falls, all TEST-split videos of one subject): sensitive point
finds 4/4 falls and 1 false alarm (a bend-to-the-floor); the precise point finds 1/4.
**Limits.** The split is video-level, not subject-level (the same people appear in dev and test), so test recall is optimistic for
unseen people; OmniFall OF-Syn is synthetic; ground-truth intervals are coarse (UR Fall clips are 2 s cut-outs); no real elderly
falls or occluded/ceiling-camera footage; CAUCAFall recall is only 8/17.

**Update 2026-11-18 (keypoint geometry + bend gate, retrained on dev only).** Eight keypoint-geometry features were added (hips vs ankles
height in body heights, hip drop, shoulder-hip vertical gap, torso angular rate, standing-to-collapsed descent time, nose drop, ankle
confidence) because bending down, crouching and push-ups were the recurring real-footage false alarms (GMDCSA24 push-up ADL clips, the
demo's bend-to-the-floor): on the floor the hips sit at ankle level, bent over they stay well above it. A physical prior stored in
`fall_model.json` (`gate`: hip_rel_end > 0.3 and hn_end > 0.62 -> p = 0) removes those windows. The gate constants were chosen from the
dev out-of-fold sweep (flat: dev OOF false-alarm videos 15 -> 13, recall -0.02) and the 0.62 value was picked with the demo's bending false
alarm in view (the demo is test-split footage), so treat the demo as a sanity check, not as evidence. Held-out TEST, same protocol:

| impl (test) | TP / FP / FN | precision | recall | false-alarm videos |
|---|---|---|---|---|
| previous shipped model (35 features) | 128 / 30 / 72 | 0.810 | 0.640 | 18 / 237 |
| **v3.1 (43 features + bend gate), hi 0.8** | 126 / 29 / 74 | **0.813 (0.75-0.87)** | **0.630 (0.56-0.70)** | **16 / 237 (6.8%)** |

By source (positives hit / negative FA videos): GMDCSA24 27/31, 1/41; CAUCAFall 10/17, 1/32; UR Fall 15/29, 0/17; OmniFall OF-Syn 72/119,
12/70; UCF-Crime 0/33; CUHK Avenue 0/11; XD-Violence 2/28. **Reading the failure honestly:** 12 of the 16 false-alarm videos are OmniFall
synthetic 5 s clips labelled lie_down / sit_down / other, where a person is on the floor from frame 0 and nothing in the clip
separates "lay down" from "has fallen" (the positive class "fallen" is the same pose); on real footage (CAUCAFall, GMDCSA24, UR Fall,
UCF-Crime, Avenue, XD-Violence, demo) the shipped point has 4 false-alarm videos in 167 negatives (2.4%) and finds 54 of 80 falls (0.68).
Scenario 6 stays `needs_revalidation` because the registry bar is 0 false-alarm videos on the whole negative set.
Demo: `fall_demo_home_single.mp4` (one fall among ADL) -> exactly 1 event at every threshold 0.3-0.8; `fall_demo_home.mp4` (the same
actor falling four times in four stitched clips) -> 3 events at the sensitive point 0.5, 0 false alarms; the fourth fall (a fall toward the
camera that leaves no keypoints) peaks at 0.48 and is missed.
**Literature check.** The same recipe is what edge deployments publish: YOLOv8-pose + TCN/transformer encoder, Le2i 97.0% at 19 fps on a
Jetson Orin NX (Pervasive and Mobile Computing 2025); YOLOv8n-pose on a Jetson Nano; YOLOv8-pose + SVM/LSTM on Raspberry Pi; OmniFall
(arXiv 2505.19889) is the cross-dataset benchmark. Those numbers are clip-level accuracy on small staged sets (Le2i, UR Fall) and are not
comparable with our event-level, cross-dataset test with 237 negative videos.


### 3.14 Fight (30), aggression (53), vandalism (54): learned pose-interaction model (`rules_violence.py`, `rules_vandal.py`, `scripts/eval_violence.py`)

**Method.** Skeleton-interaction violence detection (DIFEM key-point interaction + Random Forest; pose + change detection; YOLO11-pose relative-angle forests) fits an NVR: the yolo-pose + COCO tracks
already exist, no RGB network. 28 scale-free features per 2 s window (close-contact pairs, hip-relative wrist/ankle speed, arm extension, raised arms, limbs inside another person's box, approach speed, one-sided
vs mutual activity, global motion vs the clip baseline) -> gradient-boosted trees (`violence_model.json`, fit on dev only, numpy inference). Fight and aggression are two operating points of one model; vandalism is a cue-based proxy (person dwelling at a parked object with a limb inside it and strong limb activity).
**Data.** `load_dataset()` drops frames < 300 px high (owner decision): all UCF-Crime clips (incl. the 16 vandalism clips) are out; fight = hi-res XD-Violence positives (dev 36 / test 20) vs hi-res normal negatives (48 / 62).
**Result (held-out test).** Fight: P 0.39 / R 0.31 / 2 of 62 false-alarm videos (old motion-burst rule P 0.07 / R 0.23 / 29 of 62); aggression: P 0.29 / R 0.41 / 5 of 62; the CLIP verifier adds nothing measurable; vandalism: recall unmeasured (one hi-res own clip, detected), 2/48 dev and 1/62 test false-alarm videos.
**None clears the promotion bar** (recall >= 0.5 and 0 false-alarm videos); all three stay candidates. Details: [30](../evals/validation/30.md), [53](../evals/validation/53.md), [54](../evals/validation/54.md); tables `evals/results/violence_fight_hires.md`, `violence_verifier.md`, `violence_vandal_default.md`.

## 4. What the numbers say

### 4.1 Promotion bar status per scenario

Bar: at least 5 positive and 8 negative videos, 0 false-alarm videos, recall >= 0.5, on test with threshold fitted on dev.

| scenario | status in `enabled.json` (per CHANGELOG) | best honest evidence | bar met on held-out data? |
|---|---|---|---|
| fall (6) | validated | staged set 16/25 (optimistic); larger sets recall 0.00 to 0.28 | **No** (recall 0.25 at best, `fit_fall.md`) |
| night intrusion (19) | validated | 5/6 pos, 0/31 neg on 37 clips, same-clip calibration | not evaluated on a held-out set; no night_intrusion dataset file exists |
| fire (11) | not promoted | round 2: pipeline test recall 0.59, 0/90 FA videos, but non-coarse 0/5 events (section 3.9); round 1 was recall 0 on n_pos 1 | Numeric bar met on coarse labels only; withheld |
| explosion (38) | not validated | round 2: pipeline test recall 0.07 with 1 FA video; cue redesign 0.01 at 0 FA (section 3.9) | No |
| weapon (27) | hidden candidate | round 1: 1 test positive, recall 0 | No; also no real weapon positive frames on disk (7.4) |
| burglary_intrusion (26) | not validated | recall 0 on 9 pos / 4 neg | No |
| robbery_assault, person_vehicle, crowd_count, loitering_dwell, abandoned_object | no alert eval run | **GAP** | not evaluated |
| cry_glass_audio (9, 37) | candidates | ESC-50 audio tagger: cry 0.97 / 0.75, glass 0.79 / 0.375 | No (glass recall below 0.5) |

For the fire, explosion, weapon and burglary rows the stored runs pre-date the larger datasets; with only the small test pools the "No" is firm on recall, but the numbers should be refreshed before drawing conclusions about the full sets.

### 4.2 Known weaknesses

* **Label wrong rate 48%.** Mostly specialist and COCO long-tail labels: fire (90% wrong, car brake lights), weapon, gloves, smoke (100% wrong in the sample), person 55% wrong (backgrounds and cars), and 23.5% of crops contain no recognisable object at all. Cars are the one reliable class (13% wrong). Anything that searches or alerts on fire, weapon, gloves or smoke inherits this noise.
* **Fall recall.** On the independent full fall sets recall is 0.00 to 0.28. Most real and synthetic falls produce no rule candidate (median best verifier score 0), so the verifier is not the limiting stage; the rule is. Zero false-alarm videos is achievable only by also accepting that recall.
* **Specialist labels** (fire, smoke, weapon, gloves, helmet): short fragments (fire and weapon median 0.0 s, 75-79% under 2 s), small boxes, and wrong labels compound. Weapon has no valid real positive for verifier evaluation.
* **Tracking ID switches.** IDF1 0.29 (ADL-Rundle-8, 135 switches) to 0.79 (TUD-Stadtmitte); crowded or moving-camera MOT17 sequences are weakest (MOT17-02 IDF1 0.304, 31 switches). Fragmented tracks feed the short-row problem in lake-stats (rows with track id 20000 and above: 75% under 2 s).
* **Search precision.** Headline P@1 0.150, P@10 0.139, recall 0.220 on 254 natural-language and template queries; natural-language UCA queries alone P@1 0.122. Works on simple template queries (0.889 on 9). Searching for events that are not lake classes (fall, "explosion") does not work by construction (P@1 0.002 on 446 fall queries).
* **Latency and memory are fine**: search p50 about 16 ms, p95 about 79 ms, peak RSS about 1.8 GB.

### 4.3 What passes

* Search latency, and search for common objects (person, car) by simple template queries.
* The model choices (ViT-B-32 openai, yolo11s) are supported by the benchmark, with caveats (7.4).
* Tracking is acceptable on static, moderately crowded scenes (PETS09-S2L1 IDF1 0.736, MOTA 0.803; TUD-Stadtmitte 0.791).
* Car labels (about 87% correct in the audit sample).
* Fall alerts keep false alarms at zero on the dev-fitted operating points, at the cost of recall.

---

## 5. Eval limitations

* **Coarse labels.** Large shares of positives are whole-clip or approximate intervals (section 1.2); several datasets are entirely coarse (abandoned_object 6 of 6, loitering_dwell 5 of 5). Recall and precision are indicative only for those.
* **XD-Violence is not CCTV.** 300 negatives and about 450 positives are movies and YouTube footage; domain shift to real surveillance footage is likely large. The fall set is 52% synthetic (OF-Syn).
* **Single labeller for the crop audit**, and the labeller is the model, not a human; one pass; low-resolution crops; borderline cases (taillights, partial persons) labelled by the visible object. Treat the 48% as indicative (the true figure could be a few points either way, and the 29% figure excluding no-object crops is the more optimistic reading).
* **Tuning overlap.** The earlier validation records (`evals/validation/*.md`) calibrate and score on the same clips. The label-gating calibration was fitted on the crops used in the audit. Dev-fitted thresholds with tiny dev negative pools (explosion 1, fire 1, burglary 1 dev negatives) do not generalise (false alarms on test). The search headline groups and `target` classifier are keyword-based and were designed after seeing the all-query result.
* **Small dev and test pools** for fire (1 negative on test), explosion and burglary (no explicit negatives, rely on `normal`), weapon (5 test negatives); the bar of 8 negatives is met only through `normal.jsonl`, whose scene types differ from the positives.
* **Tracking** uses 15 to 795 frames per sequence at about 5 fps, a single run, MOT pedestrians only (not vehicles, not CCTV at lake resolution).
* **Benchmarks** (7.4 of MODEL_SELECTION): noisy crop truth, 18 queries for retrieval, 12 fire positives, no valid weapon set, YOLO references from the same family as two candidates, single machine, fp32 only.
* **Stale results.** Alert result files for fire/weapon/explosion/burglary pre-date the dataset expansion; `fit_fall` and `alerts_fall` disagree on n and recall; neither the code state nor the dataset subset used for each is recorded.
* **No repeated runs**, so no run-to-run variance.

---

## 6. Gaps (what is missing and what to run)

1. Re-run alerts on full datasets for fire, explosion, weapon, burglary_intrusion, and add alert evals for robbery_assault, person_vehicle, abandoned_object, loitering_dwell, crowd_count (no result files exist). Commands in 2.1.
2. Reconcile the three fall results (`alerts_fall`, `fit_fall`, BASELINE round 2) by re-running both commands on one code state and one dataset subset; record the git commit alongside results.
3. Re-run `lake-stats` after stitching and min-evidence (3.4) to get the "after"; or run `scripts/migrate_lake.py --stitch` on a copy of the lake and then `lake-stats`.
4. Re-audit labels on a fresh random crop sample with a human labeller after label gating (3.5).
5. Motion-gate A/B: run `scripts/bench_ingest.py` on the same video with `VITASENSE_MOTION_GATE=0` and `=1`, and compare tracklets / recall on the search or alert evals. Nothing stored today.
6. Ingest benchmark after the stitching, gate and label changes (`scripts/bench_ingest.py`); store the JSON with `--out`.
7. Fight throttle and collision-tag fix: no artefact; define a metric (for example robbery_assault alerts on XD fighting clips and false alarms per hour on `normal`) and run it before and after.
8. Hand annotation for PPE, forklift, pet, night intrusion and real weapon footage (`evals/datasets/manual_todo.md`); human review of the `needs_review` intervals.
9. Weapon: add a few real weapon frames before relying on zero-shot CLIP for it (MODEL_SELECTION 7.4).
10. Retest CLIP and tracker choices later with SigLIP2, Core ML / ANE and fp16 (not tested) and with real GT on MOT15 for the detector comparison.

Security-flag evals (3.9): `evals/results/flags_*.md`.

Source index: `evals/results/BASELINE.md`, `evals/results/{alerts_*,fit_fall,lake_stats,search,search_old,tracking}.{md,json}`, `evals/datasets/{README,MANIFEST,manual_todo}.md` and the `.jsonl` files, `evals/validation/*.md`, `docs/MODEL_SELECTION.md` section 7, `scripts/eval_pipeline.py`, `scripts/eval_fit.py`, `docs/CHANGELOG.md`, `docs/ARCHITECTURE.md`.
