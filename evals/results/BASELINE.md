# Baseline (current pipeline, branch vitasense/local-first-overhaul)

Round 1 (2026-11-17, partial data) is below; **Round 2 (2026-11-17, full datasets) at the end supersedes the fall alerts and search numbers.** Fire/weapon/explosion/burglary alerts and lake-stats are unchanged (same dataset files).

Dataset state at the time: evals/datasets/*.jsonl still being filled by the Dataset Agent (counts are small; UCA queries exist only for `explosion`, 4 UCF clips / 14 queries). All numbers are event-level (temporal IoU >= 0.3), dev/test split as in the dataset files, threshold fit on dev only (lowest score with 0 false-alarm negative videos on dev). `normal.jsonl` negatives are added to every scenario's negative pool. Many labels are `coarse`/`needs_review` (whole-clip intervals), so recall/precision are indicative only. Re-run to refresh.

## Commands
```
PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py lake-stats --db demo_lancedb
for s in fall fire weapon explosion burglary_intrusion; do PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py alerts --scenario $s --split dev,test; done
PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py search --split dev,test
```
(alerts/search under `/private/tmp/claude-501/heavy.lock`; isolated dbs and caches in evals/results/_cache.) Scenario name -> id: fall 6, fire 11, weapon 27, explosion 38, burglary_intrusion 26 (ALIASES in the script).

## Lake stats (demo_lancedb, read-only copy; reproduces the earlier investigation)
2,874 rows: median 2.6 s, share < 2 s 45.6%, exactly 0 s 22.1%.

| track-id range | n | median s | share <2 s | share 0 s |
|---|---|---|---|---|
| 0-10 | 393 | 19.8 | 0.059 | 0.018 |
| 10-100 | 412 | 16.4 | 0.177 | 0.056 |
| 100-1000 | 806 | 2.2 | 0.459 | 0.102 |
| 1000-20000 | 541 | 1.4 | 0.556 | 0.137 |
| >=20000 | 722 | 0.0 | 0.753 | 0.622 |

Classes (n, median s, share <2 s): car 975 (3.8, .39), person 537 (1.8, .52), truck 173, fire 151 (0.0, .75; 76% small boxes), chair 149, smoke 143 (1.8, .53), weapon 138 (0.0, .79), gloves 74 (.66), cell phone 32 (.75; 75% small boxes), helmet 19 (.95). Small-box (normalised area < 0.005) rows are dominated by car 336, fire 115, person 114, weapon 60. Full tables: lake_stats.md.

## Alerts (test split unless noted; "cur" = pipeline's own verdict, "fit" = dev-fitted threshold)
| scenario | thr (dev fit) | test n_pos/n_neg | op | TP/FP/FN | precision | recall | FA videos | FA/h | verdict |
|---|---|---|---|---|---|---|---|---|---|
| fall (6) | 0.783 | 3 / 5 | cur = fit | 2/0/1 | 1.00 | 0.67 | 0 | 0 | not yet (n_pos 3<5, n_neg 5<8) |
| fire (11) | 0.312 | 1 / 4 | cur | 0/0/2 | 0 | 0 | 0 | 0 | not yet |
| fire (11) | | | fit | 0/8/2 | 0 | 0 | 1 | 86.9 | not yet (dev: 2/5/3, recall .40 at the fit) |
| weapon (27) | 0.733 | 1 / 9 | cur = fit | 0/0/1 | 0 | 0 | 0 | 0 | not yet (n_pos 1, recall 0) |
| explosion (38) | 0.364 | 5 / 4 | cur | 0/0/5 | 0 | 0 | 0 | 0 | not yet |
| explosion (38) | | | fit | 0/10/5 | 0 | 0 | 1 | 49.5 | not yet |
| burglary_intrusion (26) | none (no scored dev negatives) | 9 / 4 | cur | 0/0/13 | 0 | 0 | 0 | 0 | not yet (recall 0, n_neg 4<8) |

Fall dev: 2 pos / 2 neg, recall 0.5, 0 FA. Verifier best-score per video distributions are in alerts_<scenario>.md/json. Takeaway: only fall has non-zero recall with zero false alarms; fire/explosion/weapon/burglary candidates are rejected by the verifier at the current calibration, and lowering the threshold on dev (tiny dev negative pool) does not generalise (false alarms on test).

## Search (explosion UCA queries only; 14 queries, k=10, min_relevance 50, per-video search)
| metric | value |
|---|---|
| precision@1 / @5 / @10 | 0.357 / 0.275 / 0.268 |
| event recall | 0.500 |
| fragmentation (segments per hit event) mean / median | 1.43 / 1.0 |
| returned clip duration p10/p25/p50/p75/p90 (s) | 0.0 / 0.2 / 1.2 / 3.9 / 18.0 |
| share of clips < 2 s / exactly 0 s (n=27) | 0.593 / 0.185 |
| latency p50 / p95 (ms) | 54 / 150 |
| peak RSS (MB) | 1791 |

Full per-query table: search.md. Wrong-label audit and tracking (IDF1/IDsw) not run: no crop-audit list or MOT `bboxes` in the datasets yet (`tracking` exits cleanly with a note; `metrics.wrong_label_rate` is ready).

---
# Round 2: full datasets (2026-11-17)
Data: fall 77 videos (UR Fall ADL negatives + falls, GMDCSA24), MEVA 5, MOT17 3 with bboxes; other files as in round 1.

## Commands
```
for s in fall fire weapon explosion burglary_intrusion; do PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py alerts --scenario $s --split dev,test; done
PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py search --split dev,test     # NL queries from the files + templates in evals/datasets/queries_templates.py
PYTHONPATH=src .venv/bin/python scripts/eval_pipeline.py tracking                    # MOT17 pedestrians (class 1), ByteTrack, yolo11s, 5 fps, first 600 source frames
```
Crop audit: 200 random rows from demo_lancedb (seed 0), contact sheets viewed and labelled by the model (single pass, not human-verified; sheets with indices only, predicted label hidden while labelling) -> `evals/datasets/crop_labels.jsonl`; computed with `metrics.wrong_label_rate`.

## Fall alerts (id 6, currently *validated*): FAILS on the larger set
| split | op | n_pos/n_neg | TP/FP/FN | precision | recall | FA videos | FA/h |
|---|---|---|---|---|---|---|---|
| dev | current verdict | 15 / 25 | 1/5/14 | 0.17 | 0.07 | 5 | 61.8 |
| dev | fit thr 0.951 (0 FA on dev) | 15 / 25 | 0/0/15 | 0 | 0 | 0 | 0 |
| test | current verdict | 20 / 22 | 3/0/17 | 1.00 | 0.15 | 0 | 0 |
| test | dev-fitted 0.951 | 20 / 22 | 0/0/20 | 0 | 0 | 0 | 0 |

Verdict: not promotable (recall 0.00-0.15 < 0.5). Most UR Fall / GMDCSA24 falls get no candidate at all (best verifier score p50 = 0); five ADL negatives raise alarms at the current threshold (one scores 0.95), so no threshold separates them. The earlier 2/0/1 on 8 clips was small-sample optimism. Fire/weapon/explosion/burglary: unchanged from round 1 (all recall 0, none meets the bar).

## Search (53 queries: 14 UCA explosion + template queries "a person falling"/"a person walking"/"a car"; k=10, min_rel 50)
| metric | value |
|---|---|
| precision@1 / @5 / @10 | 0.208 / 0.187 / 0.187 |
| event recall | 0.226 |
| fragmentation mean / median | 1.33 / 1.0 |
| returned clip duration p10/p50/p90 (s) | 1.37 / 5.0 / 18.4 (n=26, 19% < 2 s, 0% zero) |
| display duration after pad/min length p50 (s) | 7.5 (0% < 2 s) |
| latency p50 / p95 (ms) | 11 / 69 |
| peak RSS (MB) | 1738 |

By source: UR Fall "a person falling" 30 queries, recall 0 and P@5 0 (fall is not a lake class); GMDCSA24 falls 0/3; UCA explosion 14 queries recall 0.43, P@5 0.28; MOT17, retail, protest "a person walking" 5/5 hits. Note the returned-clip statistics now reflect a changed search path (display padding added in `search`), so they are not comparable with round 1 (59% < 2 s).

## Tracking (MOT17 pedestrians, ByteTrack, yolo11s, 5 fps, 600 source frames)
| sequence | split | frames | IDF1 | ID switches | MOTA |
|---|---|---|---|---|---|
| MOT17-02 | test | 100 | 0.304 | 31 | 0.185 |
| MOT17-04 | test | 100 | 0.469 | 25 | 0.310 |
| MOT17-09 | dev | 88 | 0.496 | 61 | 0.420 |

## Wrong-label rate (200 crops of top label, demo_lancedb)
Overall wrong 96/200 = 48.0% strict, 46.0% with car/truck/bus merged; 29.4% (45/153) after excluding the 47 crops (23.5%) where no recognisable object is visible (counted as wrong in the 48%). Target was <5%.

| top label | n | wrong | rate |
|---|---|---|---|
| car | 76 | 10 | 13% (truck/vehicle confusion included; 7 of the 9 'fire' errors below are car taillights) |
| person | 38 | 21 | 55% (13 on crops with no person: dashcam mounts, seat belts, backgrounds; 6 are really cars or motorcycles) |
| fire | 10 | 9 | 90% (7 are car brake lights) |
| truck | 9 | 3 | 33% |
| gloves | 9 | 9 | 100% (dogs/background) |
| weapon | 9 | 9 | 100% (persons, backgrounds) |
| chair | 8 | 2 | 25% |
| smoke | 6 | 6 | 100% |
| suitcase | 5 | 5 | 100% |
| dog | 4 | 0 | 0% |
| all other labels (laptop, bowl, handbag, couch, hair drier, helmet, bench, tv, refrigerator, backpack, toothbrush, toilet, traffic light, microwave, vest) | 28 | 26 | 93% |

Caveat: single-labeller visual pass on low-resolution crops; borderline labels (taillight crops of cars, partial persons) were labelled by the object visible, so rates are indicative.

# Round 3: dataset expansion, tracking fix, search report splits (2026-11-17)

## Tracking: MOT15 bug fixed
Cause: `load_mot_gt` (scripts/eval_pipeline.py) treated column 7 as the MOT17 class id and kept only class 1. MOT15 gt has 10 columns (`frame,id,x,y,w,h,conf,x3d,y3d,z3d`), so column 7 is x3d (e.g. -4.15) and every row was dropped: empty gt, so all predictions were false positives (IDF1 ~0, MOTA -76). Fix: the class filter now applies only to 9-column (MOT17) rows. The fetch/conversion (frame order, fps, bbox format) was correct. Tests: `tests/evals/test_eval_pipeline.py`. The tracking command now also dedupes videos shared by crowd_count and dwell records. Setup: ByteTrack, yolo11s, ~5 fps, run once on 2026-11-17.

| sequence | split | frames | IDF1 | ID sw | MOTA |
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

(MOT17-04 now uses 175 frames vs 100 in round 2 because the sequence mp4 was regenerated at full length; MOT17-02/09 unchanged.)

## Search: new report splits (730 queries, k=10, min_rel 50)
The headline is no longer the all-query mean, which is dominated by 446 "a person falling" template queries (fall is not an indexable lake class) and coarse labels. `search.json` keeps the old top-level numbers (= "all", reproducible) and adds `summary.groups`; each per-query row has `coarse`, `template`, `target` (person / car / not_lake). Target is derived from the query text: fall/collapse words or no person/vehicle word -> `not_lake`.

| group | n | P@1 | P@5 | P@10 | recall |
|---|---|---|---|---|---|
| **headline: non-coarse + lake-class target** | 254 | 0.150 | 0.139 | 0.139 | 0.220 |
| all queries (old definition) | 730 | 0.060 | 0.057 | 0.056 | 0.085 |
| non-coarse lake-class: UCA/NL queries | 245 | 0.122 | 0.111 | 0.111 | 0.196 |
| non-coarse lake-class: template queries | 9 | 0.889 | 0.889 | 0.889 | 0.889 |
| coarse + lake-class | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| target not a lake class (fall + text-only) | 473 | 0.006 | 0.006 | 0.006 | 0.006 |
| of which fall | 446 | 0.002 | 0.002 | 0.002 | 0.002 |
| of which text-only | 27 | 0.074 | 0.074 | 0.074 | 0.074 |

Latency p50/p95 15.9 / 78.5 ms, peak RSS 1794 MB, fragmentation mean 1.08. Reading: the drop from 0.21 to 0.06 is composition, not regression; 446 fall queries (recall ~0) pull the mean down. On the non-coarse lake-class set, P@1 is 0.15 (UCA natural-language queries 0.12). Caveat: the keyword-based target classifier is crude (a UCA query naming a man is counted as person even if the event is the point).
