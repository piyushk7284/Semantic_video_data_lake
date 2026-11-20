# Flags eval: loitering_dwell

positives are MOT15/17 dwell intervals DERIVED by heuristic from gt (pedestrian within one body height >=10 s); negatives are the normal sample (not people-free: many contain people who pass)

Event-level temporal IoU >= 0.3 on windowed observations (see scripts/eval_flags.py); dev-fit / test-report.

| variant | split | pos_set | n_pos | n_neg | tp | fp | fn | precision | recall | video_hit_recall | fa_videos | fa_per_hour |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BEFORE rule_loiter (30 s, extent .25 frame) | dev | all | 3 | 40 | 0 | 3 | 17 | 0.000 | 0.000 | 0.000 | 3 | 3.739 |
| BEFORE rule_loiter (30 s, extent .25 frame) | test | all | 2 | 40 | 0 | 7 | 55 | 0.000 | 0.000 | 0.000 | 3 | 8.612 |
| AFTER rule_dwell (30 s, 2.5 body heights) | dev | all | 3 | 40 | 1 | 40 | 16 | 0.024 | 0.059 | 0.333 | 21 | 49.848 |
| AFTER rule_dwell (30 s, 2.5 body heights) | test | all | 2 | 40 | 3 | 45 | 52 | 0.062 | 0.055 | 1.000 | 17 | 55.365 |
| BEFORE rule_loiter label-matched (10 s) | dev | all | 3 | 40 | 2 | 36 | 15 | 0.053 | 0.118 | 0.333 | 18 | 44.863 |
| BEFORE rule_loiter label-matched (10 s) | test | all | 2 | 40 | 1 | 23 | 54 | 0.042 | 0.018 | 0.500 | 13 | 28.298 |
| AFTER rule_dwell label-matched (10 s) | dev | all | 3 | 40 | 7 | 113 | 10 | 0.058 | 0.412 | 0.667 | 28 | 139.574 |
| AFTER rule_dwell label-matched (10 s) | test | all | 2 | 40 | 12 | 96 | 43 | 0.111 | 0.218 | 1.000 | 27 | 118.112 |
| AFTER dev-fit grid {'max_extent_bh': 0.75, 'dwell_sec': 30.0} | dev | all | 3 | 40 | 0 | 37 | 17 | 0.000 | 0.000 | 0.000 | 18 | 46.109 |
| AFTER dev-fit grid {'max_extent_bh': 0.75, 'dwell_sec': 30.0} | test | all | 2 | 40 | 2 | 39 | 53 | 0.049 | 0.036 | 0.500 | 17 | 47.983 |
| AFTER dev-fit grid {'max_extent_bh': 1.0, 'dwell_sec': 30.0} | dev | all | 3 | 40 | 1 | 39 | 16 | 0.025 | 0.059 | 0.333 | 20 | 48.602 |
| AFTER dev-fit grid {'max_extent_bh': 1.0, 'dwell_sec': 30.0} | test | all | 2 | 40 | 3 | 39 | 52 | 0.071 | 0.055 | 1.000 | 17 | 47.983 |
| AFTER dev-fit grid {'max_extent_bh': 1.5, 'dwell_sec': 30.0} | dev | all | 3 | 40 | 1 | 40 | 16 | 0.024 | 0.059 | 0.333 | 21 | 49.848 |
| AFTER dev-fit grid {'max_extent_bh': 1.5, 'dwell_sec': 30.0} | test | all | 2 | 40 | 3 | 43 | 52 | 0.065 | 0.055 | 1.000 | 17 | 52.904 |
| AFTER rule_dwell 30 s + CLIP verifier @cal thr 0.55 | dev | all | 3 | 40 | 0 | 2 | 17 | 0.000 | 0.000 | 0.000 | 2 | 2.492 |
| AFTER rule_dwell 30 s + CLIP verifier @dev-fit thr 0.656 | dev | all | 3 | 40 | 0 | 0 | 17 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER rule_dwell 30 s + CLIP verifier @cal thr 0.55 | test | all | 2 | 40 | 2 | 9 | 53 | 0.182 | 0.036 | 0.500 | 6 | 11.073 |
| AFTER rule_dwell 30 s + CLIP verifier @dev-fit thr 0.656 | test | all | 2 | 40 | 0 | 4 | 55 | 0.000 | 0.000 | 0.000 | 2 | 4.921 |
| BEFORE rule_loiter 30 s + CLIP verifier @cal thr 0.55 | dev | all | 3 | 40 | 0 | 0 | 17 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| BEFORE rule_loiter 30 s + CLIP verifier @dev-fit thr 0.326 | dev | all | 3 | 40 | 0 | 0 | 17 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| BEFORE rule_loiter 30 s + CLIP verifier @cal thr 0.55 | test | all | 2 | 40 | 0 | 0 | 55 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| BEFORE rule_loiter 30 s + CLIP verifier @dev-fit thr 0.326 | test | all | 2 | 40 | 0 | 1 | 55 | 0.000 | 0.000 | 0.000 | 1 | 1.230 |

## Dev-fit grid (weapon tier parameters)

| cfg | dev_fa_videos | dev_video_hit | dev_recall | dev_precision |
|---|---|---|---|---|
| {"max_extent_bh": 0.75, "dwell_sec": 30.0} | 18 | 0.000 | 0.000 | 0.000 |
| {"max_extent_bh": 1.0, "dwell_sec": 30.0} | 20 | 0.333 | 0.059 | 0.025 |
| {"max_extent_bh": 1.5, "dwell_sec": 30.0} | 21 | 0.333 | 0.059 | 0.024 |
| {"max_extent_bh": 2.5, "dwell_sec": 30.0} | 21 | 0.333 | 0.059 | 0.024 |
| {"max_extent_bh": 0.75, "dwell_sec": 20.0} | 23 | 0.333 | 0.059 | 0.018 |
| {"max_extent_bh": 1.0, "dwell_sec": 20.0} | 25 | 0.333 | 0.118 | 0.033 |
| {"max_extent_bh": 0.75, "dwell_sec": 10.0} | 26 | 0.333 | 0.059 | 0.011 |
| {"max_extent_bh": 1.5, "dwell_sec": 20.0} | 26 | 0.333 | 0.118 | 0.032 |
| {"max_extent_bh": 1.0, "dwell_sec": 10.0} | 27 | 0.667 | 0.176 | 0.030 |
| {"max_extent_bh": 2.5, "dwell_sec": 20.0} | 27 | 0.667 | 0.176 | 0.045 |
| {"max_extent_bh": 1.5, "dwell_sec": 10.0} | 28 | 0.667 | 0.235 | 0.035 |
| {"max_extent_bh": 2.5, "dwell_sec": 10.0} | 28 | 0.667 | 0.412 | 0.058 |

**dev_fit_cfg**: `{"max_extent_bh": 0.75, "dwell_sec": 30.0}`
