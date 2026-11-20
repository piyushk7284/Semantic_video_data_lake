# Flags eval: abandoned_object

positives: UniDataPro (CC BY-NC-ND, eval only) + one MEVA clip; labels are whole-clip (drop time not labelled): coarse

Event-level temporal IoU >= 0.3 on windowed observations (see scripts/eval_flags.py); dev-fit / test-report.

| variant | split | pos_set | n_pos | n_neg | tp | fp | fn | precision | recall | video_hit_recall | fa_videos | fa_per_hour |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BEFORE rule_abandoned (20 s, any person within .12-.3 frame) | dev | all | 4 | 40 | 0 | 0 | 4 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| BEFORE rule_abandoned (20 s, any person within .12-.3 frame) | test | all | 2 | 40 | 0 | 0 | 2 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER rule_abandoned_owner (30 s, owner >3 body heights) | dev | all | 4 | 40 | 0 | 0 | 4 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER rule_abandoned_owner (30 s, owner >3 body heights) | test | all | 2 | 40 | 0 | 0 | 2 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER rule_abandoned_owner (20 s) | dev | all | 4 | 40 | 0 | 0 | 4 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER rule_abandoned_owner (20 s) | test | all | 2 | 40 | 0 | 0 | 2 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER rule_abandoned_static (class-agnostic, 30 s) | dev | all | 4 | 40 | 0 | 0 | 4 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER rule_abandoned_static (class-agnostic, 30 s) | test | all | 2 | 40 | 0 | 3 | 2 | 0.000 | 0.000 | 0.000 | 1 | 3.691 |
| AFTER rule_abandoned_static (class-agnostic, 20 s) | dev | all | 4 | 40 | 0 | 0 | 4 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER rule_abandoned_static (class-agnostic, 20 s) | test | all | 2 | 40 | 0 | 5 | 2 | 0.000 | 0.000 | 0.000 | 1 | 6.152 |
| AFTER rule_abandoned_static (class-agnostic, 15 s) | dev | all | 4 | 40 | 0 | 0 | 4 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER rule_abandoned_static (class-agnostic, 15 s) | test | all | 2 | 40 | 0 | 6 | 2 | 0.000 | 0.000 | 0.000 | 1 | 7.382 |
| AFTER static dev-fit grid {'abandon_sec': 10.0, 'owner_far': 5.0} | dev | all | 4 | 40 | 1 | 0 | 3 | 1.000 | 0.250 | 0.250 | 0 | 0.000 |
| AFTER static dev-fit grid {'abandon_sec': 10.0, 'owner_far': 5.0} | test | all | 2 | 40 | 0 | 7 | 2 | 0.000 | 0.000 | 0.000 | 2 | 8.612 |
| AFTER static dev-fit grid {'abandon_sec': 20.0, 'owner_far': 3.0} | dev | all | 4 | 40 | 0 | 0 | 4 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER static dev-fit grid {'abandon_sec': 20.0, 'owner_far': 3.0} | test | all | 2 | 40 | 0 | 5 | 2 | 0.000 | 0.000 | 0.000 | 1 | 6.152 |
| AFTER static dev-fit {'abandon_sec': 10.0, 'owner_far': 5.0} + CLIP verifier @cal thr 0.50 | dev | all | 4 | 40 | 0 | 0 | 4 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER static dev-fit {'abandon_sec': 10.0, 'owner_far': 5.0} + CLIP verifier @cal thr 0.50 | test | all | 2 | 40 | 0 | 1 | 2 | 0.000 | 0.000 | 0.000 | 1 | 1.230 |

## Dev-fit grid (weapon tier parameters)

| cfg | dev_fa_videos | dev_video_hit | dev_recall | dev_precision |
|---|---|---|---|---|
| {"abandon_sec": 10.0, "owner_far": 5.0} | 0 | 0.250 | 0.250 | 1.000 |
| {"abandon_sec": 20.0, "owner_far": 3.0} | 0 | 0.000 | 0.000 | 0.000 |
| {"abandon_sec": 20.0, "owner_far": 5.0} | 0 | 0.000 | 0.000 | 0.000 |
| {"abandon_sec": 15.0, "owner_far": 3.0} | 0 | 0.000 | 0.000 | 0.000 |
| {"abandon_sec": 15.0, "owner_far": 5.0} | 0 | 0.000 | 0.000 | 0.000 |
| {"abandon_sec": 10.0, "owner_far": 3.0} | 1 | 0.250 | 0.250 | 0.500 |
| {"abandon_sec": 8.0, "owner_far": 5.0} | 2 | 0.250 | 0.250 | 0.250 |
| {"abandon_sec": 6.0, "owner_far": 5.0} | 2 | 0.250 | 0.250 | 0.167 |
| {"abandon_sec": 8.0, "owner_far": 3.0} | 3 | 0.250 | 0.250 | 0.200 |
| {"abandon_sec": 6.0, "owner_far": 3.0} | 3 | 0.250 | 0.250 | 0.143 |

**dev_fit_cfg**: `{"abandon_sec": 10.0, "owner_far": 5.0}`
