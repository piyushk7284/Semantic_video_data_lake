# Flags eval: burglary_intrusion

no zone annotations exist: 26 needs a configured zone so cannot be evaluated here (rule returns nothing without one); 19 evaluated zone-free. Labels coarse (whole-clip night clips; UCF burglary windows are derived).

Event-level temporal IoU >= 0.3 on windowed observations (see scripts/eval_flags.py); dev-fit / test-report.

| variant | split | pos_set | n_pos | n_neg | tp | fp | fn | precision | recall | video_hit_recall | fa_videos | fa_per_hour |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BEFORE 19 rule_perimeter (any low-light person) | dev | all | 8 | 40 | 4 | 483 | 4 | 0.008 | 0.500 | 0.625 | 30 | 599.420 |
| BEFORE 19 rule_perimeter (any low-light person) | dev | night_demo | 2 | 40 | 2 | 481 | 0 | 0.004 | 1.000 | 1.000 | 30 | 599.420 |
| BEFORE 19 rule_perimeter (any low-light person) | dev | derived_ucf | 6 | 40 | 2 | 483 | 4 | 0.004 | 0.333 | 0.500 | 30 | 599.420 |
| BEFORE 19 rule_perimeter (any low-light person) | test | all | 14 | 40 | 7 | 413 | 11 | 0.017 | 0.389 | 0.714 | 29 | 482.290 |
| BEFORE 19 rule_perimeter (any low-light person) | test | night_demo | 6 | 40 | 2 | 403 | 6 | 0.005 | 0.250 | 0.833 | 29 | 482.290 |
| BEFORE 19 rule_perimeter (any low-light person) | test | derived_ucf | 8 | 40 | 5 | 402 | 5 | 0.012 | 0.500 | 0.625 | 29 | 482.290 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) | dev | all | 8 | 40 | 2 | 336 | 6 | 0.006 | 0.250 | 0.375 | 27 | 417.475 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) | dev | night_demo | 2 | 40 | 1 | 335 | 1 | 0.003 | 0.500 | 0.500 | 27 | 417.475 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) | dev | derived_ucf | 6 | 40 | 1 | 336 | 5 | 0.003 | 0.167 | 0.333 | 27 | 417.475 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) | test | all | 14 | 40 | 7 | 276 | 11 | 0.025 | 0.389 | 0.714 | 26 | 321.116 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) | test | night_demo | 6 | 40 | 2 | 268 | 6 | 0.007 | 0.250 | 0.833 | 26 | 321.116 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) | test | derived_ucf | 8 | 40 | 5 | 269 | 5 | 0.018 | 0.500 | 0.625 | 26 | 321.116 |
| BEFORE 26 rule_perimeter (no zone: any person) | dev | all | 8 | 40 | 6 | 579 | 2 | 0.010 | 0.750 | 1.000 | 34 | 695.377 |
| BEFORE 26 rule_perimeter (no zone: any person) | dev | night_demo | 2 | 40 | 2 | 558 | 0 | 0.004 | 1.000 | 1.000 | 34 | 695.377 |
| BEFORE 26 rule_perimeter (no zone: any person) | dev | derived_ucf | 6 | 40 | 4 | 579 | 2 | 0.007 | 0.667 | 1.000 | 34 | 695.377 |
| BEFORE 26 rule_perimeter (no zone: any person) | test | all | 14 | 40 | 10 | 705 | 8 | 0.014 | 0.556 | 0.929 | 36 | 829.243 |
| BEFORE 26 rule_perimeter (no zone: any person) | test | night_demo | 6 | 40 | 3 | 682 | 5 | 0.004 | 0.375 | 1.000 | 36 | 829.243 |
| BEFORE 26 rule_perimeter (no zone: any person) | test | derived_ucf | 8 | 40 | 7 | 697 | 3 | 0.010 | 0.700 | 0.875 | 36 | 829.243 |
| AFTER 26 rule_intrusion (no zone: nothing) | dev | all | 8 | 40 | 0 | 0 | 8 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER 26 rule_intrusion (no zone: nothing) | dev | night_demo | 2 | 40 | 0 | 0 | 2 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER 26 rule_intrusion (no zone: nothing) | dev | derived_ucf | 6 | 40 | 0 | 0 | 6 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER 26 rule_intrusion (no zone: nothing) | test | all | 14 | 40 | 0 | 0 | 18 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER 26 rule_intrusion (no zone: nothing) | test | night_demo | 6 | 40 | 0 | 0 | 8 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| AFTER 26 rule_intrusion (no zone: nothing) | test | derived_ucf | 8 | 40 | 0 | 0 | 10 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |
| BEFORE 19 rule_perimeter (any low-light person) + CLIP verifier @cal thr 0.94 | dev | all | 8 | 40 | 3 | 5 | 5 | 0.375 | 0.375 | 0.375 | 4 | 6.231 |
| BEFORE 19 rule_perimeter (any low-light person) + CLIP verifier @dev-fit thr 0.979 | dev | all | 8 | 40 | 3 | 0 | 5 | 1.000 | 0.375 | 0.375 | 0 | 0.000 |
| BEFORE 19 rule_perimeter (any low-light person) + CLIP verifier @cal thr 0.94 | dev | night_demo | 2 | 40 | 1 | 5 | 1 | 0.167 | 0.500 | 0.500 | 4 | 6.231 |
| BEFORE 19 rule_perimeter (any low-light person) + CLIP verifier @dev-fit thr 0.979 | dev | night_demo | 2 | 40 | 1 | 0 | 1 | 1.000 | 0.500 | 0.500 | 0 | 0.000 |
| BEFORE 19 rule_perimeter (any low-light person) + CLIP verifier @cal thr 0.94 | dev | derived_ucf | 6 | 40 | 2 | 5 | 4 | 0.286 | 0.333 | 0.333 | 4 | 6.231 |
| BEFORE 19 rule_perimeter (any low-light person) + CLIP verifier @dev-fit thr 0.979 | dev | derived_ucf | 6 | 40 | 2 | 0 | 4 | 1.000 | 0.333 | 0.333 | 0 | 0.000 |
| BEFORE 19 rule_perimeter (any low-light person) + CLIP verifier @cal thr 0.94 | test | all | 14 | 40 | 6 | 16 | 12 | 0.273 | 0.333 | 0.714 | 2 | 2.461 |
| BEFORE 19 rule_perimeter (any low-light person) + CLIP verifier @dev-fit thr 0.979 | test | all | 14 | 40 | 6 | 11 | 12 | 0.353 | 0.333 | 0.643 | 0 | 0.000 |
| BEFORE 19 rule_perimeter (any low-light person) + CLIP verifier @cal thr 0.94 | test | night_demo | 6 | 40 | 1 | 9 | 7 | 0.100 | 0.125 | 0.833 | 2 | 2.461 |
| BEFORE 19 rule_perimeter (any low-light person) + CLIP verifier @dev-fit thr 0.979 | test | night_demo | 6 | 40 | 1 | 4 | 7 | 0.200 | 0.125 | 0.667 | 0 | 0.000 |
| BEFORE 19 rule_perimeter (any low-light person) + CLIP verifier @cal thr 0.94 | test | derived_ucf | 8 | 40 | 5 | 9 | 5 | 0.357 | 0.500 | 0.625 | 2 | 2.461 |
| BEFORE 19 rule_perimeter (any low-light person) + CLIP verifier @dev-fit thr 0.979 | test | derived_ucf | 8 | 40 | 5 | 7 | 5 | 0.417 | 0.500 | 0.625 | 0 | 0.000 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) + CLIP verifier @cal thr 0.94 | dev | all | 8 | 40 | 2 | 1 | 6 | 0.667 | 0.250 | 0.250 | 1 | 1.246 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) + CLIP verifier @dev-fit thr 0.972 | dev | all | 8 | 40 | 2 | 0 | 6 | 1.000 | 0.250 | 0.250 | 0 | 0.000 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) + CLIP verifier @cal thr 0.94 | dev | night_demo | 2 | 40 | 1 | 1 | 1 | 0.500 | 0.500 | 0.500 | 1 | 1.246 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) + CLIP verifier @dev-fit thr 0.972 | dev | night_demo | 2 | 40 | 1 | 0 | 1 | 1.000 | 0.500 | 0.500 | 0 | 0.000 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) + CLIP verifier @cal thr 0.94 | dev | derived_ucf | 6 | 40 | 1 | 1 | 5 | 0.500 | 0.167 | 0.167 | 1 | 1.246 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) + CLIP verifier @dev-fit thr 0.972 | dev | derived_ucf | 6 | 40 | 1 | 0 | 5 | 1.000 | 0.167 | 0.167 | 0 | 0.000 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) + CLIP verifier @cal thr 0.94 | test | all | 14 | 40 | 6 | 11 | 12 | 0.353 | 0.333 | 0.714 | 0 | 0.000 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) + CLIP verifier @dev-fit thr 0.972 | test | all | 14 | 40 | 6 | 9 | 12 | 0.400 | 0.333 | 0.643 | 0 | 0.000 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) + CLIP verifier @cal thr 0.94 | test | night_demo | 6 | 40 | 1 | 5 | 7 | 0.167 | 0.125 | 0.833 | 0 | 0.000 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) + CLIP verifier @dev-fit thr 0.972 | test | night_demo | 6 | 40 | 1 | 3 | 7 | 0.250 | 0.125 | 0.667 | 0 | 0.000 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) + CLIP verifier @cal thr 0.94 | test | derived_ucf | 8 | 40 | 5 | 6 | 5 | 0.455 | 0.500 | 0.625 | 0 | 0.000 |
| AFTER 19 rule_intrusion (track>=3 s, >=3 hits, conf>=.4, night) + CLIP verifier @dev-fit thr 0.972 | test | derived_ucf | 8 | 40 | 5 | 6 | 5 | 0.455 | 0.500 | 0.625 | 0 | 0.000 |
