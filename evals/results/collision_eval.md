# Road accident flag eval

Event-level, temporal IoU >= 0.3; thresholds fit on dev only; fitted params: `{"thr": 0.65, "decel_ratio": 0.6, "v_move": 0.35, "approach_min": 0.3, "strong_decel": 0.6}`.

| variant | split | n_pos | n_neg | tp | fp | fn | precision | recall | f1 | fa_videos | fa_per_hour | prec_ci | rec_ci | len_precision | len_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old_rule (legacy, >=4f overlap + moving) | dev | 45 | 42 | 22 | 192 | 129 | 0.103 | 0.146 | 0.121 | 11 | 130.148 | 0.06-0.18 | 0.09-0.21 | 0.336 | 0.371 |
| old_rule (legacy, >=4f overlap + moving) | test | 45 | 45 | 24 | 247 | 130 | 0.089 | 0.156 | 0.113 | 15 | 168.713 | 0.05-0.13 | 0.10-0.21 | 0.269 | 0.378 |
| new_rule (default params, untuned) | dev | 45 | 42 | 4 | 8 | 147 | 0.333 | 0.026 | 0.049 | 2 | 5.423 | 0.08-0.58 | 0.01-0.05 | 0.583 | 0.046 |
| new_rule (default params, untuned) | test | 45 | 45 | 3 | 4 | 151 | 0.429 | 0.019 | 0.037 | 1 | 2.732 | 0.00-0.80 | 0.00-0.04 | 0.429 | 0.019 |
| new_rule (dev-fitted) | dev | 45 | 42 | 5 | 12 | 146 | 0.294 | 0.033 | 0.060 | 4 | 8.134 | 0.08-0.55 | 0.01-0.06 | 0.529 | 0.060 |
| new_rule (dev-fitted) | test | 45 | 45 | 5 | 7 | 149 | 0.417 | 0.032 | 0.060 | 1 | 4.781 | 0.08-0.67 | 0.01-0.06 | 0.583 | 0.045 |
| old_rule (legacy, >=4f overlap + moving) | test/UCF RoadAccidents | 9 | 45 | 2 | 125 | 7 | 0.016 | 0.222 | 0.029 | 15 | 158.461 | 0.00-0.04 | 0.00-0.50 | 0.039 | 0.455 |
| new_rule (default params, untuned) | test/UCF RoadAccidents | 9 | 45 | 0 | 1 | 9 | 0.000 | 0.000 | 0.000 | 1 | 1.268 | 0.00-0.00 | 0.00-0.00 | 0.000 | 0.000 |
| new_rule (dev-fitted) | test/UCF RoadAccidents | 9 | 45 | 0 | 1 | 9 | 0.000 | 0.000 | 0.000 | 1 | 1.268 | 0.00-0.00 | 0.00-0.00 | 0.000 | 0.000 |
| old_rule (legacy, >=4f overlap + moving) | test/XD-Violence (movies/web) | 36 | 45 | 22 | 202 | 123 | 0.098 | 0.152 | 0.119 | 15 | 147.137 | 0.06-0.14 | 0.10-0.21 | 0.304 | 0.374 |
| new_rule (default params, untuned) | test/XD-Violence (movies/web) | 36 | 45 | 3 | 4 | 142 | 0.429 | 0.021 | 0.039 | 1 | 2.914 | 0.00-0.83 | 0.00-0.04 | 0.429 | 0.021 |
| new_rule (dev-fitted) | test/XD-Violence (movies/web) | 36 | 45 | 5 | 7 | 140 | 0.417 | 0.034 | 0.064 | 1 | 5.099 | 0.12-0.67 | 0.01-0.07 | 0.583 | 0.048 |
| ablation: no approach test | test | 45 | 45 | 6 | 14 | 148 | 0.300 | 0.039 | 0.069 | 1 | 9.563 | - | - | 0.550 | 0.071 |
| ablation: no edge/tiny filter | test | 45 | 45 | 4 | 14 | 150 | 0.222 | 0.026 | 0.047 | 3 | 9.563 | - | - | 0.444 | 0.052 |
| ablation: no ego-motion guard | test | 45 | 45 | 4 | 7 | 150 | 0.364 | 0.026 | 0.048 | 0 | 4.781 | - | - | 0.727 | 0.052 |
| ablation: no stall evidence | test | 45 | 45 | 4 | 7 | 150 | 0.364 | 0.026 | 0.048 | 1 | 4.781 | - | - | 0.545 | 0.039 |
