# Alerts eval: fall (id 6)

Threshold fit on dev (0 false-alarm negative videos): 0.575. Basis: test split, dev-fitted threshold.

| split | operating_point | thr | n_pos | n_neg | tp | fp | fn | precision | recall | f1 | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | current_verdict | - | 60 | 43 | 23 | 3 | 37 | 0.885 | 0.383 | 0.535 | 3 | 6.356 | 0.383 |
| dev | at_dev_fitted_thr | 0.575 | 60 | 43 | 19 | 0 | 41 | 1.000 | 0.317 | 0.481 | 0 | 0.000 | 0.317 |
| test | current_verdict | - | 60 | 49 | 16 | 5 | 44 | 0.762 | 0.267 | 0.395 | 2 | 9.320 | 0.267 |
| test | at_dev_fitted_thr | 0.575 | 60 | 49 | 15 | 5 | 45 | 0.750 | 0.250 | 0.375 | 2 | 9.320 | 0.250 |

Promotion verdict: **NOT YET** (2 false-alarm negative video(s); recall 0.25 < 0.5)

Verifier best-score per video:

- dev/pos: n=60 min=0.000 p50=0.000 max=0.976
- dev/neg: n=43 min=0.000 p50=0.000 max=0.562
- test/pos: n=60 min=0.000 p50=0.000 max=0.971
- test/neg: n=49 min=0.000 p50=0.000 max=0.979
