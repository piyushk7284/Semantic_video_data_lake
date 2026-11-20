# Alerts eval: explosion (id 38)

Threshold fit on dev (0 false-alarm negative videos): 0.284. Basis: test split, dev-fitted threshold.

| split | operating_point | thr | n_pos | n_neg | tp | fp | fn | precision | recall | f1 | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | current_verdict | - | 34 | 21 | 1 | 12 | 38 | 0.077 | 0.026 | 0.038 | 0 | 14.807 | 0.029 |
| dev | at_dev_fitted_thr | 0.284 | 34 | 21 | 5 | 54 | 34 | 0.085 | 0.128 | 0.102 | 0 | 66.632 | 0.147 |
| test | current_verdict | - | 36 | 27 | 2 | 16 | 40 | 0.111 | 0.048 | 0.067 | 0 | 15.229 | 0.056 |
| test | at_dev_fitted_thr | 0.284 | 36 | 27 | 6 | 79 | 36 | 0.071 | 0.143 | 0.094 | 4 | 75.191 | 0.167 |

Promotion verdict: **NOT YET** (4 false-alarm negative video(s); recall 0.14 < 0.5)

Verifier best-score per video:

- dev/pos: n=34 min=0.000 p50=0.993 max=1.000
- dev/neg: n=21 min=0.000 p50=0.000 max=0.258
- test/pos: n=36 min=0.000 p50=0.968 max=1.000
- test/neg: n=27 min=0.000 p50=0.000 max=0.717
