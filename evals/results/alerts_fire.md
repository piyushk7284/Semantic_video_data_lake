# Alerts eval: fire (id 11)

Threshold fit on dev (0 false-alarm negative videos): 0.988. Basis: test split, dev-fitted threshold.

| split | operating_point | thr | n_pos | n_neg | tp | fp | fn | precision | recall | f1 | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | current_verdict | - | 12 | 85 | 3 | 0 | 9 | 1.000 | 0.250 | 0.400 | 0 | 0.000 | 0.250 |
| dev | at_dev_fitted_thr | 0.988 | 12 | 85 | 4 | 0 | 8 | 1.000 | 0.333 | 0.500 | 0 | 0.000 | 0.333 |
| test | current_verdict | - | 16 | 90 | 6 | 0 | 11 | 1.000 | 0.353 | 0.522 | 0 | 0.000 | 0.375 |
| test | at_dev_fitted_thr | 0.988 | 16 | 90 | 7 | 0 | 10 | 1.000 | 0.412 | 0.583 | 0 | 0.000 | 0.438 |

Promotion verdict: **NOT YET** (recall 0.41 < 0.5)

Verifier best-score per video:

- dev/pos: n=12 min=0.000 p50=0.862 max=1.000
- dev/neg: n=85 min=0.000 p50=0.000 max=0.982
- test/pos: n=16 min=0.394 p50=0.954 max=1.000
- test/neg: n=90 min=0.000 p50=0.191 max=0.957
