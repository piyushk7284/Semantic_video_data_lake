# Alerts eval: fight (id 30)

Threshold fit on dev (0 false-alarm negative videos): 0.658. Basis: test split, dev-fitted threshold.

| split | operating_point | thr | n_pos | n_neg | tp | fp | fn | precision | recall | f1 | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | current_verdict | - | 25 | 21 | 8 | 12 | 21 | 0.400 | 0.276 | 0.327 | 1 | 23.993 | 0.320 |
| dev | at_dev_fitted_thr | 0.658 | 25 | 21 | 7 | 10 | 22 | 0.412 | 0.241 | 0.304 | 0 | 19.994 | 0.280 |
| test | current_verdict | - | 26 | 24 | 7 | 13 | 28 | 0.350 | 0.200 | 0.255 | 1 | 25.320 | 0.269 |
| test | at_dev_fitted_thr | 0.658 | 26 | 24 | 5 | 11 | 30 | 0.312 | 0.143 | 0.196 | 0 | 21.425 | 0.192 |

Promotion verdict: **NOT YET** (recall 0.14 < 0.5)

Verifier best-score per video:

- dev/pos: n=25 min=0.000 p50=0.600 max=0.983
- dev/neg: n=21 min=0.000 p50=0.000 max=0.653
- test/pos: n=26 min=0.000 p50=0.533 max=0.986
- test/neg: n=24 min=0.000 p50=0.000 max=0.648
