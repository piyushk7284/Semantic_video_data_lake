# Alerts eval: fire_hires__s11 (id 11)

Threshold fit on dev (0 false-alarm negative videos): 0.999. Basis: test split, dev-fitted threshold.

| split | operating_point | thr | n_pos | n_neg | tp | fp | fn | precision | recall | f1 | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | current_verdict | - | 4 | 10 | 3 | 0 | 1 | 1.000 | 0.750 | 0.857 | 0 | 0.000 | 0.750 |
| dev | at_dev_fitted_thr | 0.999 | 4 | 10 | 3 | 0 | 1 | 1.000 | 0.750 | 0.857 | 0 | 0.000 | 0.750 |
| test | current_verdict | - | 5 | 13 | 3 | 1 | 2 | 0.750 | 0.600 | 0.667 | 0 | 3.815 | 0.600 |
| test | at_dev_fitted_thr | 0.999 | 5 | 13 | 1 | 0 | 4 | 1.000 | 0.200 | 0.333 | 0 | 0.000 | 0.200 |

Promotion verdict: **NOT YET** (recall 0.20 < 0.5)

Verifier best-score per video:

- dev/pos: n=4 min=0.000 p50=0.999 max=1.000
- dev/neg: n=10 min=0.000 p50=0.509 max=0.982
- test/pos: n=5 min=0.000 p50=0.998 max=1.000
- test/neg: n=13 min=0.000 p50=0.000 max=0.795
