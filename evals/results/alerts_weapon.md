# Alerts eval: weapon (id 27)

Threshold fit on dev (0 false-alarm negative videos): 0.733. Basis: test split, dev-fitted threshold.

| split | operating_point | thr | n_pos | n_neg | tp | fp | fn | precision | recall | f1 | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | current_verdict | - | 3 | 5 | 0 | 0 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 |
| dev | at_dev_fitted_thr | 0.733 | 3 | 5 | 0 | 0 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 |
| test | current_verdict | - | 1 | 9 | 0 | 0 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 |
| test | at_dev_fitted_thr | 0.733 | 1 | 9 | 0 | 0 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 |

Promotion verdict: **NOT YET** (n_pos 1 < 5; recall 0.00 < 0.5)

Verifier best-score per video:

- dev/pos: n=3 min=0.000 p50=0.000 max=0.596
- dev/neg: n=5 min=0.000 p50=0.000 max=0.732
- test/pos: n=1 min=0.000 p50=0.000 max=0.000
- test/neg: n=9 min=0.000 p50=0.187 max=0.575
