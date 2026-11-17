# Alerts eval: burglary_intrusion (id 26)

Threshold fit on dev (0 false-alarm negative videos): -. Basis: test split, current calibration (no dev data to fit).

| split | operating_point | thr | n_pos | n_neg | tp | fp | fn | precision | recall | f1 | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | current_verdict | - | 3 | 1 | 0 | 0 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 |
| test | current_verdict | - | 9 | 4 | 0 | 0 | 13 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 |

Promotion verdict: **NOT YET** (n_neg 4 < 8; recall 0.00 < 0.5)

Verifier best-score per video:

- dev/pos: n=3 min=0.000 p50=0.000 max=0.000
- dev/neg: n=1 min=0.000 p50=0.000 max=0.000
- test/pos: n=9 min=0.000 p50=0.000 max=0.314
- test/neg: n=4 min=0.000 p50=0.103 max=0.343
