# Verifier fit: fall (id 6)

Fitted on DEV only. Calibration: `{"mode": "zeroshot", "threshold": 0.5685, "min": {"down_s": 0.9}}`

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 60 | 52 | 18 | 0 | 42 | 1.000 | 0.300 | 0 | 0.000 | 0.300 |
| test | 60 | 55 | 15 | 3 | 45 | 0.833 | 0.250 | 2 | 5.150 | 0.250 |

Threshold-only reference (no gates): {"dev": {"tp": 17, "fp": 0, "fn": 43, "recall": 0.2833333333333333, "fa_videos": 0}, "test": {"tp": 13, "fp": 5, "fn": 47, "recall": 0.21666666666666667, "fa_videos": 2}}

Promotion verdict: **NOT YET** (2 false-alarm negative video(s); recall 0.25 < 0.5)
