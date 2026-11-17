# Verifier fit: fire (id 11)

Fitted on DEV only. Calibration: `{"mode": "zeroshot", "threshold": 0.7164, "min": {"duration": 11.9}}`

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 12 | 85 | 6 | 1 | 6 | 0.857 | 0.500 | 0 | 0.389 | 0.500 |
| test | 16 | 90 | 10 | 2 | 7 | 0.833 | 0.588 | 0 | 0.669 | 0.625 |

Threshold-only reference (no gates): {"dev": {"tp": 4, "fp": 0, "fn": 8, "recall": 0.3333333333333333, "fa_videos": 0}, "test": {"tp": 7, "fp": 0, "fn": 10, "recall": 0.4117647058823529, "fa_videos": 0}}

Promotion verdict: **PROMOTE** (bar met)
