# Verifier fit: fight (id 30)

Fitted on DEV only. Calibration: `{"mode": "zeroshot", "threshold": 0.5888, "min": {"rule_score": 0.542, "duration": 3.375, "clip_max": 0.7499}}`

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 25 | 21 | 8 | 3 | 21 | 0.727 | 0.276 | 0 | 5.998 | 0.320 |
| test | 26 | 24 | 3 | 2 | 32 | 0.600 | 0.086 | 0 | 3.895 | 0.115 |

Threshold-only reference (no gates): {"dev": {"tp": 7, "fp": 10, "fn": 22, "recall": 0.2413793103448276, "fa_videos": 0}, "test": {"tp": 5, "fp": 11, "fn": 30, "recall": 0.14285714285714285, "fa_videos": 0}}

Promotion verdict: **NOT YET** (recall 0.09 < 0.5)
