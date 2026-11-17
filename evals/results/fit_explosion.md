# Verifier fit: explosion (id 38)

Fitted on DEV only. Calibration: `{"mode": "zeroshot", "threshold": 0.2435, "min": {"rule_score": 0.4515, "smoke_motion": 0.0064}, "max": {"cue_red_ratio": 0.081}}`

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 34 | 21 | 5 | 18 | 34 | 0.217 | 0.128 | 0 | 22.211 | 0.147 |
| test | 37 | 28 | 3 | 19 | 40 | 0.136 | 0.070 | 1 | 17.022 | 0.081 |

Threshold-only reference (no gates): {"dev": {"tp": 5, "fp": 54, "fn": 34, "recall": 0.1282051282051282, "fa_videos": 0}, "test": {"tp": 6, "fp": 82, "fn": 37, "recall": 0.13953488372093023, "fa_videos": 5}}

Promotion verdict: **NOT YET** (1 false-alarm negative video(s); recall 0.07 < 0.5)
