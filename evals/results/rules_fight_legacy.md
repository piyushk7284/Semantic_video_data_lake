# Rule-only eval: fight legacy

impl=legacy cfg={'impl': 'legacy'} cap=60 max_duration=60.0; missing obs: 0

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 32 | 60 | 8 | 72 | 33 | 0.100 | 0.195 | 22 | 76.048 | 0.250 |
| test | 28 | 60 | 4 | 63 | 38 | 0.060 | 0.095 | 15 | 71.725 | 0.143 |

dev 95% bootstrap CI over videos: {"precision": [0.044, 0.167], "recall": [0.093, 0.318], "fa_video_rate": [0.246, 0.492]}
dev by source: UCF-Crime: pos 0/2, neg FA 5/29; XD-Violence: pos 8/30, neg FA 17/27; CUHK Avenue: pos 0/0, neg FA 0/3; demo_dataset: pos 0/0, neg FA 0/1
test 95% bootstrap CI over videos: {"precision": [0.013, 0.12], "recall": [0.021, 0.19], "fa_video_rate": [0.138, 0.365]}
test by source: UCF-Crime: pos 0/2, neg FA 1/27; XD-Violence: pos 4/26, neg FA 14/22; CUHK Avenue: pos 0/0, neg FA 0/10; demo_dataset: pos 0/0, neg FA 0/1