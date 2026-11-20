# Rule-only eval: fall v1_final

impl=v1 cfg={'impl': 'v1'} cap=60 max_duration=150.0; missing obs: 18

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 55 | 55 | 20 | 13 | 35 | 0.606 | 0.364 | 7 | 25.586 | 0.364 |
| test | 55 | 57 | 19 | 9 | 36 | 0.679 | 0.345 | 4 | 14.989 | 0.345 |

dev 95% bootstrap CI over videos: {"precision": [0.452, 0.774], "recall": [0.254, 0.5], "fa_video_rate": [0.044, 0.22]}
dev by source: CAUCAFall: pos 5/15, neg FA 0/9; demo_dataset: pos 0/2, neg FA 1/2; GMDCSA24: pos 7/15, neg FA 0/9; OmniFall OF-: pos 3/14, neg FA 1/9; UR Fall: pos 5/9, neg FA 3/5; CUHK Avenue: pos 0/0, neg FA 0/5; UCF-Crime: pos 0/0, neg FA 1/8; XD-Violence: pos 0/0, neg FA 1/8
test 95% bootstrap CI over videos: {"precision": [0.5, 0.846], "recall": [0.227, 0.474], "fa_video_rate": [0.016, 0.143]}
test by source: CAUCAFall: pos 4/15, neg FA 0/8; demo_dataset: pos 3/3, neg FA 1/5; GMDCSA24: pos 8/14, neg FA 2/8; OmniFall OF-: pos 1/14, neg FA 1/8; UR Fall: pos 3/9, neg FA 0/5; CUHK Avenue: pos 0/0, neg FA 0/8; UCF-Crime: pos 0/0, neg FA 0/8; XD-Violence: pos 0/0, neg FA 0/7