# Rule-only eval: fall v2_final

impl=v2 cfg={'impl': 'v2'} cap=60 max_duration=150.0; missing obs: 18

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 55 | 55 | 31 | 12 | 24 | 0.721 | 0.564 | 8 | 23.618 | 0.564 |
| test | 55 | 57 | 23 | 14 | 32 | 0.622 | 0.418 | 6 | 23.316 | 0.418 |

dev 95% bootstrap CI over videos: {"precision": [0.545, 0.889], "recall": [0.439, 0.694], "fa_video_rate": [0.056, 0.242]}
dev by source: CAUCAFall: pos 8/15, neg FA 0/9; demo_dataset: pos 2/2, neg FA 0/2; GMDCSA24: pos 12/15, neg FA 1/9; OmniFall OF-: pos 4/14, neg FA 1/9; UR Fall: pos 5/9, neg FA 2/5; CUHK Avenue: pos 0/0, neg FA 0/5; UCF-Crime: pos 0/0, neg FA 2/8; XD-Violence: pos 0/0, neg FA 2/8
test 95% bootstrap CI over videos: {"precision": [0.44, 0.815], "recall": [0.291, 0.549], "fa_video_rate": [0.033, 0.183]}
test by source: CAUCAFall: pos 6/15, neg FA 1/8; demo_dataset: pos 2/3, neg FA 0/5; GMDCSA24: pos 9/14, neg FA 1/8; OmniFall OF-: pos 1/14, neg FA 1/8; UR Fall: pos 5/9, neg FA 0/5; CUHK Avenue: pos 0/0, neg FA 0/8; UCF-Crime: pos 0/0, neg FA 0/8; XD-Violence: pos 0/0, neg FA 3/7