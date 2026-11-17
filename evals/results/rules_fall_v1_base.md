# Rule-only eval: fall v1_base

impl=v1 cfg={'impl': 'v1'} cap=40 max_duration=150.0; missing obs: 0

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 40 | 40 | 10 | 12 | 30 | 0.455 | 0.250 | 7 | 33.877 | 0.250 |
| test | 40 | 40 | 14 | 7 | 26 | 0.667 | 0.350 | 3 | 16.190 | 0.350 |

dev by source: CAUCAFall: pos 2/10, neg FA 0/6; demo_dataset: pos 0/2, neg FA 1/2; GMDCSA24: pos 3/10, neg FA 0/6; OmniFall OF-: pos 0/9, neg FA 1/6; UR Fall: pos 5/9, neg FA 3/5; CUHK Avenue: pos 0/0, neg FA 0/5; UCF-Crime: pos 0/0, neg FA 1/5; XD-Violence: pos 0/0, neg FA 1/5
test by source: CAUCAFall: pos 3/10, neg FA 0/5; demo_dataset: pos 3/3, neg FA 1/5; GMDCSA24: pos 5/9, neg FA 1/5; OmniFall OF-: pos 0/9, neg FA 1/5; UR Fall: pos 3/9, neg FA 0/5; CUHK Avenue: pos 0/0, neg FA 0/5; UCF-Crime: pos 0/0, neg FA 0/5; XD-Violence: pos 0/0, neg FA 0/5