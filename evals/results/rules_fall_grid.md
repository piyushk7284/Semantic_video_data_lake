# Rule-only eval: fall grid

impl=v2 cfg={'impl': 'v2', 'step_jump_bh': 1.0} cap=40 max_duration=150.0; missing obs: 0

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 40 | 40 | 22 | 7 | 18 | 0.759 | 0.550 | 5 | 19.762 | 0.550 |
| test | 40 | 40 | 19 | 10 | 21 | 0.655 | 0.475 | 4 | 23.129 | 0.475 |

dev by source: CAUCAFall: pos 5/10, neg FA 0/6; demo_dataset: pos 2/2, neg FA 0/2; GMDCSA24: pos 9/10, neg FA 0/6; OmniFall OF-: pos 1/9, neg FA 1/6; UR Fall: pos 5/9, neg FA 2/5; CUHK Avenue: pos 0/0, neg FA 0/5; UCF-Crime: pos 0/0, neg FA 1/5; XD-Violence: pos 0/0, neg FA 1/5
test by source: CAUCAFall: pos 5/10, neg FA 0/5; demo_dataset: pos 2/3, neg FA 0/5; GMDCSA24: pos 7/9, neg FA 0/5; OmniFall OF-: pos 0/9, neg FA 1/5; UR Fall: pos 5/9, neg FA 0/5; CUHK Avenue: pos 0/0, neg FA 0/5; UCF-Crime: pos 0/0, neg FA 0/5; XD-Violence: pos 0/0, neg FA 3/5