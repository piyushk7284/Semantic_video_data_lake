# Rule-only eval: fight extract_dev

impl=v1 cfg={'impl': 'v1'} cap=25 max_duration=40.0; missing obs: 0

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 20 | 25 | 4 | 19 | 21 | 0.174 | 0.160 | 7 | 59.372 | 0.200 |

dev 95% bootstrap CI over videos: {"precision": [0.04, 0.344], "recall": [0.036, 0.312], "fa_video_rate": [0.12, 0.476]}
dev by source: UCF-Crime: pos 1/1, neg FA 4/14; XD-Violence: pos 3/19, neg FA 2/7; CUHK Avenue: pos 0/0, neg FA 1/3; demo_dataset: pos 0/0, neg FA 0/1