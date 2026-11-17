# Rule-only eval: fight ext60_dev

impl=v1 cfg={'impl': 'v1'} cap=60 max_duration=60.0; missing obs: 0

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 32 | 60 | 11 | 30 | 30 | 0.268 | 0.268 | 9 | 31.687 | 0.344 |

dev 95% bootstrap CI over videos: {"precision": [0.146, 0.432], "recall": [0.143, 0.417], "fa_video_rate": [0.068, 0.25]}
dev by source: UCF-Crime: pos 0/2, neg FA 0/29; XD-Violence: pos 11/30, neg FA 9/27; CUHK Avenue: pos 0/0, neg FA 0/3; demo_dataset: pos 0/0, neg FA 0/1