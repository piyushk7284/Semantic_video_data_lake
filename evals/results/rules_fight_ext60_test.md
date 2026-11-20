# Rule-only eval: fight ext60_test

impl=v1 cfg={'impl': 'v1'} cap=60 max_duration=60.0; missing obs: 0

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 28 | 60 | 7 | 24 | 35 | 0.226 | 0.167 | 8 | 27.324 | 0.250 |

test 95% bootstrap CI over videos: {"precision": [0.083, 0.4], "recall": [0.058, 0.308], "fa_video_rate": [0.053, 0.224]}
test by source: UCF-Crime: pos 0/2, neg FA 1/27; XD-Violence: pos 7/26, neg FA 7/22; CUHK Avenue: pos 0/0, neg FA 0/10; demo_dataset: pos 0/0, neg FA 0/1