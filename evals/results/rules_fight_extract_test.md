# Rule-only eval: fight extract_test

impl=v1 cfg={'impl': 'v1'} cap=25 max_duration=40.0; missing obs: 0

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 14 | 25 | 2 | 20 | 18 | 0.091 | 0.100 | 10 | 79.841 | 0.143 |

test 95% bootstrap CI over videos: {"precision": [0.0, 0.227], "recall": [0.0, 0.269], "fa_video_rate": [0.214, 0.577]}
test by source: XD-Violence: pos 2/14, neg FA 6/7; CUHK Avenue: pos 0/0, neg FA 2/4; demo_dataset: pos 0/0, neg FA 0/1; UCF-Crime: pos 0/0, neg FA 2/13