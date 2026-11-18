# Vandalism (54) rule-only eval default

cfg={}; missing obs: 0; coarse video-level positives (UCF train) use the whole clip as the interval.

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|
| dev | 0 | 48 | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 1.976 | - |
| test | 1 | 62 | 1 | 1 | 0 | 0.500 | 1.000 | 1 | 0.737 | 1.000 |

dev by source: CUHK Avenue: pos 0/0, neg FA 0/5; demo_dataset: pos 0/0, neg FA 0/1; XD-Violence: pos 0/0, neg FA 2/42
test by source: demo_sources: pos 1/1, neg FA 0/0; CUHK Avenue: pos 0/0, neg FA 0/11; demo_dataset: pos 0/0, neg FA 0/4; XD-Violence: pos 0/0, neg FA 1/47