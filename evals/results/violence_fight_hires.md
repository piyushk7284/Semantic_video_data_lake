# Fight / aggression: learned pose-interaction model vs the old rule (same videos)

Model fit on DEV only (grouped 5-fold OOF picks the operating points); event IoU >= 0.3; dev rows are in-sample, test is held out. Observations: coco+pose at 6 fps (`obs_shared`). Rule/model only, no CLIP verifier.

| split | impl | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dev(in-sample) | learned model, fight op.pt | 36 | 48 | 37 | 32 | 47 | 0.536 | 0.440 | 1 | 14.588 | 0.611 |
| dev(in-sample) | learned model, aggression op.pt | 36 | 48 | 39 | 53 | 45 | 0.424 | 0.464 | 3 | 24.161 | 0.583 |
| dev(in-sample) | old rule (rules_fight.py: motion burst + pose) | 36 | 48 | 23 | 174 | 61 | 0.117 | 0.274 | 22 | 79.320 | 0.361 |
| test | learned model, fight op.pt | 20 | 62 | 12 | 19 | 27 | 0.387 | 0.308 | 2 | 10.132 | 0.450 |
| test | learned model, aggression op.pt | 20 | 62 | 16 | 39 | 23 | 0.291 | 0.410 | 5 | 20.796 | 0.550 |
| test | old rule (rules_fight.py: motion burst + pose) | 20 | 62 | 9 | 123 | 30 | 0.068 | 0.231 | 29 | 65.589 | 0.350 |

fight_test 95% bootstrap CI over videos: {"precision": [0.19, 0.625], "recall": [0.152, 0.476], "fa_video_rate": [0.0, 0.082]}
fight_test by source: XD-Violence: pos 9/20, neg FA 2/47; CUHK Avenue: pos 0/0, neg FA 0/11; demo_dataset: pos 0/0, neg FA 0/4
aggression_test 95% bootstrap CI over videos: {"precision": [0.158, 0.462], "recall": [0.25, 0.586], "fa_video_rate": [0.017, 0.161]}
aggression_test by source: XD-Violence: pos 11/20, neg FA 5/47; CUHK Avenue: pos 0/0, neg FA 0/11; demo_dataset: pos 0/0, neg FA 0/4
old_rule_test 95% bootstrap CI over videos: {"precision": [0.023, 0.121], "recall": [0.095, 0.4], "fa_video_rate": [0.339, 0.6]}
old_rule_test by source: XD-Violence: pos 7/20, neg FA 29/47; CUHK Avenue: pos 0/0, neg FA 0/11; demo_dataset: pos 0/0, neg FA 0/4