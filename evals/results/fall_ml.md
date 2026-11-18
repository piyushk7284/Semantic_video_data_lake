# Fall: learned pose-sequence model vs rule_fall_v2 (same videos)

Model trained on DEV only (grouped 5-fold OOF picks the threshold hi=0.8, lo=0.56); event IoU >= 0.3; dev rows are in-sample for ML (training data), test is held out. Observations: coco+pose 6 fps.

| split | impl | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dev(in-sample) | ML pose-sequence | 213 | 171 | 163 | 17 | 50 | 0.906 | 0.765 | 8 | 14.888 | 0.765 |
| dev(in-sample) | rule_fall_v2 | 213 | 171 | 99 | 33 | 114 | 0.750 | 0.465 | 19 | 28.900 | 0.465 |
| test | ML pose-sequence | 170 | 181 | 111 | 26 | 60 | 0.810 | 0.649 | 16 | 21.776 | 0.653 |
| test | rule_fall_v2 | 170 | 181 | 66 | 33 | 105 | 0.667 | 0.386 | 23 | 27.639 | 0.388 |
| test | ML sensitive (hi 0.5) | 170 | 181 | 128 | 65 | 43 | 0.663 | 0.749 | 33 | 54.440 | 0.753 |
| test | ML precise (hi 0.8, shipped) | 170 | 181 | 111 | 26 | 60 | 0.810 | 0.649 | 16 | 21.776 | 0.653 |
| test | ML box-only (no keypoints) | 170 | 181 | 99 | 34 | 72 | 0.744 | 0.579 | 20 | 28.476 | 0.582 |

ml_test 95% bootstrap CI over videos: {"precision": [0.747, 0.871], "recall": [0.579, 0.721], "fa_video_rate": [0.051, 0.134]}
ml_test by source: CAUCAFall: pos 10/17, neg FA 1/32; demo_dataset: pos 2/3, neg FA 0/5; GMDCSA24: pos 27/31, neg FA 1/41; OmniFall OF-: pos 72/119, neg FA 12/70; CUHK Avenue: pos 0/0, neg FA 0/11; XD-Violence: pos 0/0, neg FA 2/22
v2_test 95% bootstrap CI over videos: {"precision": [0.553, 0.777], "recall": [0.315, 0.459], "fa_video_rate": [0.082, 0.175]}
v2_test by source: CAUCAFall: pos 8/17, neg FA 3/32; demo_dataset: pos 2/3, neg FA 0/5; GMDCSA24: pos 21/31, neg FA 2/41; OmniFall OF-: pos 35/119, neg FA 9/70; CUHK Avenue: pos 0/0, neg FA 0/11; XD-Violence: pos 0/0, neg FA 9/22
ml_box_only_test 95% bootstrap CI over videos: {"precision": [0.657, 0.825], "recall": [0.508, 0.648], "fa_video_rate": [0.066, 0.158]}
ml_box_only_test by source: CAUCAFall: pos 8/17, neg FA 1/32; demo_dataset: pos 2/3, neg FA 0/5; GMDCSA24: pos 22/31, neg FA 3/41; OmniFall OF-: pos 67/119, neg FA 10/70; CUHK Avenue: pos 0/0, neg FA 0/11; XD-Violence: pos 0/0, neg FA 6/22