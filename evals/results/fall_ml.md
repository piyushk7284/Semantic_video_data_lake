# Fall: learned pose-sequence model vs rule_fall_v2 (same videos)

Model trained on DEV only (grouped 5-fold OOF picks the threshold hi=0.8, lo=0.56); event IoU >= 0.3; dev rows are in-sample for ML (training data), test is held out. Observations: coco+pose 6 fps.

| split | impl | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dev(in-sample) | ML pose-sequence | 244 | 236 | 177 | 24 | 67 | 0.881 | 0.725 | 10 | 14.701 | 0.725 |
| dev(in-sample) | rule_fall_v2 | 244 | 236 | 108 | 52 | 136 | 0.675 | 0.443 | 36 | 31.853 | 0.443 |
| test | ML pose-sequence | 199 | 237 | 128 | 30 | 72 | 0.810 | 0.640 | 18 | 18.606 | 0.643 |
| test | rule_fall_v2 | 199 | 237 | 78 | 37 | 122 | 0.678 | 0.390 | 26 | 22.947 | 0.392 |
| test | ML sensitive (hi 0.5) | 199 | 237 | 145 | 79 | 55 | 0.647 | 0.725 | 43 | 48.996 | 0.729 |
| test | ML precise (hi 0.8, shipped) | 199 | 237 | 128 | 30 | 72 | 0.810 | 0.640 | 18 | 18.606 | 0.643 |
| test | ML box-only (no keypoints) | 199 | 237 | 108 | 27 | 92 | 0.800 | 0.540 | 18 | 16.745 | 0.543 |

ml_test 95% bootstrap CI over videos: {"precision": [0.745, 0.873], "recall": [0.575, 0.707], "fa_video_rate": [0.043, 0.11]}
ml_test by source: CAUCAFall: pos 8/17, neg FA 0/32; demo_dataset: pos 3/3, neg FA 0/5; GMDCSA24: pos 27/31, neg FA 3/41; OmniFall OF-: pos 79/119, neg FA 12/70; UR Fall: pos 11/29, neg FA 0/17; CUHK Avenue: pos 0/0, neg FA 0/11; UCF-Crime: pos 0/0, neg FA 0/33; XD-Violence: pos 0/0, neg FA 3/28
v2_test 95% bootstrap CI over videos: {"precision": [0.577, 0.777], "recall": [0.32, 0.455], "fa_video_rate": [0.072, 0.149]}
v2_test by source: CAUCAFall: pos 8/17, neg FA 3/32; demo_dataset: pos 2/3, neg FA 0/5; GMDCSA24: pos 21/31, neg FA 2/41; OmniFall OF-: pos 35/119, neg FA 9/70; UR Fall: pos 12/29, neg FA 0/17; CUHK Avenue: pos 0/0, neg FA 0/11; UCF-Crime: pos 0/0, neg FA 5/33; XD-Violence: pos 0/0, neg FA 7/28
ml_box_only_test 95% bootstrap CI over videos: {"precision": [0.723, 0.871], "recall": [0.473, 0.608], "fa_video_rate": [0.044, 0.108]}
ml_box_only_test by source: CAUCAFall: pos 9/17, neg FA 0/32; demo_dataset: pos 2/3, neg FA 0/5; GMDCSA24: pos 24/31, neg FA 3/41; OmniFall OF-: pos 63/119, neg FA 10/70; UR Fall: pos 10/29, neg FA 0/17; CUHK Avenue: pos 0/0, neg FA 0/11; UCF-Crime: pos 0/0, neg FA 0/33; XD-Violence: pos 0/0, neg FA 5/28