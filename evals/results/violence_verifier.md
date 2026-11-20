# Fight / aggression candidates + CLIP verifier (stage 2)

| split | impl | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour |
|---|---|---|---|---|---|---|---|---|---|---|
| dev(in-sample) | fight: model alone | 36 | 48 | 38 | 25 | 46 | 0.603 | 0.452 | 1 | 11.397 |
| test | fight: model alone | 20 | 62 | 12 | 18 | 27 | 0.400 | 0.308 | 2 | 9.598 |
| dev(in-sample) | fight: model + CLIP verifier (thr 0.15, fit on dev) | 36 | 48 | 38 | 24 | 46 | 0.613 | 0.452 | 0 | 10.941 |
| test | fight: model + CLIP verifier (thr 0.15, fit on dev) | 20 | 62 | 12 | 18 | 27 | 0.400 | 0.308 | 2 | 9.598 |
| dev(in-sample) | aggression: model alone | 36 | 48 | 39 | 42 | 45 | 0.481 | 0.464 | 3 | 19.146 |
| test | aggression: model alone | 20 | 62 | 16 | 35 | 23 | 0.314 | 0.410 | 5 | 18.663 |
| dev(in-sample) | aggression: model + CLIP verifier (thr 0.3, fit on dev) | 36 | 48 | 39 | 39 | 45 | 0.500 | 0.464 | 1 | 17.779 |
| test | aggression: model + CLIP verifier (thr 0.3, fit on dev) | 20 | 62 | 16 | 33 | 23 | 0.327 | 0.410 | 5 | 17.597 |

fight: model alone|test 95% CI: {"precision": [0.222, 0.625], "recall": [0.167, 0.465], "fa_video_rate": [0.0, 0.083]}
fight: model alone|test by source: XD-Violence: pos 9/20, neg FA 2/47; CUHK Avenue: pos 0/0, neg FA 0/11; demo_dataset: pos 0/0, neg FA 0/4
fight: model + CLIP verifier (thr 0.15, fit on dev)|test 95% CI: {"precision": [0.222, 0.625], "recall": [0.167, 0.465], "fa_video_rate": [0.0, 0.083]}
fight: model + CLIP verifier (thr 0.15, fit on dev)|test by source: XD-Violence: pos 9/20, neg FA 2/47; CUHK Avenue: pos 0/0, neg FA 0/11; demo_dataset: pos 0/0, neg FA 0/4
aggression: model alone|test 95% CI: {"precision": [0.175, 0.487], "recall": [0.25, 0.587], "fa_video_rate": [0.017, 0.159]}
aggression: model alone|test by source: XD-Violence: pos 11/20, neg FA 5/47; CUHK Avenue: pos 0/0, neg FA 0/11; demo_dataset: pos 0/0, neg FA 0/4
aggression: model + CLIP verifier (thr 0.3, fit on dev)|test 95% CI: {"precision": [0.184, 0.5], "recall": [0.25, 0.587], "fa_video_rate": [0.017, 0.159]}
aggression: model + CLIP verifier (thr 0.3, fit on dev)|test by source: XD-Violence: pos 11/20, neg FA 5/47; CUHK Avenue: pos 0/0, neg FA 0/11; demo_dataset: pos 0/0, neg FA 0/4