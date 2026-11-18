# Fight / aggression: pose-only vs pose + audio (AudioSet tagger), videos with an audio track

Dev = in-sample for the learned models; test is held out. Operating points picked from dev out-of-fold scores. Hi-res clips only; XD-Violence positives and normals (all have audio).

| split | impl | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dev(in-sample) | fight: pose-only (shipped model) | 36 | 43 | 37 | 32 | 47 | 0.536 | 0.440 | 1 | 14.927 | 0.611 |
| dev(in-sample) | fight: pose-only (retrained, same dev videos) | 36 | 43 | 34 | 29 | 50 | 0.540 | 0.405 | 1 | 13.528 | 0.583 |
| dev(in-sample) | fight: pose + audio (AudioSet) | 36 | 43 | 44 | 26 | 40 | 0.629 | 0.524 | 3 | 12.128 | 0.722 |
| dev(in-sample) | aggression: pose-only (shipped model) | 36 | 43 | 39 | 53 | 45 | 0.424 | 0.464 | 3 | 24.723 | 0.583 |
| dev(in-sample) | aggression: pose-only (retrained, same dev videos) | 36 | 43 | 47 | 78 | 37 | 0.376 | 0.560 | 7 | 36.385 | 0.694 |
| dev(in-sample) | aggression: pose + audio (AudioSet) | 36 | 43 | 51 | 64 | 33 | 0.443 | 0.607 | 5 | 29.855 | 0.694 |
| test | fight: pose-only (shipped model) | 20 | 50 | 12 | 19 | 27 | 0.387 | 0.308 | 2 | 11.046 | 0.450 |
| test | fight: pose-only (retrained, same dev videos) | 20 | 50 | 11 | 17 | 28 | 0.393 | 0.282 | 2 | 9.883 | 0.400 |
| test | fight: pose + audio (AudioSet) | 20 | 50 | 10 | 26 | 29 | 0.278 | 0.256 | 4 | 15.115 | 0.400 |
| test | aggression: pose-only (shipped model) | 20 | 50 | 16 | 39 | 23 | 0.291 | 0.410 | 5 | 22.673 | 0.550 |
| test | aggression: pose-only (retrained, same dev videos) | 20 | 50 | 17 | 56 | 22 | 0.233 | 0.436 | 8 | 32.556 | 0.600 |
| test | aggression: pose + audio (AudioSet) | 20 | 50 | 13 | 61 | 26 | 0.176 | 0.333 | 11 | 35.463 | 0.500 |

fight|pose-only (shipped model)|test 95% CI: {"precision": [0.205, 0.636], "recall": [0.162, 0.471], "fa_video_rate": [0.0, 0.098]}
fight|pose-only (retrained, same dev videos)|test 95% CI: {"precision": [0.194, 0.625], "recall": [0.143, 0.452], "fa_video_rate": [0.0, 0.098]}
fight|pose + audio (AudioSet)|test 95% CI: {"precision": [0.121, 0.553], "recall": [0.114, 0.44], "fa_video_rate": [0.019, 0.163]}
aggression|pose-only (shipped model)|test 95% CI: {"precision": [0.162, 0.46], "recall": [0.25, 0.576], "fa_video_rate": [0.02, 0.184]}
aggression|pose-only (retrained, same dev videos)|test 95% CI: {"precision": [0.125, 0.375], "recall": [0.286, 0.607], "fa_video_rate": [0.068, 0.267]}
aggression|pose + audio (AudioSet)|test 95% CI: {"precision": [0.089, 0.294], "recall": [0.191, 0.516], "fa_video_rate": [0.114, 0.333]}