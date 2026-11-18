# Fight / aggression: pose model alone vs + S3D cascade vs + audio cue (event-level confirmation)

Candidates = pose-model events (dev: out-of-fold). S3D (Kinetics-400, 8.3 M params, MPS) scores up to 3 x 2.5 s windows per candidate; audio cue = strongest shout/scream/grunt/impact AudioSet group above the clip median inside the event; the head is a logistic regression on (pose p, cues) fit on DEV candidates, threshold picked on DEV; test is held out. Hi-res clips only (all fight clips have audio; the 12 test negatives without audio get cue 0).

| split | impl | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dev(in-sample) | fight: pose model alone | 36 | 48 | 25 | 42 | 59 | 0.373 | 0.298 | 6 | 19.146 | 0.444 |
| test | fight: pose model alone | 20 | 62 | 12 | 19 | 27 | 0.387 | 0.308 | 2 | 10.132 | 0.450 |
| dev(in-sample) | fight: pose + S3D cascade (thr 0.45) | 36 | 48 | 25 | 40 | 59 | 0.385 | 0.298 | 6 | 18.235 | 0.444 |
| test | fight: pose + S3D cascade (thr 0.45) | 20 | 62 | 11 | 17 | 28 | 0.393 | 0.282 | 2 | 9.065 | 0.400 |
| dev(in-sample) | fight: pose + audio cue (thr 0.45) | 36 | 48 | 21 | 27 | 63 | 0.438 | 0.250 | 4 | 12.308 | 0.333 |
| test | fight: pose + audio cue (thr 0.45) | 20 | 62 | 10 | 11 | 29 | 0.476 | 0.256 | 2 | 5.866 | 0.350 |
| dev(in-sample) | fight: pose + S3D + audio (thr 0.4) | 36 | 48 | 24 | 34 | 60 | 0.414 | 0.286 | 5 | 15.499 | 0.417 |
| test | fight: pose + S3D + audio (thr 0.4) | 20 | 62 | 11 | 13 | 28 | 0.458 | 0.282 | 2 | 6.932 | 0.400 |
| dev(in-sample) | aggression: pose model alone | 36 | 48 | 36 | 86 | 48 | 0.295 | 0.429 | 7 | 39.204 | 0.583 |
| test | aggression: pose model alone | 20 | 62 | 16 | 39 | 23 | 0.291 | 0.410 | 5 | 20.796 | 0.550 |
| dev(in-sample) | aggression: pose + S3D cascade (thr 0.45) | 36 | 48 | 36 | 82 | 48 | 0.305 | 0.429 | 7 | 37.381 | 0.583 |
| test | aggression: pose + S3D cascade (thr 0.45) | 20 | 62 | 16 | 38 | 23 | 0.296 | 0.410 | 5 | 20.263 | 0.550 |
| dev(in-sample) | aggression: pose + audio cue (thr 0.4) | 36 | 48 | 36 | 84 | 48 | 0.300 | 0.429 | 7 | 38.293 | 0.583 |
| test | aggression: pose + audio cue (thr 0.4) | 20 | 62 | 16 | 38 | 23 | 0.296 | 0.410 | 5 | 20.263 | 0.550 |
| dev(in-sample) | aggression: pose + S3D + audio (thr 0.45) | 36 | 48 | 33 | 68 | 51 | 0.327 | 0.393 | 6 | 30.999 | 0.528 |
| test | aggression: pose + S3D + audio (thr 0.45) | 20 | 62 | 14 | 30 | 25 | 0.318 | 0.359 | 4 | 15.997 | 0.450 |

fight: pose model alone|test 95% CI: {"precision": [0.19, 0.625], "recall": [0.152, 0.476], "fa_video_rate": [0.0, 0.082]}
fight: pose + S3D cascade (thr 0.45)|test 95% CI: {"precision": [0.19, 0.619], "recall": [0.125, 0.455], "fa_video_rate": [0.0, 0.082]}
fight: pose + audio cue (thr 0.45)|test 95% CI: {"precision": [0.217, 0.765], "recall": [0.103, 0.418], "fa_video_rate": [0.0, 0.082]}
fight: pose + S3D + audio (thr 0.4)|test 95% CI: {"precision": [0.222, 0.708], "recall": [0.119, 0.459], "fa_video_rate": [0.0, 0.082]}
aggression: pose model alone|test 95% CI: {"precision": [0.158, 0.462], "recall": [0.25, 0.586], "fa_video_rate": [0.017, 0.161]}
aggression: pose + S3D cascade (thr 0.45)|test 95% CI: {"precision": [0.162, 0.465], "recall": [0.25, 0.586], "fa_video_rate": [0.017, 0.161]}
aggression: pose + audio cue (thr 0.4)|test 95% CI: {"precision": [0.162, 0.467], "recall": [0.25, 0.586], "fa_video_rate": [0.017, 0.161]}
aggression: pose + S3D + audio (thr 0.45)|test 95% CI: {"precision": [0.159, 0.5], "recall": [0.18, 0.556], "fa_video_rate": [0.015, 0.138]}