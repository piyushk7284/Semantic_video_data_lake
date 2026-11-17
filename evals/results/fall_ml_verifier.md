# Fall ML candidates + CLIP verifier (stage 2)

| split | impl | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour |
|---|---|---|---|---|---|---|---|---|---|---|
| dev(in-sample) | ML alone | 244 | 236 | 176 | 23 | 68 | 0.884 | 0.721 | 10 | 14.089 |
| test | ML alone | 199 | 237 | 127 | 29 | 73 | 0.814 | 0.635 | 18 | 17.986 |
| dev(in-sample) | ML + CLIP verifier (thr 0.0, fit on dev) | 244 | 236 | 176 | 23 | 68 | 0.884 | 0.721 | 10 | 14.089 |
| test | ML + CLIP verifier (thr 0.0, fit on dev) | 199 | 237 | 127 | 29 | 73 | 0.814 | 0.635 | 18 | 17.986 |

ML alone|test 95% CI: {"precision": [0.752, 0.871], "recall": [0.566, 0.695], "fa_video_rate": [0.045, 0.111]}
ML + CLIP verifier (thr 0.0, fit on dev)|test 95% CI: {"precision": [0.752, 0.871], "recall": [0.566, 0.695], "fa_video_rate": [0.045, 0.111]}