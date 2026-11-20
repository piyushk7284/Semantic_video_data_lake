# Fight / aggression: temporal decode tuning (smoothing, hysteresis, gap, min length)

Grid searched on DEV out-of-fold probabilities; the model weights are unchanged. Test is held out.

| split | impl | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos | fa_per_hour | video_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dev(OOF) | fight: shipped decode | 36 | 48 | 25 | 42 | 59 | 0.373 | 0.298 | 6 | 19.146 | 0.444 |
| test | fight: shipped decode | 20 | 62 | 12 | 19 | 27 | 0.387 | 0.308 | 2 | 10.132 | 0.450 |
| dev(OOF) | fight: tuned decode (dev OOF) | 36 | 48 | 23 | 17 | 61 | 0.575 | 0.274 | 3 | 7.750 | 0.500 |
| test | fight: tuned decode (dev OOF) | 20 | 62 | 10 | 12 | 29 | 0.455 | 0.256 | 2 | 6.399 | 0.350 |
| dev(OOF) | aggression: shipped decode | 36 | 48 | 36 | 86 | 48 | 0.295 | 0.429 | 7 | 39.204 | 0.583 |
| test | aggression: shipped decode | 20 | 62 | 16 | 39 | 23 | 0.291 | 0.410 | 5 | 20.796 | 0.550 |
| dev(OOF) | aggression: tuned decode (dev OOF) | 36 | 48 | 38 | 69 | 46 | 0.355 | 0.452 | 12 | 31.455 | 0.667 |
| test | aggression: tuned decode (dev OOF) | 20 | 62 | 17 | 32 | 22 | 0.347 | 0.436 | 10 | 17.064 | 0.550 |

chosen: `{"fight": {"hi": 0.85, "lo": 0.425, "gap": 4.0, "smooth": 5, "min_len": 2.0, "max_len": 20.0, "pad": 0.5}, "aggression": {"hi": 0.7, "lo": 0.35, "gap": 4.0, "smooth": 5, "min_len": 1.0, "max_len": 12.0, "pad": 0.5}}`