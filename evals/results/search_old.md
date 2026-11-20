# Search eval

53 queries, k=10, min_relevance=50.0, splits=dev,test

| metric | value |
|---|---|
| p_at_1 | 0.208 |
| p_at_5 | 0.186 |
| p_at_k | 0.184 |
| recall | 0.245 |
| fragmentation_mean | 1.545 |
| fragmentation_median | 1.000 |
| latency_ms_p50 | 13.219 |
| latency_ms_p95 | 69.551 |
| peak_rss_mb | 1512 |

Clip durations (s): n=36, p10=0.000, p25=0.200, p50=1.200, p75=5.250, p90=17.400, share_lt_short=0.611, share_zero=0.194, short=2.000

Display durations after pad/min-length (s): n=36, p10=0.600, p25=0.800, p50=1.800, p75=5.850, p90=18.000, share_lt_short=0.583, share_zero=0.000, short=2.000

## Per query

| video | query | n_results | p_at_1 | p_at_5 | recall | frag_mean |
|---|---|---|---|---|---|---|
| demo_dataset/occupancy_retail__wikimedia_1.mp4 | a person walking | 3 | 1.000 | 1.000 | 1.000 | 3.000 |
| demo_dataset/protest_rally__wikimedia_1.mp4 | a person walking | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| demo_dataset/protest_rally__wikimedia_2.mp4 | a person walking | 1 | 1.000 | 1.000 | 1.000 | - |
| eval_data/mot17/MOT17-02.mp4 | a person walking | 1 | 1.000 | 1.000 | 1.000 | - |
| eval_data/mot17/MOT17-04.mp4 | a person walking | 2 | 1.000 | 1.000 | 1.000 | 2.000 |
| eval_data/mot17/MOT17-09.mp4 | a person walking | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| test_dataset/06_explosions/Explosion008_x264.mp4 | There are many vehicles driving on the road. | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| test_dataset/06_explosions/Explosion008_x264.mp4 | A car exploded, a large amount of dust and smoke spread, and the screen shook and flickered. | 0 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion010_x264.mp4 | An explosion occurred in the distance, accompanied by a large amount of smoke and fire. | 3 | 0.000 | 0.333 | 1.000 | 2.000 |
| test_dataset/06_explosions/Explosion010_x264.mp4 | There is a fire in the distance with a lot of smoke. | 3 | 1.000 | 0.667 | 1.000 | 2.000 |
| test_dataset/06_explosions/Explosion011_x264.mp4 | A large number of vehicles and pedestrians are driving and moving. | 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| test_dataset/06_explosions/Explosion011_x264.mp4 | A person on the back seat of a motorcycle threw a white object towards a bus and left. | 4 | 1.000 | 0.250 | 1.000 | 1.000 |
| test_dataset/06_explosions/Explosion011_x264.mp4 | The white thing emits a lot of white smoke after hitting the bus. | 0 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion013_x264.mp4 | A tanker truck drove into the gas station, and next to it was a man in white with a red hat. | 6 | 1.000 | 0.400 | 1.000 | 2.000 |
| test_dataset/06_explosions/Explosion013_x264.mp4 | A man in red got off the tanker and looked at it before returning to the tanker. | 0 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion013_x264.mp4 | The oil tanker reversed and then drove forward for a distance and stopped. | 0 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion013_x264.mp4 | The man in red got out of the car and left. | 6 | 0.000 | 0.200 | 1.000 | 1.000 |
| test_dataset/06_explosions/Explosion013_x264.mp4 | The man in white got on top of the oil tanker. | 0 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion013_x264.mp4 | The oil tanker suddenly caught fire. The man in white fell out of the car with fire on his body and rolled on the ground. | 0 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion013_x264.mp4 | A pipe sprayed fire several times. | 0 | 0.000 | 0.000 | 0.000 | - |
| demo_dataset/fall_staged__gmdcsa24_1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| demo_dataset/fall_staged__gmdcsa24_2.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| demo_dataset/fall_staged__gmdcsa24_3.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-01-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-02-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-03-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-04-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-05-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-06-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-07-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-08-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-09-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-10-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-11-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-12-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-13-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-14-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-15-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-16-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-17-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-18-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-19-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-20-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-21-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-22-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-23-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-24-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-25-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-26-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-27-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-28-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-29-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-30-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
