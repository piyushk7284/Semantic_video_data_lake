# Fall: temporal state machine post-filter (UPRIGHT -> rapid DROP -> LYING-STILL)

`rules_fall_ml.event_state` / `scripts/fall_sm.py` (cached coco+pose observations only, hi-res clips; parameters fit on DEV, TEST reported).
An event is kept only if the person was seen upright, reached a lying posture within `drop_max` s of the last upright sample, and then
stayed down (`still_q` of samples, travel <= `travel_max` body heights) for `still_s` s. A person already on the floor when the event
opens (no upright sample before it) is dropped. The set of videos is larger than in `fall_ml.md` (more hi-res negatives now have cached
observations), so the unfiltered rows differ slightly from that file.

## Sensitive operating point (decode hi 0.5; the UI demo path `fall_events.py`)
params `{"drop_max": 3.0, "still_s": 1.0, "still_min_s": 0.0, "still_q": 0.0, "travel_max": 1.5}`

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos |
|---|---|---|---|---|---|---|---|---|
| dev (selection) | 213 | 186 | 179 | 81 | 34 | 0.688 | 0.84 | 29 |
| dev + state machine | 213 | 186 | 140 | 32 | 73 | 0.814 | 0.657 | 15 |
| test | 170 | 205 | 128 | 80 | 43 | 0.615 | 0.749 | 41 |
| test + state machine | 170 | 205 | 102 | 40 | 69 | 0.718 | 0.596 | 23 |

## Shipped operating point (hi 0.8)
params `{"drop_max": 3.0, "still_s": 3.0, "still_min_s": 0.0, "still_q": 0.8, "travel_max": 0.75}`

| split | n_pos | n_neg | tp | fp | fn | precision | recall | fa_videos |
|---|---|---|---|---|---|---|---|---|
| dev (selection) | 213 | 186 | 163 | 18 | 50 | 0.901 | 0.765 | 9 |
| dev + state machine | 213 | 186 | 133 | 10 | 80 | 0.93 | 0.624 | 4 |
| test | 170 | 205 | 111 | 29 | 60 | 0.793 | 0.649 | 19 |
| test + state machine | 170 | 205 | 83 | 15 | 88 | 0.847 | 0.485 | 10 |

Reading: the filter removes 40-45% of the false-alarm videos and lifts precision by 5-10 points, but it costs 12-16 points of recall
(about 15% of the true falls have no observed upright->lying transition: clips that start on the floor, falls toward the camera with the
box still tall, or tracks that break at impact). The remaining false alarms are mostly the synthetic OmniFall "lie down" clips where the
person goes upright -> lying in < 0.3 s, which is indistinguishable from a fall by posture alone. It does not reach the registry bar
(0 false-alarm videos), so scenario 6 stays needs_revalidation.
