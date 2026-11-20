# Flags eval: weapon

flag tier; positives: real_cctv_demo (3 clips, coarse windows) vs derived_shooting (UCF/XD event labels, movies, weapon not always visible)

Event-level temporal IoU >= 0.3 on windowed observations (see scripts/eval_flags.py); dev-fit / test-report.

| variant | split | pos_set | n_pos | n_neg | tp | fp | fn | precision | recall | video_hit_recall | fa_videos | fa_per_hour |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BEFORE strict (>=3 hits conf>=.5 >=1s) | dev | all | 32 | 44 | 4 | 77 | 51 | 0.049 | 0.073 | 0.438 | 24 | 71.286 |
| BEFORE strict (>=3 hits conf>=.5 >=1s) | dev | real_cctv_demo | 2 | 44 | 0 | 61 | 2 | 0.000 | 0.000 | 0.500 | 24 | 71.286 |
| BEFORE strict (>=3 hits conf>=.5 >=1s) | dev | derived_shooting | 30 | 44 | 4 | 76 | 49 | 0.050 | 0.075 | 0.433 | 24 | 71.286 |
| BEFORE strict (>=3 hits conf>=.5 >=1s) | test | all | 31 | 45 | 7 | 97 | 50 | 0.067 | 0.123 | 0.516 | 27 | 87.383 |
| BEFORE strict (>=3 hits conf>=.5 >=1s) | test | real_cctv_demo | 1 | 45 | 0 | 74 | 1 | 0.000 | 0.000 | 0.000 | 27 | 87.383 |
| BEFORE strict (>=3 hits conf>=.5 >=1s) | test | derived_shooting | 30 | 45 | 7 | 97 | 49 | 0.067 | 0.125 | 0.533 | 27 | 87.383 |
| BEFORE flag_any (single hit conf>=.6) | dev | all | 32 | 44 | 4 | 218 | 51 | 0.018 | 0.073 | 0.688 | 32 | 171.087 |
| BEFORE flag_any (single hit conf>=.6) | dev | real_cctv_demo | 2 | 44 | 1 | 146 | 1 | 0.007 | 0.500 | 1.000 | 32 | 171.087 |
| BEFORE flag_any (single hit conf>=.6) | dev | derived_shooting | 30 | 44 | 3 | 216 | 50 | 0.014 | 0.057 | 0.667 | 32 | 171.087 |
| BEFORE flag_any (single hit conf>=.6) | test | all | 31 | 45 | 3 | 226 | 54 | 0.013 | 0.053 | 0.645 | 38 | 178.309 |
| BEFORE flag_any (single hit conf>=.6) | test | real_cctv_demo | 1 | 45 | 0 | 152 | 1 | 0.000 | 0.000 | 1.000 | 38 | 178.309 |
| BEFORE flag_any (single hit conf>=.6) | test | derived_shooting | 30 | 45 | 3 | 225 | 53 | 0.013 | 0.054 | 0.633 | 38 | 178.309 |
| AFTER tiered default (possible+probable) | dev | all | 32 | 44 | 6 | 129 | 49 | 0.044 | 0.109 | 0.531 | 27 | 105.741 |
| AFTER tiered default (possible+probable) | dev | real_cctv_demo | 2 | 44 | 0 | 91 | 2 | 0.000 | 0.000 | 1.000 | 27 | 105.741 |
| AFTER tiered default (possible+probable) | dev | derived_shooting | 30 | 44 | 6 | 127 | 47 | 0.045 | 0.113 | 0.500 | 27 | 105.741 |
| AFTER tiered default (possible+probable) | test | all | 31 | 45 | 7 | 124 | 50 | 0.053 | 0.123 | 0.613 | 28 | 103.915 |
| AFTER tiered default (possible+probable) | test | real_cctv_demo | 1 | 45 | 0 | 88 | 1 | 0.000 | 0.000 | 0.000 | 28 | 103.915 |
| AFTER tiered default (possible+probable) | test | derived_shooting | 30 | 45 | 7 | 124 | 49 | 0.053 | 0.125 | 0.633 | 28 | 103.915 |
| AFTER probable tier only | dev | all | 32 | 44 | 3 | 43 | 52 | 0.065 | 0.055 | 0.281 | 16 | 39.207 |
| AFTER probable tier only | dev | real_cctv_demo | 2 | 44 | 0 | 34 | 2 | 0.000 | 0.000 | 0.500 | 16 | 39.207 |
| AFTER probable tier only | dev | derived_shooting | 30 | 44 | 3 | 42 | 50 | 0.067 | 0.057 | 0.267 | 16 | 39.207 |
| AFTER probable tier only | test | all | 31 | 45 | 5 | 43 | 52 | 0.104 | 0.088 | 0.290 | 18 | 40.149 |
| AFTER probable tier only | test | real_cctv_demo | 1 | 45 | 0 | 34 | 1 | 0.000 | 0.000 | 0.000 | 18 | 40.149 |
| AFTER probable tier only | test | derived_shooting | 30 | 45 | 5 | 43 | 51 | 0.104 | 0.089 | 0.300 | 18 | 40.149 |
| AFTER dev-fit {'vote_conf': 0.5, 'single_conf': 0.85, 'min_possible_votes': 3} | dev | all | 32 | 44 | 3 | 52 | 52 | 0.055 | 0.055 | 0.312 | 18 | 45.148 |
| AFTER dev-fit {'vote_conf': 0.5, 'single_conf': 0.85, 'min_possible_votes': 3} | dev | real_cctv_demo | 2 | 44 | 0 | 39 | 2 | 0.000 | 0.000 | 0.500 | 18 | 45.148 |
| AFTER dev-fit {'vote_conf': 0.5, 'single_conf': 0.85, 'min_possible_votes': 3} | dev | derived_shooting | 30 | 44 | 3 | 51 | 50 | 0.056 | 0.057 | 0.300 | 18 | 45.148 |
| AFTER dev-fit {'vote_conf': 0.5, 'single_conf': 0.85, 'min_possible_votes': 3} | test | all | 31 | 45 | 5 | 53 | 52 | 0.086 | 0.088 | 0.387 | 18 | 44.872 |
| AFTER dev-fit {'vote_conf': 0.5, 'single_conf': 0.85, 'min_possible_votes': 3} | test | real_cctv_demo | 1 | 45 | 0 | 38 | 1 | 0.000 | 0.000 | 0.000 | 18 | 44.872 |
| AFTER dev-fit {'vote_conf': 0.5, 'single_conf': 0.85, 'min_possible_votes': 3} | test | derived_shooting | 30 | 45 | 5 | 53 | 51 | 0.086 | 0.089 | 0.400 | 18 | 44.872 |
| loose tiers, no verifier | dev | all | 32 | 44 | 6 | 149 | 49 | 0.039 | 0.109 | 0.625 | 28 | 127.127 |
| loose tiers + CLIP verifier (thr fit on dev, 0 FA videos) | dev | all | 32 | 44 | 0 | 7 | 55 | 0.000 | 0.000 | 0.094 | 0 | 0.000 |
| loose tiers, no verifier | dev | real_cctv_demo | 2 | 44 | 0 | 109 | 2 | 0.000 | 0.000 | 1.000 | 28 | 127.127 |
| loose tiers + CLIP verifier (thr fit on dev, 0 FA videos) | dev | real_cctv_demo | 2 | 44 | 0 | 1 | 2 | 0.000 | 0.000 | 0.500 | 0 | 0.000 |
| loose tiers, no verifier | dev | derived_shooting | 30 | 44 | 6 | 147 | 47 | 0.039 | 0.113 | 0.600 | 28 | 127.127 |
| loose tiers + CLIP verifier (thr fit on dev, 0 FA videos) | dev | derived_shooting | 30 | 44 | 0 | 6 | 53 | 0.000 | 0.000 | 0.067 | 0 | 0.000 |
| loose tiers, no verifier | test | all | 31 | 45 | 8 | 141 | 49 | 0.054 | 0.140 | 0.645 | 30 | 123.989 |
| loose tiers + CLIP verifier (thr fit on dev, 0 FA videos) | test | all | 31 | 45 | 1 | 10 | 56 | 0.091 | 0.018 | 0.161 | 3 | 3.543 |
| loose tiers, no verifier | test | real_cctv_demo | 1 | 45 | 0 | 105 | 1 | 0.000 | 0.000 | 0.000 | 30 | 123.989 |
| loose tiers + CLIP verifier (thr fit on dev, 0 FA videos) | test | real_cctv_demo | 1 | 45 | 0 | 3 | 1 | 0.000 | 0.000 | 0.000 | 3 | 3.543 |
| loose tiers, no verifier | test | derived_shooting | 30 | 45 | 8 | 141 | 48 | 0.054 | 0.143 | 0.667 | 30 | 123.989 |
| loose tiers + CLIP verifier (thr fit on dev, 0 FA videos) | test | derived_shooting | 30 | 45 | 1 | 10 | 55 | 0.091 | 0.018 | 0.167 | 3 | 3.543 |

## Dev-fit grid (weapon tier parameters)

| cfg | dev_fa_videos | dev_video_hit | dev_recall | dev_precision |
|---|---|---|---|---|
| {"vote_conf": 0.5, "single_conf": 0.85, "min_possible_votes": 3} | 18 | 0.312 | 0.055 | 0.055 |
| {"vote_conf": 0.5, "single_conf": 1.01, "min_possible_votes": 3} | 18 | 0.312 | 0.055 | 0.056 |
| {"vote_conf": 0.5, "single_conf": 0.75, "min_possible_votes": 3} | 19 | 0.344 | 0.055 | 0.049 |
| {"vote_conf": 0.5, "single_conf": 0.85, "min_possible_votes": 2} | 21 | 0.469 | 0.055 | 0.034 |
| {"vote_conf": 0.5, "single_conf": 1.01, "min_possible_votes": 2} | 21 | 0.469 | 0.055 | 0.034 |
| {"vote_conf": 0.5, "single_conf": 0.65, "min_possible_votes": 3} | 22 | 0.469 | 0.055 | 0.033 |
| {"vote_conf": 0.5, "single_conf": 0.75, "min_possible_votes": 2} | 22 | 0.469 | 0.055 | 0.033 |
| {"vote_conf": 0.5, "single_conf": 0.65, "min_possible_votes": 2} | 23 | 0.500 | 0.055 | 0.028 |
| {"vote_conf": 0.4, "single_conf": 0.75, "min_possible_votes": 3} | 23 | 0.438 | 0.109 | 0.069 |
| {"vote_conf": 0.4, "single_conf": 0.85, "min_possible_votes": 3} | 23 | 0.438 | 0.109 | 0.072 |
| {"vote_conf": 0.4, "single_conf": 1.01, "min_possible_votes": 3} | 23 | 0.438 | 0.109 | 0.073 |
| {"vote_conf": 0.35, "single_conf": 0.65, "min_possible_votes": 3} | 25 | 0.562 | 0.109 | 0.050 |
| {"vote_conf": 0.4, "single_conf": 0.65, "min_possible_votes": 3} | 25 | 0.500 | 0.109 | 0.056 |
| {"vote_conf": 0.35, "single_conf": 0.75, "min_possible_votes": 3} | 25 | 0.500 | 0.109 | 0.057 |
| {"vote_conf": 0.35, "single_conf": 0.85, "min_possible_votes": 3} | 25 | 0.500 | 0.109 | 0.058 |
| {"vote_conf": 0.35, "single_conf": 1.01, "min_possible_votes": 3} | 25 | 0.500 | 0.109 | 0.059 |
| {"vote_conf": 0.4, "single_conf": 0.65, "min_possible_votes": 2} | 27 | 0.531 | 0.109 | 0.044 |
| {"vote_conf": 0.4, "single_conf": 0.75, "min_possible_votes": 2} | 27 | 0.500 | 0.109 | 0.046 |
| {"vote_conf": 0.4, "single_conf": 0.85, "min_possible_votes": 2} | 27 | 0.500 | 0.109 | 0.046 |
| {"vote_conf": 0.4, "single_conf": 1.01, "min_possible_votes": 2} | 27 | 0.500 | 0.109 | 0.046 |
| {"vote_conf": 0.35, "single_conf": 0.65, "min_possible_votes": 2} | 28 | 0.625 | 0.109 | 0.039 |
| {"vote_conf": 0.35, "single_conf": 0.75, "min_possible_votes": 2} | 28 | 0.594 | 0.109 | 0.039 |
| {"vote_conf": 0.35, "single_conf": 0.85, "min_possible_votes": 2} | 28 | 0.594 | 0.109 | 0.039 |
| {"vote_conf": 0.35, "single_conf": 1.01, "min_possible_votes": 2} | 28 | 0.594 | 0.109 | 0.039 |

**dev_fit_cfg**: `{"vote_conf": 0.5, "single_conf": 0.85, "min_possible_votes": 3}`

**verifier_loose_cfg**: `{"vote_conf": 0.35, "single_conf": 0.65, "min_possible_votes": 2}`

**verifier_flag_thr_fit_on_dev**: `0.8018`

**verdict_test_all_default**: `["28 false-alarm video(s)", "recall 0.12 < 0.5"]`

**demo_clips**: `{"demo_sources/weapon_nashville_church_hall_rifle.mp4": [{"t": [9.0, 9.0], "tier": "possible"}], "demo_sources/weapon_nashville_lobby_rifle.mp4": [{"t": [1.5, 8.5], "tier": "probable"}], "demo_sources/weapon_store_counter_handgun_robbery.mp4": [], "demo_sources/nonweapon_workers_tools_1.mp4": [], "demo_sources/nonweapon_workers_tools_3.mp4": [], "demo_sources/nonweapon_package_delivery_1.mp4": [], "demo_sources/nonweapon_package_delivery_2.mp4": [{"t": [0.0, 1.54], "tier": "probable"}], "demo_sources/nonweapon_retail_occupancy.mp4": [{"t": [9.62, 12.3], "tier": "probable"}, {"t": [39.03, 39.56], "tier": "possible"}, {"t": [41.7, 43.31], "tier": "probable"}, {"t": [51.33, 52.39], "tier": "probable"}], "demo_sources/nonweapon_parking_lot.mp4": [], "demo_sources/nonweapon_night_intrusion_sapol_1.mp4": [], "demo_sources/nonweapon_stranger_near_vehicle.mp4": [], "demo_sources/nonweapon_indoor_fall_staged.mp4": []}`

**clip_demo_clips**: `{"demo_sources/weapon_nashville_church_hall_rifle.mp4": [{"t": [9.0, 9.0], "tier": "possible", "clip": 0.968}], "demo_sources/weapon_nashville_lobby_rifle.mp4": [{"t": [1.5, 9.5], "tier": "probable", "clip": 0.445}], "demo_sources/weapon_store_counter_handgun_robbery.mp4": [], "demo_sources/nonweapon_workers_tools_1.mp4": [], "demo_sources/nonweapon_workers_tools_3.mp4": [], "demo_sources/nonweapon_package_delivery_1.mp4": [], "demo_sources/nonweapon_package_delivery_2.mp4": [{"t": [0.0, 1.54], "tier": "probable", "clip": 0.313}], "demo_sources/nonweapon_retail_occupancy.mp4": [{"t": [9.62, 14.97], "tier": "probable", "clip": 0.52}, {"t": [19.25, 20.85], "tier": "possible", "clip": 0.179}, {"t": [26.2, 27.27], "tier": "possible", "clip": 0.255}, {"t": [39.03, 43.31], "tier": "probable", "clip": 0.691}, {"t": [51.33, 52.39], "tier": "probable", "clip": 0.209}, {"t": [54.53, 56.14], "tier": "possible", "clip": 0.527}], "demo_sources/nonweapon_parking_lot.mp4": [], "demo_sources/nonweapon_night_intrusion_sapol_1.mp4": [], "demo_sources/nonweapon_stranger_near_vehicle.mp4": [], "demo_sources/nonweapon_indoor_fall_staged.mp4": []}`

**clip_best_score_per_video**: `{"dev_neg": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.165, 0.22, 0.229, 0.304, 0.319, 0.324, 0.326, 0.353, 0.373, 0.377, 0.39, 0.403, 0.42, 0.448, 0.453, 0.456, 0.49, 0.51, 0.525, 0.539, 0.56, 0.564, 0.588, 0.658, 0.677, 0.691, 0.722, 0.801], "dev_pos": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.322, 0.37, 0.381, 0.418, 0.445, 0.453, 0.492, 0.506, 0.555, 0.561, 0.596, 0.637, 0.686, 0.692, 0.733, 0.756, 0.797, 0.8, 0.854, 0.953, 0.968, 0.974], "test_neg": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.06, 0.076, 0.247, 0.253, 0.309, 0.31, 0.313, 0.333, 0.356, 0.357, 0.358, 0.379, 0.387, 0.393, 0.411, 0.442, 0.453, 0.483, 0.489, 0.504, 0.516, 0.526, 0.559, 0.568, 0.585, 0.635, 0.691, 0.815, 0.819, 0.934], "test_pos": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.237, 0.372, 0.392, 0.399, 0.424, 0.454, 0.459, 0.558, 0.599, 0.608, 0.64, 0.66, 0.664, 0.715, 0.76, 0.786, 0.802, 0.869, 0.914, 0.97, 0.975, 0.976, 0.994]}`
