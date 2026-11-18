# Small-object weapon pipeline (scenario 27)

BEFORE = legacy tiered flags (specialist weights on 640-px full frames + COCO persons, `flags.weapon_flags`).
AFTER = `weapon_hr` (pillarbox crop, motion-gated person detection, person-anchored crops, static suppression, per-track voting),
alone ('hr') and OR-ed with the legacy flags ('union'). Flags are FLAGS (tiers possible/probable), before the CLIP verifier.

## Summary

| set | n | legacy flagged | hr flagged | union flagged | legacy flags | hr flags | union flags |
|---|---|---|---|---|---|---|---|
| held-out real CCTV guns (2 clips) | 2 | 0 | 2 | 2 | 0 | 2 | 2 |
| demo weapon positives (3 clips) | 3 | 2 | 2 | 3 | 2 | 3 | 5 |
| derived hi-res 'shooting' positives (movies, weapon not always visible) | 10 | 8 | 0 | 8 | 12 | 0 | 12 |
| negatives: demo non-weapon / hq demo / night / dog | 12 | 2 | 5 | 6 | 4 | 6 | 10 |

Negative footage: 0.15 h. False-alarm videos: legacy 2, hr 5, union 6; flags/hour: legacy 26.7, hr 40.0, union 66.7.

## Per video

| set | video | size | window s | legacy | hr | union | hr s | x realtime | RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| gun_clip | cctv_gun_1.mp4 | 1280x720 | 4.0 | 0 (-) | 1 (p) HIT | 1 (p) HIT | 2.46 | 0.61 | 717 |
| gun_clip | cctv_gun_2.mp4 | 1280x720 | 3.0 | 0 (-) | 1 (p) HIT | 1 (p) HIT | 2.23 | 0.74 | 720 |
| demo_pos | weapon_nashville_church_hall_rifle.mp4 | 1280x720 | 18.0 | 1 (p) HIT | 0 (-) | 1 (p) HIT | 6.69 | 0.37 | 768 |
| demo_pos | weapon_nashville_lobby_rifle.mp4 | 1280x720 | 10.0 | 1 (p) HIT | 2 (p) HIT | 3 (p) HIT | 7.12 | 0.71 | 768 |
| demo_pos | weapon_store_counter_handgun_robbery.mp4 | 600x360 | 12.0 | 0 (-) | 1 (p) HIT | 1 (p) HIT | 8.4 | 0.70 | 768 |
| derived_pos | Bad.Boys.1995___01-11-55_01-12-40_label_G- | 640x346 | 30.0 | 0 (-) | 0 (-) | 0 (-) | 17.0 | 0.57 | 768 |
| derived_pos | Bullet.in.the.Head.1990___01-45-21_01-46-2 | 640x338 | 12.2 | 0 (-) | 0 (-) | 0 (-) | 11.88 | 0.97 | 768 |
| derived_pos | City.of.God.2002___01-52-20_01-54-32_label | 640x346 | 27.0 | 2 (p) HIT | 0 (-) | 2 (p) HIT | 28.57 | 1.06 | 768 |
| derived_pos | Love.Death.and.Robots.S01E10___0-01-00_0-0 | 640x360 | 30.0 | 1 (p) HIT | 0 (-) | 1 (p) HIT | 19.09 | 0.64 | 768 |
| derived_pos | Sin.City.2005___0-10-40_0-11-40_label_B2-0 | 640x346 | 28.1 | 1 (p) HIT | 0 (-) | 1 (p) HIT | 22.38 | 0.80 | 768 |
| derived_pos | Sin.City.2005___0-29-34_0-29-56_label_B2-0 | 640x346 | 14.5 | 1 (p) HIT | 0 (-) | 1 (p) HIT | 7.48 | 0.52 | 768 |
| derived_pos | Sin.City.2005___01-51-59_01-52-29_label_B2 | 640x346 | 27.5 | 2 (p) HIT | 0 (-) | 2 (p) HIT | 20.35 | 0.74 | 768 |
| derived_pos | The.Hurt.Locker.2008___01-02-10_01-03-55_l | 640x360 | 30.0 | 2 (p) HIT | 0 (-) | 2 (p) HIT | 16.87 | 0.56 | 768 |
| derived_pos | Tropa.de.Elite.2.2010___01-33-01_01-33-30_ | 640x360 | 13.1 | 1 (p) HIT | 0 (-) | 1 (p) HIT | 12.12 | 0.93 | 768 |
| derived_pos | v_CLFYvG6MsZU___00-02-16_00-05-06_label_B2 | 640x360 | 30.0 | 2 (p) HIT | 0 (-) | 2 (p) HIT | 15.56 | 0.52 | 768 |
| neg_demo | bolt-detection.mp4 | 1024x576 | 45.0 | 0 (-) | 0 (-) | 0 (-) | 11.59 | 0.26 | 768 |
| neg_demo | bolt-multi-size-detection.mp4 | 1920x1080 | 45.0 | 0 (-) | 0 (-) | 0 (-) | 18.78 | 0.42 | 768 |
| neg_demo | chemical-fire-smoke.mp4 | 1344x768 | 45.0 | 0 (-) | 0 (-) | 0 (-) | 2.86 | 0.06 | 768 |
| neg_demo | nonweapon_indoor_fall_staged.mp4 | 1280x720 | 45.0 | 0 (-) | 2 (p) | 2 (p) | 6.47 | 0.14 | 768 |
| neg_demo | nonweapon_night_intrusion_sapol_1.mp4 | 1280x720 | 45.0 | 0 (-) | 1 (p) | 1 (p) | 20.43 | 0.45 | 768 |
| neg_demo | nonweapon_package_delivery_1.mp4 | 1920x1080 | 45.0 | 0 (-) | 1 (p) | 1 (p) | 6.87 | 0.15 | 768 |
| neg_demo | nonweapon_package_delivery_2.mp4 | 1920x1072 | 45.0 | 1 (p) | 1 (p) | 2 (p) | 13.91 | 0.31 | 768 |
| neg_demo | nonweapon_parking_lot.mp4 | 1280x720 | 45.0 | 0 (-) | 0 (-) | 0 (-) | 61.92 | 1.38 | 768 |
| neg_demo | nonweapon_retail_occupancy.mp4 | 1270x720 | 45.0 | 3 (p) | 0 (-) | 3 (p) | 87.97 | 1.95 | 768 |
| neg_demo | nonweapon_stranger_near_vehicle.mp4 | 1280x720 | 45.0 | 0 (-) | 0 (-) | 0 (-) | 24.92 | 0.55 | 768 |
| neg_demo | nonweapon_workers_tools_1.mp4 | 1920x1080 | 45.0 | 0 (-) | 0 (-) | 0 (-) | 5.98 | 0.13 | 768 |
| neg_demo | nonweapon_workers_tools_3.mp4 | 1920x1080 | 45.0 | 0 (-) | 1 (p) | 1 (p) | 11.08 | 0.25 | 768 |
