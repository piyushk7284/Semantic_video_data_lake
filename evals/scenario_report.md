# Scenario detection + VLM verification report

Generated 2026-11-15 21:28 (first 90s of each clip).

> No ground-truth labels. 'pos' = clip plausibly contains the scenario (not frame-annotated); results are rule-fire / VLM-verdict counts, not precision/recall.

| # | Scenario | Status | Clip | Role | Cands | Top candidate | VLM verdicts | Evidence |
|--|--|--|--|--|--|--|--|--|
| 43 | Forklift/machine collision risk alerts | proxy | forklift_accident__yt_1.mp4 (from demo_dataset manifest) | pos | 0 | - | - | - |
| 43 | Forklift/machine collision risk alerts | proxy | forklift_overload__mendeley_1.mp4 (from demo_dataset manifest) | pos | 0 | - | - | - |
| 43 | Forklift/machine collision risk alerts | proxy | forklift_overload__mendeley_2.mp4 (from demo_dataset manifest) | pos | 1 | 4.32-6.24s s=0.5: person within 0.000 of truck and not receding | no(0.9) No person near moving forklift or machine in frame | forklift_overload__mendeley_2_s43_432_sheet.jpg |
| 32 | Speeding vehicle detection | proxy | highway_traffic__tmrqld_1.mp4 (from demo_dataset manifest) | pos | 0 | - | - | - |
| 35 | Vehicle type classification (car, truck, bike, EV) | implemented | highway_traffic__tmrqld_1.mp4 (from demo_dataset manifest) | pos | 5 | 25.92-50.4s s=0.6: COCO class 'car' | yes(0.9) Highlighted object is a clearly visible vehicle, c; yes(0.9) Object appears to be a car, consistent with COCO c | highway_traffic__tmrqld_1_s35_2592_sheet.jpg |
| 19 | Intrusion alert during night mode | implemented | night_intrusion__sapol_1.mp4 (from demo_dataset manifest) | pos | 1 | 1.5-5.0s s=0.45: person active in low-light scene (no ROI configured) | no(0.9) No clear unauthorized person detected in dark scen | night_intrusion__sapol_1_s19_150_sheet.jpg |
| 28 | Suspicious loitering alert | implemented | night_intrusion__sapol_1.mp4 (from demo_dataset manifest) | pos | 0 | - | - | - |
| 3 | Stranger alert (unknown person entry) | proxy | night_intrusion__sapol_2.mp4 (from demo_dataset manifest) | pos | 1 | 2.01-8.53s s=0.4: new person entered after 2s empty scene | yes(0.9) Person appears unstaffed, entering at night, not m | night_intrusion__sapol_2_s3_200_sheet.jpg |
| 4 | Door/Window open detection | implemented | night_intrusion__sapol_2.mp4 (from demo_dataset manifest) | pos | 1 | 3.52-7.02s s=0.45: ROI changed vs. baseline (mean abs diff 59) | yes(0.9) Door visibly open in later frames, contrasted with | night_intrusion__sapol_2_s4_352_sheet.jpg |
| 19 | Intrusion alert during night mode | implemented | night_intrusion__sapol_2.mp4 (from demo_dataset manifest) | pos | 1 | 2.01-8.53s s=0.45: person active in low-light scene (no ROI configured) | yes(0.9) Person visible in night scene, appears unauthorize | night_intrusion__sapol_2_s19_200_sheet.jpg |
| 3 | Stranger alert (unknown person entry) | proxy | night_intrusion__sapol_3.mp4 (from demo_dataset manifest) | pos | 1 | 1.92-5.76s s=0.4: new person entered after 2s empty scene | yes(0.9) Person in white gear, not staff uniform, entering  | night_intrusion__sapol_3_s3_192_sheet.jpg |
| 19 | Intrusion alert during night mode | implemented | night_intrusion__sapol_3.mp4 (from demo_dataset manifest) | pos | 3 | 1.92-5.76s s=0.45: person active in low-light scene (no ROI configured) | yes(0.9) Person visible in low-light, moving suspiciously i; no(1.0) No person detected; scene static, no movement or i | night_intrusion__sapol_3_s19_192_sheet.jpg |
| 3 | Stranger alert (unknown person entry) | proxy | night_intrusion__sapol_4.mp4 (from demo_dataset manifest) | pos | 0 | - | - | - |
| 4 | Door/Window open detection | implemented | night_intrusion__sapol_4.mp4 (from demo_dataset manifest) | pos | 1 | 2.0-7.0s s=0.45: ROI changed vs. baseline (mean abs diff 63) | yes(0.9) Door appears open at t=4.0s, closed at t=0.0s | night_intrusion__sapol_4_s4_200_sheet.jpg |
| 19 | Intrusion alert during night mode | implemented | night_intrusion__sapol_4.mp4 (from demo_dataset manifest) | pos | 3 | 8.0-31.0s s=0.45: person active in low-light scene (no ROI configured) | yes(0.9) Two figures appear suspiciously near entrance, one; yes(0.9) Two individuals appear to be forcibly removing ite | night_intrusion__sapol_4_s19_800_sheet.jpg |
| 19 | Intrusion alert during night mode | implemented | night_intrusion__sapol_5.mp4 (from demo_dataset manifest) | pos | 2 | 1.6-11.73s s=0.45: person active in low-light scene (no ROI configured) | yes(0.9) Person visible in dark scene, appears unauthorized; yes(0.9) Person visible in dark scene, appears to be intrud | night_intrusion__sapol_5_s19_160_sheet.jpg |
| 19 | Intrusion alert during night mode | implemented | night_intrusion__wikimedia_1.mp4 (from demo_dataset manifest) | pos | 1 | 0.0-4.8s s=0.45: person active in low-light scene (no ROI configured) | yes(0.9) Person present at night near vehicle, consistent w | night_intrusion__wikimedia_1_s19_0_sheet.jpg |
| 26 | Intrusion detection (perimeter breach) | implemented | night_intrusion__wikimedia_1.mp4 (from demo_dataset manifest) | pos | 1 | 0.0-4.8s s=0.35: person present (no ROI/line configured: any person counts) | no(0.9) Person not visibly crossing or climbing over any b | night_intrusion__wikimedia_1_s26_0_sheet.jpg |
| 28 | Suspicious loitering alert | implemented | night_intrusion__wikimedia_1.mp4 (from demo_dataset manifest) | pos | 0 | - | - | - |
| 20 | Smart occupancy monitoring (who is home, where) | implemented | occupancy_retail__wikimedia_1.mp4 (from demo_dataset manifest) | pos | 1 | 0.0-89.82s s=0.767: 11 persons at peak (mean 7.3) | yes(1.0) Multiple people clearly visible in all frames, roo | occupancy_retail__wikimedia_1_s20_0_sheet.jpg |
| 34 | Parking space occupancy detection | implemented | parking_lot__yt_1.mp4 (from demo_dataset manifest) | pos | 1 | 0.0-68.5s s=0.6: 13 stationary vehicles | yes(1.0) Numerous parked vehicles clearly visible across al | parking_lot__yt_1_s34_0_sheet.jpg |
| 35 | Vehicle type classification (car, truck, bike, EV) | implemented | parking_lot__yt_1.mp4 (from demo_dataset manifest) | pos | 5 | 0.0-68.5s s=0.6: COCO class 'car' | yes(0.9) Silver car clearly visible in frame; yes(0.9) Highlighted object is clearly a car in parking lot | parking_lot__yt_1_s35_0_sheet.jpg |
| 37 | Glass-breaking sound detection | proxy | pet_glass_break__furbo_1.mp4 (from demo_dataset manifest) | pos | 0 | - | - | - |
| 28 | Suspicious loitering alert | implemented | stranger_near_vehicle__ring_1.mp4 (from demo_dataset manifest) | pos | 0 | - | - | - |
| 42 | Unsafe worker behavior detection | proxy | unsafe_worker__mendeley_1.mp4 (from demo_dataset manifest) | pos | 1 | 7.25-7.73s s=0.5: person within 0.011 of truck and not receding | no(0.9) No worker visible; no unsafe activity evident | unsafe_worker__mendeley_1_s42_725_sheet.jpg |
| 42 | Unsafe worker behavior detection | proxy | unsafe_worker__mendeley_2.mp4 (from demo_dataset manifest) | pos | 0 | - | - | - |
| 42 | Unsafe worker behavior detection | proxy | unsafe_worker__mendeley_3.mp4 (from demo_dataset manifest) | pos | 0 | - | - | - |
| 42 | Unsafe worker behavior detection | proxy | unsafe_worker__mendeley_4.mp4 (from demo_dataset manifest) | pos | 0 | - | - | - |
| 16 | Child unattended near balcony/window | proxy | child-balcony-risk.mp4 | pos | 5 | 0.0-9.51s s=0.3: person present 9.5s (no ROI configured: whole frame) | no(0.9) No child visible; only adults near balcony edge.; no(0.9) No clearly visible toddler alone near balcony edge | child-balcony-risk_s16_0_sheet.jpg |
| 18 | Elderly wandering at night | proxy | elderly-wandering-night.mp4 | pos | 2 | 9.0-53.01s s=0.647: night, 44s moving, path 0.5 frames, net 0.11 | no(0.1) No elderly person visible; scene appears outdoor a; no(0.1) No elderly person visible; children present in fra | elderly-wandering-night_s18_900_sheet.jpg |
| 29 | Abandoned object detection (bag/package) | implemented | highway_traffic_monitoring_1080p.mp4 (benign control) | neg | 0 | - | - | - |
| 32 | Speeding vehicle detection | proxy | highway_traffic_monitoring_1080p.mp4 (no ground-truth speeders; uncalibrated) | pos | 0 | - | - | - |
| 33 | Wrong-way driving detection | proxy | highway_traffic_monitoring_1080p.mp4 (no known wrong-way event) | pos | 3 | 21.0-25.5s s=0.3: moves against dominant traffic flow (inferred) | yes(0.9) Yellow cement mixer moving against traffic flow; yes(1.0) Multiple vehicles clearly visible on road, moving  | highway_traffic_monitoring_1080p_s33_2100_sheet.jpg |
| 19 | Intrusion alert during night mode | implemented | night-intruder.mp4 | pos | 3 | 4.0-22.52s s=0.45: person active in low-light scene (no ROI configured) | yes(0.9) Person visible in low-light, moving, appears unaut; yes(0.9) Person visible in dark scene, appears to be intrud | night-intruder_s19_400_sheet.jpg |
| 19 | Intrusion alert during night mode | implemented | night-mode-intrusion.mp4 | pos | 3 | 4.0-22.52s s=0.45: person active in low-light scene (no ROI configured) | yes(0.9) Person visible in low-light, moving through dark s; yes(0.9) Person visible in low-light, active, appears unaut | night-mode-intrusion_s19_400_sheet.jpg |
| 31 | ANPR (automatic number plate recognition) | proxy | parking_lot_perimeter_cctv_1080p.mp4 (plates probably too small at 1080p wide-angle) | pos | 0 | - | - | - |
| 34 | Parking space occupancy detection | implemented | parking_lot_perimeter_cctv_1080p.mp4 | pos | 1 | 0.0-90.0s s=0.6: 38 stationary vehicles | yes(1.0) All vehicles clearly parked in designated spaces. | parking_lot_perimeter_cctv_1080p_s34_0_sheet.jpg |
| 26 | Intrusion detection (perimeter breach) | implemented | restricted-zone-intrusion.mp4 (no ROI configured) | pos | 5 | 4.0-9.01s s=0.35: person present (no ROI/line configured: any person counts) | yes(0.9) Person walks on marked floor with yellow-black str; yes(0.9) Persons are within marked yellow-black striped per | restricted-zone-intrusion_s26_400_sheet.jpg |
| 28 | Suspicious loitering alert | implemented | retail-aisle-loitering.mp4 | pos | 0 | - | - | - |
| 11 | Smoke/fire detection in kitchen | implemented | street_pedestrians_1080p.mp4 (benign control) | neg | 0 | - | - | - |
| 19 | Intrusion alert during night mode | implemented | street_pedestrians_1080p.mp4 (benign control) | neg | 0 | - | - | - |
| 28 | Suspicious loitering alert | implemented | street_pedestrians_1080p.mp4 (benign control) | neg | 0 | - | - | - |
| 39 | Crowd density monitoring (stampede risk) | implemented | street_pedestrians_1080p.mp4 (11s clip) | pos | 0 | - | - | - |
| 35 | Vehicle type classification (car, truck, bike, EV) | implemented | traffic_intersection_dense_1080p.mp4 | pos | 5 | 0.0-76.5s s=0.6: COCO class 'car' | yes(1.0) Highlighted object is clearly a car on road.; yes(1.0) Silver car clearly visible on road, consistent wit | traffic_intersection_dense_1080p_s35_0_sheet.jpg |
| 25 | Safety gear detection in labs/indoor factories | implemented | worker-zone-detection.mp4 (unknown whether workers lack PPE) | pos | 4 | 4.0-9.01s s=0.5: no helmet detected on person in 11 samples | no(1.0) Person wears helmet and high-visibility vest in al; no(1.0) All individuals wear helmets and vests in each fra | worker-zone-detection_s25_400_sheet.jpg |
| 41 | PPE compliance (helmets, gloves, vests) | implemented | worker-zone-detection.mp4 (unknown whether workers lack PPE) | pos | 4 | 4.0-9.01s s=0.5: no helmet detected on person in 11 samples | no(1.0) Worker consistently wears helmet and vest in all f; no(1.0) All workers wearing helmets and vests in frames. | worker-zone-detection_s41_400_sheet.jpg |
| 42 | Unsafe worker behavior detection | proxy | worker-zone-detection.mp4 | pos | 0 | - | - | - |
| 43 | Forklift/machine collision risk alerts | proxy | worker-zone-detection.mp4 (no forklift confirmed) | pos | 0 | - | - | - |
| 29 | Abandoned object detection (bag/package) | implemented | 1080p_abandoned_package_4min.mp4 | pos | 0 | - | - | - |
| 30 | Crowd aggression detection | proxy | 1080p_street_fight_4min.mp4 | pos | 0 | - | - | - |
| 11 | Smoke/fire detection in kitchen | implemented | chemical-fire-smoke.mp4 | pos | 1 | 0.0-2.5s s=0.683: fire detected in 6 samples (max conf 0.68) | yes(0.9) Visible fire and smoke in both frames, consistent  | chemical-fire-smoke_s11_0_sheet.jpg |
| 20 | Smart occupancy monitoring (who is home, where) | implemented | classroom.mp4 | pos | 1 | 0.0-32.5s s=0.567: 5 persons at peak (mean 4.0) | yes(1.0) Five people clearly visible in each frame, room is | classroom_s20_0_sheet.jpg |
| 23 | People counting for co-working spaces | implemented | classroom.mp4 | pos | 1 | 0.0-32.5s s=0.567: 5 persons at peak (mean 4.0) | yes(1.0) Five people clearly visible in each frame. | classroom_s23_0_sheet.jpg |
| 27 | Weapon detection (knife/gun) | implemented | classroom.mp4 (benign control) | neg | 0 | - | - | - |
| 41 | PPE compliance (helmets, gloves, vests) | implemented | classroom.mp4 (benign control) | neg | 0 | - | - | - |
| 45 | Smoke/fire at construction site | implemented | fire-and-smoke-forest.mp4 (forest fire, not a construction site) | pos | 1 | 0.0-15.5s s=0.968: fire/smoke detected in 26 samples (max conf 0.97) | yes(1.0) Fire and smoke clearly visible in frames, consiste | fire-and-smoke-forest_s45_0_sheet.jpg |
| 28 | Suspicious loitering alert | implemented | lobby-loitering-anomaly.mp4 | pos | 1 | 4.0-43.0s s=0.63: stayed 39s within 0.21 of frame | no(0.9) Person moves through hallway, no loitering behavio | lobby-loitering-anomaly_s28_400_sheet.jpg |
| 11 | Smoke/fire detection in kitchen | implemented | sudden-flame-ignition.mp4 | pos | 1 | 0.0-4.0s s=0.659: fire/smoke detected in 9 samples (max conf 0.66) | yes(0.9) Frames show fire and smoke, consistent with explos | sudden-flame-ignition_s11_0_sheet.jpg |
| 18 | Elderly wandering at night | proxy | 01_night_wandering_and_activity_1080p.mp4 | pos | 0 | - | - | - |
| 38 | Firework/explosion detection | proxy | 02_warehouse_fire_outbreak_clear.mp4 (warehouse fire, not a firework/explosion) | pos | 2 | 9.51-10.51s s=0.708: large fire/smoke region | no(1.0) No explosion or fireworks visible in the frame.; yes(0.9) Bright flash erupts from left cabinet, consistent  | 02_warehouse_fire_outbreak_clear_s38_951_sheet.jpg |
| 16 | Child unattended near balcony/window | proxy | 03_child_unattended_balcony_window_clear.mp4 | pos | 5 | 0.0-2.5s s=0.3: person present 2.5s (no ROI configured: whole frame) | uncertain(0.3) No balcony, railing, or window visible; insufficie; no(0.9) No toddler or balcony/railing visible; children ar | 03_child_unattended_balcony_window_clear_s16_0_sheet.jpg |
| 26 | Intrusion detection (perimeter breach) | implemented | 04_perimeter_fence_intrusion_1080p.mp4 (no ROI configured) | pos | 1 | 22.0-35.0s s=0.25: person present (no ROI/line configured: any person counts) | no(0.9) Person on open road, no visible fencing or restric | 04_perimeter_fence_intrusion_1080p_s26_2200_sheet.jpg |
| 29 | Abandoned object detection (bag/package) | implemented | 05_abandoned_package_and_loitering_1080p.mp4 | pos | 0 | - | - | - |
| 36 | Gunshot detection (audio-visual fusion) | implemented | 06_gunshot_shooting_cctv_clear.mp4 | pos | 0 | - | - | - |
| 27 | Weapon detection (knife/gun) | implemented | 08_weapon_robbery_and_stealing_1080p.mp4 | pos | 2 | 54.5-70.0s s=0.854: weapon detector hits 27, max conf 0.85 | no(0.0) No visible person holding weapon in frames; no(0.0) No clear evidence of a person holding a weapon in  | 08_weapon_robbery_and_stealing_1080p_s27_5450_sheet.jpg |
| 17 | Pet activity monitoring | proxy | dogs_cctv_yard.mp4 (whole 130s, real dog attack on cat/kittens) | pos | 3 | interaction/burst windows 14-32s, 36-47s, 73-88s | 1 yes (36.5-46.6s: aggression, small animal pinned), 2 no (play_rest) | dogs_cctv_yard_s17_*_sheet.jpg |
| 17 | Pet activity monitoring | proxy | cats_playfight_bed.mp4 (whole clip, benign play) | neg | 1 | interaction 135-146s | no (play_rest, correct) | cats_playfight_bed_s17_13536_sheet.jpg |
| 17 | Pet activity monitoring | proxy | pet-activity-monitoring / street_pedestrians / parking_lot / highway (benign) | neg | 0 | - | - | - |

## Summary
- Positive-mapped runs: 61; rule produced >=1 candidate on 37; VLM said yes on a candidate in 25.
- Benign-control runs: 6; rule produced candidates on 0 (false-alarm candidates); VLM said yes on 0.
- Evidence sheets: evals/scenario_evidence/ (contact sheets and frames).

## No test footage
- 1 Face recognition for door unlock [proxy]
- 2 Multi-factor access (face + badge + gesture) [proxy]
- 5 Package delivery detection (courier at door) [proxy]
- 6 Fall detection (elderly care) [implemented]
- 7 Heart-attack/abnormal motion alert [proxy]
- 8 Sleep pattern monitoring (restless sleep, apnea) [implemented]
- 9 Cry detection (infants/kids) [proxy]
- 10 Sudden collapse detection (seizures, faints) [implemented]
- 12 Gas leakage detection [proxy]
- 13 Stove/induction left-on detection [proxy]
- 14 Short-circuit/sparking detection [proxy]
- 15 Overheating appliance detection [proxy]
- 21 Desk occupancy tracking [proxy]
- 22 Meeting room utilization monitoring [proxy]
- 24 Employee posture/focus analysis [proxy]
- 40 Public protest/rally monitoring [proxy]
- 44 Worker fatigue monitoring [proxy]
- 46 Garbage overflow detection in bins [proxy]
- 47 Waterlogging/flood detection on roads [proxy]
- 48 Wild animal intrusion detection [implemented]
- 49 Streetlight outage detection [proxy]
- 50 Weather anomaly detection (storm, heavy rain visual cues) [proxy]


## Scenario 17 update (2026-11-16)
- Rule now normalises speed by bbox diagonal (body lengths/s) and emits interaction / burst / stillness windows (<=20s); frame-diff blobs only corroborate (standalone they fired on benign clips).
- VLM stage: 2x2 grid (full-frame context + 3 close crops of the interacting animals), describe-then-classify JSON prompt (category aggression|injury_distress => yes), plus a focused second question when pass 1 says no.
- dogs_cctv_yard (whole clip): 3 candidate windows; VLM yes on the window containing the real attack (36-47s), no on the other two. Before: 0 candidates (default) or 3 with 'no distress' (pace_speed=0.02). The victim cat is still never detected by YOLO COCO.
- Honest caveats: the 4B VLM said play_rest on that attack with the plain describe+classify prompt and on the first prompt variant; it only flagged it after adding size/holding hints and a close-crop grid. No ground-truth timings exist for the other two windows. Benign check: cats_playfight (rule fired once, VLM correctly no), 4 non-pet clips 0 candidates. n is tiny; no precision/recall claimed.
