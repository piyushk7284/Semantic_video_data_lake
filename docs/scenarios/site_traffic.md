# Site / traffic scenarios (34 35 39 29 5 32 33 31 28)

Code: `src/vitasense/scenarios/rules_site.py` (hooked in `specs.py`), tests `tests/scenarios/test_rules_site.py`, eval `scripts/eval_site_scenarios.py`, evidence `evals/validation/<id>.md`, `evals/site_results.json`, `evals/site_evidence/*.jpg`, footage provenance `demo_sources_candidates/site/README.md`.
Date 2026-11-17. Result: **no scenario met the promotion bar**; all stay `candidate` (28 moved to `needs_revalidation`).

Every rule emits `box`, `meta.bbox_timeline` ([{start_ts,end_ts,bbox,label,track_id}]) and a plain reason. Per-camera config lives in `rules_site.SITE_CONFIG[<video basename>]` (call cfg wins); nothing ships calibrated.

| id | rule | status | main gap |
|--|--|--|--|
| 34 parking occupancy | vehicles stationary >= 30 s (clusters); optional `slots` polygons -> used/free; `alert_when` any/full/free; count window, arrive/depart events | candidate | 3 independent positive sites (need 5); slot mode, "waiting at a light is not parked" untested |
| 35 vehicle type | tracked COCO class per vehicle, one candidate per type + event window (<= 30 s), per-type counts; **EV/sub-type not observable** | candidate | 4 independent positive sites; the former VLM only confirmed "a vehicle", not the type (VLM since removed); vans/pickups labelled truck |
| 39 crowd density | persons (5-sample rolling median) in optional ROI; `roi_area_m2` -> persons/m2 >= 2.0, else persons per frame-area >= 10, for >= 4 s. Not "occupancy" (20, withdrawn): no identity/where, a density event | candidate | 2/9 positives fire; detector saturates at ~12-15 persons (Shibuya missed); busy room == crowd |
| 29 abandoned object | bag class static + unattended (no person near/overlapping) >= 20 s; **fixed camera only** (phase-correlation check) | candidate | no valid positive footage; 1 FP (goods bag on checkout counter) |
| 5 package delivery | person visit then COCO bag object or residual blob remains >= 6 s | candidate | 0/3 positives; needs an open-vocabulary parcel detector |
| 32 speeding | **calibrated only**: homography (preferred) or px_per_meter[_rows]; median over 1.5 s windows; uncalibrated -> `[]` (unavailable) | candidate | only synthetic logic tests; estimator noisy at low res |
| 33 wrong-way | **configured only**: `lane_direction` or `lanes=[{polygon,direction}]`; inference removed | candidate | only synthetic reversed-playback logic test |
| 31 ANPR | gated on vehicle width >= 400 px then Apple Vision OCR | candidate/hidden | no footage with readable plates |
| 28 loitering | real tracker ids, one continuous person, upright (h:w >= 1.55, no chair/laptop overlap), extent 0.06-0.25, path >= 0.05, >= 30 s; optional `zones` / `exclude_zones` | needs_revalidation | no genuine loitering clip on disk; re-gated with the CLIP verifier (no VLM): 3 pos / 26 neg clips, 0 false alarms, recall 0.0, bar not met ([28.md](../../evals/validation/28.md)). The scenario is now simply named "Loitering" |

## Findings worth knowing
* **29 fired 0 on the abandoned-package clips because the clips are not valid**: `sample_videos/1080p_abandoned_package_4min.mp4` and `sample_videos_demo/05_abandoned_package_and_loitering_1080p.mp4` are moving-camera (robot/body-cam) footage with a cardboard box (not a COCO class); the shared YOLO pass also runs at 640 px. CAVIAR left-bag clips are an overhead fisheye view where COCO sees ~0 persons. A valid test needs side-on fixed footage (PETS2006 / ABODA were unreachable).
* **28**: the old rule welded different walkers (relink by position) into one "loiterer" and alerted on seated/at-machine workers; `lobby-loitering-anomaly` (people walking past) and `retail-aisle-loitering` (shoppers) are not loitering. The "validated" alert on `parking_lot_wide_fixed_0_154s.mp4` is not in `demo_lancedb/alerts.json`; the new rule gives 0 there.
* **31**: no plate legible anywhere (vehicles 246-700 px wide; OCR empty on the three largest-vehicle clips).
* **32/33** logic tests (synthetic, tmrqld highway, clearly not accuracy): 33 real 1x 0 flags vs reversed 6 flags; 32 1x (assumed median 100 km/h, limit 120) 4/12 tracks vs 2x playback 7/13 with median 138 instead of ~200: the speed estimate does not scale linearly, so do not trust it for enforcement.
* 8 of the 17 downloaded Wikimedia clips ended up unusable (dash-cam, hand-held, aerial, < 6 s); recorded as `invalid` in the validation files, not counted.

## Cost
Site observation pass (COCO yolo11n at 960 px, 2 fps, + 320 px gray cache, one process, ~0.5-0.6 GB RSS): about 0.12-0.14 s of compute per second of video on the M1 (17 fresh clips, 1320 s of video, 181 s), cached in `evals/site_obs_cache` (423 MB, delete to reclaim). Rules: < 2.3 s per clip. Reusing the standard shared-pass observations works for 34/35/39/28 (same fields) but at 640 px small cars/bags are weaker; 29/5 camera-motion check needs `obs.gray` (shared pass provides it).
(Historical: VLM runs on 34/35 positives completed 12 verdicts, all "yes", and were stopped when swap grew > 500 MB. The VLM has since been removed.)
