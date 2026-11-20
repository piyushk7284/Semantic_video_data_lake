"""Site/traffic rules on synthetic observations (no model): logic, calibration gating, loiter exclusions, box/timeline presence."""
import numpy as np
import pytest

from vitasense.scenarios import enabled, rules_site as R
from vitasense.scenarios.observations import Det, VideoObs
from vitasense.scenarios.specs import SPECS


def obs_with(dets, dur=60.0, size=(1000, 500), gray=None):
    o = VideoObs(video_path="/x/cam.mp4", duration=dur, size=size, sample_fps=2.0)
    o.times = [i * 0.5 for i in range(int(dur * 2))]
    o.dets["coco"] = dets
    if gray is not None:
        o.gray, o.gray_t = gray, [i * 0.5 for i in range(len(gray))]
    return o


def box(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def D(t, cls, cx, cy, w=0.06, h=0.06, tid=1, conf=0.8):
    return Det(t=t, cls=cls, conf=conf, box=box(cx, cy, w, h), tid=tid)


def static_car(cx, cy, t0, t1, tid):
    return [D(t, "car", cx, cy, 0.08, 0.07, tid) for t in np.arange(t0, t1, 0.5)]


def moving(cls, x0, y0, x1, y1, t0, t1, tid, w=0.06, h=0.06):
    ts = np.arange(t0, t1, 0.5)
    return [D(t, cls, x0 + (x1 - x0) * (t - t0) / (t1 - t0), y0 + (y1 - y0) * (t - t0) / (t1 - t0), w, h, tid) for t in ts]


def check_boxed(c):
    assert c.box and len(c.box) == 4 and c.reason
    assert c.meta["bbox_timeline"] and {"start_ts", "end_ts", "bbox", "label", "track_id"} <= set(c.meta["bbox_timeline"][0])


# 34
def test_parking_counts_only_stationary_and_slots():
    dets = static_car(0.2, 0.5, 0, 50, 1) + static_car(0.4, 0.5, 0, 50, 2) + static_car(0.6, 0.5, 5, 50, 3) \
        + moving("car", 0.0, 0.8, 1.0, 0.8, 0, 20, 4)
    c = R.rule_parking(obs_with(dets), {}, 34)
    assert len(c) == 1 and c[0].meta["occupied"] == 3 and c[0].meta["total_slots"] is None
    check_boxed(c[0])
    slots = [[[0.1, 0.4], [0.3, 0.4], [0.3, 0.6], [0.1, 0.6]], [[0.3, 0.4], [0.5, 0.4], [0.5, 0.6], [0.3, 0.6]], [[0.7, 0.4], [0.9, 0.4], [0.9, 0.6], [0.7, 0.6]]]
    c = R.rule_parking(obs_with(dets), {"slots": slots, "min_parked": 1}, 34)
    assert c[0].meta["slots_used"] == 2 and c[0].meta["free_slots"] == 1
    assert R.rule_parking(obs_with(dets), {"slots": slots, "alert_when": "full"}, 34) == []
    assert R.rule_parking(obs_with(moving("car", 0, .5, 1, .5, 0, 40, 1)), {}, 34) == []   # nothing parked


def test_parking_short_stop_is_not_parking():
    assert R.rule_parking(obs_with(static_car(0.3, 0.5, 0, 12, 1) * 1), {"min_parked": 1}, 34) == []


# 35
def test_vehicle_type_windows_and_counts():
    dets = moving("car", 0, .5, 1, .5, 0, 10, 1) + moving("car", 0, .6, 1, .6, 2, 12, 2) + moving("truck", 0, .5, 1, .5, 30, 40, 3, 0.15, 0.12) \
        + moving("motorcycle", 0, .7, 1, .7, 5, 9, 4)
    cs = R.rule_vehicle_type(obs_with(dets), {}, 35)
    types = {c.meta["vehicle_type"] for c in cs}
    assert types == {"car", "truck", "motorcycle"}
    car = [c for c in cs if c.meta["vehicle_type"] == "car"][0]
    assert car.meta["n_tracks"] == 2 and car.meta["type_counts"] == {"car": 2, "truck": 1, "motorcycle": 1}
    assert "EV" in car.reason
    for c in cs:
        check_boxed(c)


# 39
def test_crowd_density_threshold_and_calibration():
    dets = [D(t, "person", 0.1 + 0.06 * i, 0.5, 0.03, 0.12, i + 1) for t in np.arange(0, 10, 0.5) for i in range(14)]
    o = obs_with(dets)
    c = R.rule_crowd(o, {}, 39)
    assert len(c) == 1 and c[0].meta["peak"] == 14 and not c[0].meta["calibrated"]
    check_boxed(c[0])
    assert R.rule_crowd(o, {"min_count": 20}, 39) == []
    # calibrated: 14 persons on 100 m2 = 0.14/m2 -> not dense; on 5 m2 = 2.8/m2 -> dense
    assert R.rule_crowd(o, {"roi_area_m2": 100.0}, 39) == []
    assert R.rule_crowd(o, {"roi_area_m2": 5.0}, 39)[0].meta["calibrated"]
    # ROI that halves the area doubles the uncalibrated density threshold test
    assert R.rule_crowd(obs_with(dets[:5]), {}, 39) == []   # too few people


# 29
def bag_scene(owner_leaves_at=10.0, bag=("backpack", 0.5, 0.7), dur=60):
    dets = [D(t, bag[0], bag[1], bag[2], 0.03, 0.04, 9) for t in np.arange(8, dur, 0.5)]
    dets += [D(t, "person", 0.5 + 0.01, 0.62, 0.05, 0.2, 1) for t in np.arange(0, owner_leaves_at, 0.5)]
    dets += moving("person", 0.52, 0.62, 0.95, 0.62, owner_leaves_at, owner_leaves_at + 6, 1, 0.05, 0.2)
    return obs_with(dets, dur)


def test_abandoned_fires_when_owner_gone_and_not_when_present():
    c = R.rule_abandoned(bag_scene(10.0), {}, 29)
    assert len(c) == 1 and c[0].meta["object"] == "backpack" and c[0].meta["unattended_sec"] >= 20
    check_boxed(c[0])
    o = bag_scene(10.0)
    o.dets["coco"] += [D(t, "person", 0.5, 0.62, 0.05, 0.2, 2) for t in np.arange(16, 60, 0.5)]   # owner stays next to the bag
    assert R.rule_abandoned(o, {}, 29) == []
    # a carried (moving) bag never clusters as static
    assert R.rule_abandoned(obs_with(moving("handbag", 0.1, 0.6, 0.9, 0.6, 0, 60, 3, 0.03, 0.04)), {}, 29) == []


def test_abandoned_refuses_moving_camera():
    rng = np.random.default_rng(0)
    base = (rng.random((90, 160)) * 255).astype(np.uint8)
    gray = [np.roll(base, 6 * i, axis=1) for i in range(120)]      # global shift every sample
    o = bag_scene(10.0)
    o.gray, o.gray_t = gray, [i * 0.5 for i in range(120)]
    assert R.camera_is_static(o)[0] is False
    assert R.rule_abandoned(o, {}, 29) == []
    o.gray = [base.copy() for _ in range(120)]
    assert R.camera_is_static(o)[0] is True and len(R.rule_abandoned(o, {}, 29)) == 1


# 5
def test_package_coco_object_placed_and_left():
    dets = [D(t, "person", 0.5, 0.6, 0.06, 0.25, 1) for t in np.arange(2, 8, 0.5)]
    dets += [D(t, "handbag", 0.52, 0.72, 0.04, 0.04, 9) for t in np.arange(6, 40, 0.5)]
    c = R.rule_package(obs_with(dets, 40), {}, 5)
    assert len(c) == 1 and c[0].meta["cue"] == "coco_object"
    check_boxed(c[0])
    assert R.rule_package(obs_with([d for d in dets if d.cls == "person"], 40), {}, 5) == []   # visit without object


# 32 / 33
def test_speed_unavailable_without_calibration():
    o = obs_with(moving("car", 0.1, 0.6, 0.9, 0.6, 0, 8, 1, 0.08, 0.06), 20)
    assert R.rule_speed(o, {}, 32) == [] and R.speed_unavailable({})


def test_speed_calibrated_fires_over_limit_only():
    veh = moving("car", 0.1, 0.6, 0.9, 0.6, 0, 8, 1, 0.08, 0.06)
    o = obs_with(veh, 20)
    assert R.rule_speed(o, {"px_per_meter": 10.0, "speed_limit_kmh": 50}, 32) == []              # 36 km/h
    c = R.rule_speed(o, {"px_per_meter": 10.0, "speed_limit_kmh": 30}, 32)
    assert len(c) == 1 and 30 < c[0].meta["kmh"] < 42 and c[0].meta["calibrated"]
    check_boxed(c[0])
    fast = obs_with(moving("car", 0.0, 0.6, 1.0, 0.6, 0, 4, 1, 0.08, 0.06), 20)                  # 250 px/s = 90 km/h
    assert R.rule_speed(fast, {"px_per_meter": 10.0, "speed_limit_kmh": 50}, 32)[0].meta["kmh"] > 80
    rows = {"px_per_meter_rows": [[0.5, 10.0], [0.9, 40.0]], "speed_limit_kmh": 50}              # perspective rows
    assert R.ppm_at(rows, 0.7, 1000) == pytest.approx(25.0)


def test_wrongway_needs_lane_config_and_direction():
    veh = moving("car", 0.9, 0.6, 0.1, 0.6, 0, 8, 1)       # moves LEFT
    o = obs_with(veh, 20)
    assert R.rule_wrongway(o, {}, 33) == [] and R.wrongway_unavailable({})
    assert R.rule_wrongway(o, {"lane_direction": [-1, 0]}, 33) == []           # legal
    c = R.rule_wrongway(o, {"lane_direction": [1, 0]}, 33)
    assert len(c) == 1 and c[0].meta["cos"] < -0.7
    check_boxed(c[0])
    lanes = [{"polygon": [[0, 0], [0.4, 0], [0.4, 1], [0, 1]], "direction": [1, 0]}]   # lane polygon not covering the track start/end
    assert R.rule_wrongway(obs_with(moving("car", 0.9, 0.6, 0.6, 0.6, 0, 8, 1, 0.06, 0.06)), {"lanes": lanes, "min_disp": 0.1}, 33) == []


# 31
def test_anpr_gated_on_vehicle_pixel_width():
    o = obs_with([D(t, "car", 0.5, 0.6, 0.1, 0.1, 1) for t in np.arange(0, 6, 0.5)], 10)   # 100 px at W=1000
    assert R.anpr_unavailable(o, {}) and R.rule_anpr(o, {}, 31) == []


# 28
def person_track(w, h, cx=0.5, cy=0.6, dur=60, jitter=0.01, tid=1, wander=0.0):
    rng = np.random.default_rng(1)
    return [D(t, "person", cx + wander * np.sin(t / 5) + rng.normal(0, jitter), cy + rng.normal(0, jitter / 2), w, h, tid) for t in np.arange(0, dur, 0.5)]


def test_loiter_upright_fires_seated_does_not():
    c = R.rule_loiter(obs_with(person_track(0.05, 0.25, wander=0.05)), {}, 28)
    assert len(c) == 1 and "not seated" in c[0].reason
    check_boxed(c[0])
    assert R.rule_loiter(obs_with(person_track(0.12, 0.14, wander=0.05)), {}, 28) == []     # seated box shape (h:w ~1.2)


def test_loiter_frozen_box_and_workstation_and_zones():
    frozen = person_track(0.05, 0.25, jitter=0.0)
    assert R.rule_loiter(obs_with(frozen), {}, 28) == []                                       # extent 0.00: not a person lingering
    up = person_track(0.05, 0.25, wander=0.05)
    desk = [D(t, "chair", 0.5, 0.62, 0.2, 0.2, 77) for t in np.arange(0, 60, 0.5)]
    assert R.rule_loiter(obs_with(up + desk), {}, 28) == []                                    # at chair/desk
    assert R.rule_loiter(obs_with(up), {"exclude_zones": [[[0.3, 0.3], [0.7, 0.3], [0.7, 0.9], [0.3, 0.9]]]}, 28) == []
    assert len(R.rule_loiter(obs_with(up), {"zones": [[[0.3, 0.3], [0.7, 0.3], [0.7, 0.9], [0.3, 0.9]]]}, 28)) == 1
    assert R.rule_loiter(obs_with(person_track(0.05, 0.25, wander=0.05, dur=20)), {}, 28) == []   # < 30 s
    walker = moving("person", 0.1, 0.6, 0.9, 0.6, 0, 60, 5, 0.05, 0.25)
    assert R.rule_loiter(obs_with(walker), {}, 28) == []                                       # walking through


def test_specs_hooked_and_registry_gate():
    for sid in (34, 35, 39, 5, 32, 33, 31, 28):
        assert SPECS[sid].rule.__wrapped__ is R.RULES[sid]
    assert SPECS[29].rule.__wrapped__.__name__ == "_rule29"       # wrapper: COCO rule by default, static detector opt-in
    for sid in (34, 35, 39, 29, 5, 32, 33, 31):
        assert enabled.status(sid) in ("candidate", "validated")


def test_homography_speed_is_perspective_correct():
    # unit square image -> 10 m wide x 40 m long ground: 0.25 of image height in 1 s = 10 m/s = 36 km/h; 0.5 -> 72 km/h
    H = {"image": [[0, 0], [1, 0], [1, 1], [0, 1]], "world": [[0, 0], [10, 0], [10, 40], [0, 40]]}
    slow = obs_with(moving("car", 0.5, 0.1, 0.5, 0.1 + 0.25 * 8, 0, 8, 1, 0.05, 0.05), 20)
    sp = R.track_speeds(slow, R.vehicle_tracks(slow, {})[1], {"homography": H})
    assert 30 < np.median([s[1] for s in sp]) < 45
    assert R.rule_speed(slow, {"homography": H, "speed_limit_kmh": 50}, 32) == []
    fast = obs_with(moving("car", 0.5, 0.0, 0.5, 0.9, 0, 2.5, 1, 0.05, 0.05), 20)
    assert R.rule_speed(fast, {"homography": H, "speed_limit_kmh": 40}, 32)
