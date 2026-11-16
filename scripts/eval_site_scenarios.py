#!/usr/bin/env python
"""Pos/neg evaluation of the site/traffic scenarios (34 35 39 29 5 32 33 31 28) on footage on disk.

One model process at a time: stage `rules` builds (or loads) a hi-res COCO+gray observation per clip
(`evals/site_obs_cache`), runs the rules, writes evals/site_results.json. Stage `sheets` draws contact sheets with the
boxes for every candidate (visual check). Stage `vlm` verifies candidates with the VLM (own process, after `rules`).

    PYTHONPATH=src .venv/bin/python scripts/eval_site_scenarios.py --stage rules [--only 34,35] [--clips substr]
    PYTHONPATH=src .venv/bin/python scripts/eval_site_scenarios.py --stage sheets
    PYTHONPATH=src .venv/bin/python scripts/eval_site_scenarios.py --stage vlm [--only 34]

Roles: pos = scenario present (by eye), neg = absent, logic = SYNTHETIC logic test (reversed / 2x playback), never evidence of accuracy.
"""
import argparse, json, resource, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cv2  # noqa: E402

from blue_lakehouse.scenarios import rules_site as R  # noqa: E402

SC = "demo_sources_candidates/site"
CAV = f"{SC}/caviar"
WM = f"{SC}/wikimedia"
SYN = f"{SC}/synthetic"
HQ, DS, SV, DD, DEMO = "demo_videos_hq", "demo_sources", "sample_videos", "demo_dataset", "sample_videos_demo"
INDOOR_NEG = [f"{CAV}/Walk1.mpg", f"{CAV}/Walk2.mpg", f"{CAV}/Browse1.mpg", f"{CAV}/Browse2.mpg", f"{CAV}/Rest_InChair.mpg",
              f"{SV}/classroom.mp4" if (ROOT / SV / "classroom.mp4").exists() else f"{HQ}/classroom.mp4",
              f"{DD}/sleeping_bed__gmdcsa24_1.mp4", f"{HQ}/supermarket_checkout_retail_1080p.mp4", f"{SV}/lobby-loitering-anomaly.mp4"]

# per-scenario (clip, role, per-clip cfg overrides, note)
CLIPS = {
    34: [(f"{DD}/parking_lot__yt_1.mp4", "pos", {}, "720p wide lot, many parked cars"),
         (f"{DS}/parking_lot_wide_fixed_0_154s.mp4", "pos", {}, "1080p lot; SAME site as perimeter clip below"),
         (f"{HQ}/parking_lot_perimeter_cctv_1080p.mp4", "pos", {}, "same lot as previous (not independent)"),
         (f"{DD}/stranger_near_vehicle__ring_1.mp4", "pos", {"min_parked": 2, "park_sec": 10}, "driveway, 2 parked vehicles"),
         (f"{WM}/rain_officemax_parking_lot.webm", "pos", {"min_parked": 2}, "wikimedia CC0 lot in rain"),
         (f"{WM}/blk_hdptz12_parking_lot_surveillance.webm", "pos", {"min_parked": 2}, "wikimedia PD PTZ parking-lot cam"),
         (f"{WM}/estacionamiento_ley_mazatlan.webm", "pos", {"min_parked": 2}, "wikimedia supermarket lot")] +
        [(c, "neg", {}, "no vehicles") for c in INDOOR_NEG[:8]] +
        [(f"{DD}/occupancy_retail__wikimedia_1.mp4", "neg", {}, "retail interior")],
    35: [(f"{DD}/highway_traffic__tmrqld_1.mp4", "pos", {}, "highway, cars+trucks"),
         (f"{HQ}/traffic_intersection_dense_1080p.mp4", "pos", {}, "intersection van+cars"),
         (f"{DS}/road_intersection_thailand_fixed.mp4", "pos", {}, "intersection, motorbikes"),
         (f"{DS}/parking_lot_wide_fixed_0_154s.mp4", "pos", {}, "parked cars/trucks"),
         (f"{WM}/jane_byrne_interchange_traffic.webm", "pos", {}, "wikimedia aerial interchange (moving/aerial camera; expected refusal-free but weak)"),
         (f"{WM}/tirana_traffic_lights.webm", "pos", {}, "wikimedia fixed street, 1 car"),
         (f"{WM}/queen_victoria_street_fremantle_traffic.webm", "invalid", {}, "dash-cam (moving)")] +
        [(c, "neg", {}, "no vehicles") for c in INDOOR_NEG[:8]],
    39: [(f"{SV}/town-center-pedestrians.avi", "pos", {"min_count": 10, "density_frame": 10}, "town centre, 10+ people"),
         (f"{DD}/protest_rally__wikimedia_1.mp4", "pos", {}, "rally"),
         (f"{DD}/protest_rally__wikimedia_2.mp4", "pos", {}, "rally"),
         (f"{WM}/moscow_semyonovskaya_square_2007.webm", "pos", {}, "square"),
         (f"{WM}/piazza_del_popolo_rome.ogv", "pos", {}, "piazza overview"),
         (f"{WM}/plaza_mayor_madrid.ogv", "pos", {}, "plaza"),
         (f"{WM}/main_square_tomaszow.ogg", "pos", {}, "town square (5 s)"),
         (f"{WM}/shibuya_crossing.webm", "pos", {}, "dense crossing"),
         (f"{WM}/yonge_dundas_diagonal_crosswalk.webm", "pos", {}, "busy crosswalk"),
         (f"{WM}/gdansk_main_bus_station.webm", "neg", {}, "indoor station, few people")] +
        [(c, "neg", {}, "few people") for c in INDOOR_NEG[:7]] + [(f"{SV}/people-detection.mp4", "neg", {}, "a few people")],
    29: [(f"{CAV}/LeftBag.mpg", "pos", {}, "bag left by wall"), (f"{CAV}/LeftBag_AtChair.mpg", "pos", {}, "bag at chairs"),
         (f"{CAV}/LeftBag_BehindChair.mpg", "pos", {}, "bag behind chairs"), (f"{CAV}/LeftBox.mpg", "pos", {}, "box left (not COCO class)"),
         (f"{CAV}/LeftBag_PickedUp.mpg", "pos", {}, "bag left then picked up"),
         (f"{SV}/1080p_abandoned_package_4min.mp4", "invalid", {}, "MOVING-camera robot footage; not a fixed camera"),
         (f"{DEMO}/05_abandoned_package_and_loitering_1080p.mp4", "invalid", {}, "MOVING-camera robot footage")] +
        [(c, "neg", {}, "no abandoned object") for c in INDOOR_NEG[:8]] + [(f"{HQ}/highway_traffic_monitoring_1080p.mp4", "neg", {}, "benign control")],
    5: [(f"{DD}/package_delivery__yt_1.mp4", "pos", {}, "porch fisheye"), (f"{DD}/package_delivery__yt_2.mp4", "pos", {}, "driveway"),
        (f"{DD}/package_delivery__yt_3.mp4", "pos", {}, "doorbell, wide")] +
        [(c, "neg", {}, "no delivery") for c in INDOOR_NEG[:8]],
    28: [(f"{SV}/lobby-loitering-anomaly.mp4", "pos", {}, "lobby"), (f"{HQ}/retail-aisle-loitering.mp4", "pos", {}, "retail aisle"),
         (f"{CAV}/Browse_WhileWaiting1.mpg", "pos?", {"loiter_sec": 20}, "person waits at shop window"),
         (f"{CAV}/Browse_WhileWaiting2.mpg", "pos?", {"loiter_sec": 20}, "person waits"),
         (f"{DS}/factory_press_line_camA_compilation.mp4", "neg", {}, "seated/at-machine operator (withdrawn false alarm)"),
         (f"{DS}/factory_forklift_aisle_compilation.mp4", "neg", {}, "working"), (f"{DS}/night-intruder.mp4", "neg", {}, "intruder walking"),
         (f"{CAV}/Rest_InChair.mpg", "neg", {"loiter_sec": 20}, "seated person"), (f"{DS}/parking_lot_wide_fixed_0_154s.mp4", "check", {}, "audit: validated alert on this clip?"),
         (f"{CAV}/Walk1.mpg", "neg", {}, "walking"), (f"{HQ}/street_pedestrians_1080p.mp4", "neg", {}, "street") ],
    31: [(f"{DD}/stranger_near_vehicle__ring_1.mp4", "scan", {}, "close driveway cam"), (f"{DS}/parking_lot_wide_fixed_0_154s.mp4", "scan", {}, ""),
         (f"{HQ}/traffic_intersection_dense_1080p.mp4", "scan", {}, ""), (f"{DD}/highway_traffic__tmrqld_1.mp4", "scan", {}, ""),
         (f"{WM}/jane_byrne_interchange_traffic.webm", "scan", {}, "")],
    32: [(f"{DD}/highway_traffic__tmrqld_1.mp4", "logic", {"speed_limit_kmh": 120.0}, "REAL 1x; calibration by assumption median=100 km/h"),
         (f"{SYN}/highway_tmrqld_2x.mp4", "logic", {"speed_limit_kmh": 120.0}, "SYNTHETIC 2x playback: logic test only")],
    33: [(f"{DD}/highway_traffic__tmrqld_1.mp4", "logic", {"lanes": "AUTO"}, "REAL 1x, lane direction from config"),
         (f"{SYN}/highway_tmrqld_reversed.mp4", "logic", {"lanes": "AUTO"}, "SYNTHETIC reversed playback: logic test only")],
}


def short(c):
    return dict(start=c.start_ts, end=c.end_ts, score=c.score, reason=c.reason, box=[round(x, 3) for x in c.box] if c.box else None,
                n_timeline=len(c.meta.get("bbox_timeline", [])),
                meta={k: v for k, v in c.meta.items() if k not in ("bbox_timeline", "boxes", "occupancy_series", "evidence_box")})


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # macOS: bytes -> MB


def make_synthetic():
    import subprocess
    (ROOT / SYN).mkdir(parents=True, exist_ok=True)
    src = ROOT / DD / "highway_traffic__tmrqld_1.mp4"
    for name, vf in (("highway_tmrqld_2x.mp4", "setpts=0.5*PTS"), ("highway_tmrqld_reversed.mp4", "reverse")):
        out = ROOT / SYN / name
        if not out.exists():
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-t", "60", "-i", str(src), "-an", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", str(out)], check=True)


LANES = {}   # lane directions measured ONCE on the real 1x clip (logic-test config), reused for the synthetic reversed clip


def lane_auto(obs):
    """Logic-test config: per carriageway (left/right half of frame) mean displacement direction of the REAL 1x clip."""
    import numpy as np
    if "lanes" not in LANES:
        halves = {"L": [], "R": []}
        for k, v in R.vehicle_tracks(obs, {"min_sec": 2.0}).items():
            vec = np.array([v[-1].cx - v[0].cx, v[-1].box[3] - v[0].box[3]])
            if np.linalg.norm(vec) > 0.1:
                halves["L" if v[0].cx < 0.5 else "R"].append(vec / np.linalg.norm(vec))
        LANES["lanes"] = [{"polygon": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]], "direction": list(np.mean(halves["L"], 0))},
                          {"polygon": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]], "direction": list(np.mean(halves["R"], 0))}]
    return LANES["lanes"]


CAL = {}


def speed_calibration(obs):
    """Logic-test calibration BY ASSUMPTION: scale px/m so that the median vehicle in the REAL 1x clip travels 100 km/h
    (posted limit of that motorway). Geometry is NOT measured; this only exercises threshold/median/window logic."""
    import numpy as np
    if "ppm" not in CAL:
        sp = [float(np.median([x[1] for x in R.track_speeds(obs, v, {"px_per_meter": 1.0})] or [0]))
              for v in R.vehicle_tracks(obs, {"min_sec": 2.0}).values()]
        CAL["ppm"] = max(float(np.median([x for x in sp if x > 0])) / 100.0, 1e-3)
    return CAL["ppm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="rules", choices=["rules", "sheets", "vlm"])
    ap.add_argument("--only", default="")
    ap.add_argument("--clips", default="")
    ap.add_argument("--vlm-top", type=int, default=2)
    a = ap.parse_args()
    only = {int(x) for x in a.only.split(",") if x} or set(CLIPS)
    cache = ROOT / "evals" / "site_obs_cache"
    out_path = ROOT / "evals" / "site_results.json"
    results = json.load(open(out_path)) if out_path.exists() else {}
    if a.stage == "rules":
        make_synthetic()
        order = sorted({c[0] for s in only for c in CLIPS[s]})
        for clip in order:
            if a.clips and a.clips not in clip:
                continue
            p = ROOT / clip
            if not p.exists():
                print("MISSING", clip); continue
            t0 = time.time()
            obs = R.build_site_obs(str(p), str(cache))
            t_obs = time.time() - t0
            for sid in sorted(only):
                for c in CLIPS[sid]:
                    if c[0] != clip:
                        continue
                    cfg = dict(c[2]); cfg["max_candidates"] = 10
                    if cfg.get("lanes") == "AUTO":
                        cfg["lanes"] = lane_auto(obs)
                    if sid == 32:
                        cfg["px_per_meter"] = speed_calibration(obs)
                    t1 = time.time()
                    if sid == 31:
                        why = R.anpr_unavailable(obs, cfg)
                        mx = max((d.w * obs.size[0] for d in obs.dets["coco"] if d.cls in R.MOTOR), default=0)
                        row = dict(n=0, unavailable=why, max_vehicle_px=round(mx), cands=[])
                    else:
                        cs = sorted(R.RULES[sid](obs, cfg, sid), key=lambda c: -c.score)[:10]
                        row = dict(n=len(cs), cands=[short(c) for c in cs])
                        if sid == 32:
                            row["unavailable_uncalibrated"] = R.speed_unavailable({})
                    row.update(role=c[1], note=c[3], rule_sec=round(time.time() - t1, 2), obs_sec=round(t_obs, 1), dur=round(obs.duration, 1),
                               camera_static=R.camera_is_static(obs)[0])
                    results.setdefault(str(sid), {})[clip] = row
                    print(f"[{sid:>2}] {c[1]:7} {Path(clip).name[:44]:44} n={row['n']} obs={t_obs:5.1f}s rss={rss_mb():.0f}MB {(row.get('unavailable') or '')[:60]}", flush=True)
            json.dump(results, open(out_path, "w"), indent=1, default=str)
            from blue_lakehouse.scenarios import observations as O
            O.free_models()
        return
    if a.stage == "sheets":
        ev = ROOT / "evals" / "site_evidence"; ev.mkdir(parents=True, exist_ok=True)
        for sid, rows in results.items():
            if int(sid) not in only:
                continue
            for clip, row in rows.items():
                for i, c in enumerate(row["cands"][:3]):
                    cap = cv2.VideoCapture(str(ROOT / clip))
                    tiles = []
                    for t in (c["start"], (c["start"] + c["end"]) / 2, c["end"]):
                        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, f = cap.read()
                        if not ok:
                            continue
                        h, w = f.shape[:2]
                        if c["box"]:
                            b = c["box"]; cv2.rectangle(f, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), (0, 255, 255), max(2, w // 300))
                        f = cv2.resize(f, (560, int(560 * h / w))); cv2.putText(f, f"{t:.0f}s", (6, 22), 0, 0.7, (0, 255, 0), 2); tiles.append(f)
                    cap.release()
                    if tiles:
                        import numpy as np
                        cv2.imwrite(str(ev / f"s{sid}_{Path(clip).stem}_{i}.jpg"), np.hstack(tiles))
        print("sheets ->", ev)
        return
    # vlm stage
    from blue_lakehouse import scenarios as S
    from blue_lakehouse.scenarios.schema import Candidate
    client = S.AgentQueryVLMClient()
    client._v().load_model()
    for sid, rows in results.items():
        if int(sid) not in only or int(sid) in (31, 32, 33):
            continue
        for clip, row in rows.items():
            if a.clips and a.clips not in clip:
                continue
            vs = []
            for i, c in enumerate(row["cands"][: a.vlm_top]):
                cand = Candidate(scenario_id=int(sid), video_path=str(ROOT / clip), start_ts=c["start"], end_ts=c["end"], score=c["score"], reason=c["reason"],
                                 evidence_ts=[c["start"], (c["start"] + c["end"]) / 2, c["end"]], box=c["box"], track_ids=[], meta=c["meta"])
                v = S.verify(cand, client, {"evidence_dir": str(ROOT / "evals" / "site_evidence")})
                vs.append(dict(verdict=v.verdict, conf=v.confidence, reason=v.reason))
                print(f"[{sid}] {Path(clip).name[:40]} cand{i}: {v.verdict} {v.confidence:.2f} {v.reason[:70]}", flush=True)
            row["vlm"] = vs
        json.dump(results, open(out_path, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
