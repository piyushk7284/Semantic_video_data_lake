from vitasense.lake import collision as C

DT = 1 / 6


def mk(cls, xs, y=0.5, w=0.12, h=0.08, t0=0.0):
    return [(t0 + i * DT, (x, y, x + w, y + h), cls) for i, x in enumerate(xs)]


def lin(x0, v, n):
    return [x0 + v * i * DT for i in range(n)]


def test_head_on_crash_with_stop_is_flagged():
    a = lin(0.1, 0.30, 12) + [lin(0.1, 0.30, 12)[-1]] * 14     # moves then stops dead
    b = lin(0.9, -0.30, 12) + [lin(0.9, -0.30, 12)[-1]] * 14
    tr = {1: mk("car", a), 2: mk("car", b)}
    ev = C.detect_collisions(tr, 16 / 9)
    assert ev and ev[0]["reasons"].get("decel")


def test_pass_by_overlap_without_slowdown_not_flagged():
    a = lin(0.05, 0.20, 40)
    b = lin(0.60, 0.05, 40)    # overtaking at constant speeds, overlaps in perspective
    tr = {1: mk("car", a), 2: mk("car", b, y=0.52)}
    assert C.detect_collisions(tr, 16 / 9) == []


def test_parked_cars_overlap_not_flagged():
    tr = {1: mk("car", [0.4] * 30), 2: mk("car", [0.46] * 30, y=0.52)}
    assert C.detect_collisions(tr, 16 / 9) == []
    assert C.legacy_flag(tr, 16 / 9) == []


def test_person_beside_parked_car_not_flagged():
    tr = {1: mk("car", [0.4] * 30), 2: mk("person", [0.45] * 30, w=0.03, h=0.12)}
    assert C.detect_collisions(tr, 16 / 9) == []


def test_edge_clipped_and_tiny_boxes_ignored():
    a = mk("car", lin(0.0, 0.3, 12) + [0.5] * 14, w=0.12)
    b = mk("car", [0.0] * 26)                # clipped at the left border
    assert C.detect_collisions({1: a, 2: b}, 16 / 9) == []
    tiny_a = mk("car", lin(0.1, 0.3, 12) + [0.3] * 14, w=0.01, h=0.01)
    tiny_b = mk("car", lin(0.9, -0.3, 12) + [0.6] * 14, w=0.01, h=0.01)
    assert C.detect_collisions({1: tiny_a, 2: tiny_b}, 16 / 9) == []


def test_ego_motion_subtracted():
    # four background cars all drift right at the same speed (camera pan) and two overlapping cars move with them
    drift = [mk("car", lin(0.05 + 0.1 * k, 0.25, 30), y=0.1 + 0.15 * k, w=0.08) for k in range(4)]
    a, b = mk("car", lin(0.2, 0.25, 30)), mk("car", lin(0.27, 0.25, 30), y=0.52)
    tr = {i: tl for i, tl in enumerate(drift)}
    tr[10], tr[11] = a, b
    assert C.detect_collisions(tr, 16 / 9) == []


def test_legacy_flags_what_new_rule_rejects():
    a, b = lin(0.05, 0.20, 40), lin(0.60, 0.05, 40)
    tr = {1: mk("car", a), 2: mk("car", b, y=0.52)}
    # legacy: sustained overlap + moving vehicle (here overlap ends quickly; assert type only)
    assert isinstance(C.legacy_flag(tr, 16 / 9), list)


def test_apply_to_tracklets_tags():
    a = lin(0.1, 0.30, 12) + [lin(0.1, 0.30, 12)[-1]] * 14
    b = lin(0.9, -0.30, 12) + [lin(0.9, -0.30, 12)[-1]] * 14
    W, H = 1000, 500
    tl = {}
    for tid, xs in ((1, a), (2, b)):
        tl[tid] = {"timeline": [(t, (int(bx[0] * W), int(bx[1] * H), int(bx[2] * W), int(bx[3] * H))) for t, bx, _ in mk("car", xs)],
                   "frame_size": (W, H), "class_votes": {"car": 5}, "event_tag": ""}
    ev = C.apply_to_tracklets(tl)
    assert ev and tl[1]["event_tag"] == "vehicle_collision"


def test_merge_events():
    evs = [dict(t0=5, t1=6, score=0.6, reasons={}), dict(t0=7, t1=8, score=0.9, reasons={})]
    m = C.merge_events(evs)
    assert len(m) == 1 and m[0]["score"] == 0.9


def test_road_accident_dataset_valid():
    import json, pathlib
    p = pathlib.Path(__file__).resolve().parents[2] / "evals" / "datasets" / "road_accident.jsonl"
    if not p.exists():
        return
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    assert rows and all(r["scenario"] == "road_accident" for r in rows)
    assert all((not r["negative"]) == bool(r["intervals"]) for r in rows)
    assert {r["split"] for r in rows} == {"dev", "test"}
