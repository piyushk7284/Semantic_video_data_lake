import numpy as np

from vitasense.lake import labels as L


def test_allow_list_default_keeps_everything_and_pack_hides_implausible():
    assert L.label_allowed("tv") and L.label_allowed("airplane", "all")
    assert not L.label_allowed("airplane", "indoor_residential")
    assert not L.label_allowed("tv", "parking")
    assert L.label_allowed("car", "parking") and L.label_allowed("fire", "parking")
    assert not L.label_allowed("gloves", "outdoor") and L.label_allowed("gloves", "industrial")


def test_keep_detection_small_box_floor():
    assert not L.keep_detection("tv", 0.3, 0.001, 9)       # low conf on a small box
    assert not L.keep_detection("tv", 0.5, 0.001, 2)       # too few hits
    assert L.keep_detection("tv", 0.5, 0.001, 3)
    assert L.keep_detection("tv", 0.1, 0.2, 1)             # big box: no floor
    assert L.keep_detection("fire", 0.1, 0.0001, 1)        # specialist exempt


def test_small_box_read_time_proxy():
    assert not L.small_box_ok("tv", [0, 0, 0.02, 0.02], 0.2)
    assert L.small_box_ok("tv", [0, 0, 0.02, 0.02], 2.0)
    assert L.small_box_ok("car", [0, 0, 0.5, 0.5], 0.0)


def test_label_visible_uses_calibrated_support():
    cal = {"default": -0.01, "per_label": {"suitcase": 0.02}}
    assert not L.label_visible("suitcase", support=0.0, cal=cal)
    assert L.label_visible("suitcase", support=0.03, cal=cal)
    assert L.label_visible("fire", support=-1.0, cal=cal)   # specialists skip the CLIP check
    assert L.label_visible("chair", support=None, cal=cal)


def test_fit_calibration_rules():
    rows = [dict(pred="dog", truth="dog", support=0.0)] * 4 + [dict(pred="tv", truth="other", support=s) for s in (0.0, 0.01, 0.02)]
    rows += [dict(pred="car", truth="car", support=s) for s in (0.05, 0.04, 0.03, 0.0)] + [dict(pred="car", truth="other", support=-0.02)]
    cal = L.fit_calibration(rows)
    assert cal["per_label"]["dog"] == -1.0
    assert cal["per_label"]["tv"] > 0.02
    assert -0.02 < cal["per_label"]["car"] <= 0.0


def _scorer():
    rng = np.random.default_rng(0)
    cache = {}

    def enc(ps):
        return np.stack([cache.setdefault(p, rng.normal(size=16)) for p in ps])
    return L.LabelScorer(enc)


def test_relabel_gate_keeps_yolo_on_small_or_ambiguous_crops():
    sc = _scorer()
    feat = sc._class_emb("car") * 1.0
    assert L.relabel_decision("chair", sc, feat, (30, 100)) == "chair"          # too small
    assert L.relabel_decision("car", sc, feat, (100, 100)) == "car"             # already best
    amb = sc._norm(sc._class_emb("car") + sc._class_emb("truck"))
    assert L.relabel_decision("chair", sc, amb, (100, 100)) == "chair"          # runner-up too close
    assert L.relabel_decision("chair", sc, feat, (100, 100), margin=0.01) in ("car", "chair")


def test_cooccurrence_alignment_data_driven():
    rows = [dict(class_name="cell phone", video_id="v", start_ts=1.0, duration_sec=1.0),
            dict(class_name="person", video_id="v", start_ts=1.5, duration_sec=1.0),
            dict(class_name="truck", video_id="w", start_ts=1.0, duration_sec=1.0)]
    co = L.cooccurrence(rows)
    assert L.cooccurrence_alignment("cell phone", "person", co) > 0.9
    assert L.cooccurrence_alignment("cell phone", "truck", co) == 0.0
    assert L.cooccurrence_alignment("cell phone", "person", co, pack_classes={"car"}) == 0.0
    assert L.cooccurrence_alignment("cell phone", "cell phone", co) == 1.0
