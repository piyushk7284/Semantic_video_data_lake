"""Enrolment-based stranger rule (scenario 3): decision logic, gallery store, rule gating, end-to-end with a fake face engine."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from blue_lakehouse.detectors import faces as F
from blue_lakehouse.lake import gallery as G
from blue_lakehouse.scenarios import enabled, observations as O, rules_stranger as R
from blue_lakehouse.scenarios import SPECS, detect, stranger_check

P = dict(R.DEFAULTS)


def rec(sims, good=True, body=None, t=0.0):
    return R.Rec(t=t, box=[.2, .2, .5, .9], face=True, face_px=60, det=.9, yaw=.1, sharp=100, good=good, sims=sims,
                 body_sims=body or {})


# ── pure decision ───────────────────────────────────────────────────────────
def test_known_when_any_quality_face_matches():
    d = R.decide([rec({"a": .1}), rec({"a": .6}), rec({"a": .05})], P)
    assert d.label == "known" and d.person == "a"


def test_stranger_needs_enough_quality_faces_all_below_reject():
    assert R.decide([rec({"a": .02}), rec({"a": .0})], P).label == "stranger"
    assert R.decide([rec({"a": .02})], P).label == "unresolved"                      # one face is not enough evidence
    assert R.decide([rec({"a": .02}), rec({"a": .25})], P).label == "unresolved"     # ambiguous zone never alerts
    assert R.decide([rec({"a": .02}), rec({"a": .01}, good=False)], P).label == "unresolved"


def test_no_face_is_unresolved_unless_body_evidence():
    r = R.Rec(t=0, box=[0, 0, .1, .1])
    assert R.decide([r] * 5, P).label == "unresolved"
    bs = [R.Rec(t=i, box=[0, 0, .1, .3], body_sims={"a": .3}) for i in range(5)]
    assert R.decide(bs, P, has_body_gallery=True, n_obs=8).label == "stranger_unverified"
    assert R.decide(bs, P, has_body_gallery=False, n_obs=8).label == "unresolved"
    assert R.decide(bs, {**P, "t_body_known": .2}, True, 8).label == "known_body"


def test_identity_switch_splits_track():
    e1, e2 = np.eye(4, dtype=np.float32)[0], np.eye(4, dtype=np.float32)[1]
    rs = []
    for i in range(8):
        r = rec({}, t=float(i))
        r.emb = e1 if i < 4 else e2
        rs.append(r)
    segs = R.split_segments(rs, P)
    assert [len(s) for s in segs] == [4, 4]


# ── gallery store ───────────────────────────────────────────────────────────
class FakeEngine:
    """Face = the whole image; embedding = normalised mean colour (so 'people' are colours)."""
    name = "fake"
    def detect(self, img, max_side=960):
        h, w = img.shape[:2]
        lm = np.array([[w * .3, h * .35], [w * .7, h * .35], [w * .5, h * .5], [w * .35, h * .7], [w * .65, h * .7]], np.float32)
        return [F.Face(box=(0, 0, float(w), float(h)), score=.95, lm=lm, raw=None)]
    def embed(self, img, f):
        v = img.reshape(-1, 3).mean(0).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)


def colour(bgr, n=96):
    img = np.zeros((n, n, 3), np.uint8)
    img[:] = bgr
    return img + np.random.RandomState(0).randint(0, 8, img.shape, np.uint8)


@pytest.fixture
def gdir(tmp_path, monkeypatch):
    monkeypatch.setenv("BLUE_GALLERY_DIR", str(tmp_path / "galleries"))
    return tmp_path / "galleries"


def test_gallery_enrol_list_delete_link(gdir):
    eng = FakeEngine()
    G.create_gallery("Household")
    r = G.add_photo("Household", "Alex", colour((200, 30, 30)), engine=eng)
    assert r["face"] and r["file"] == "1.jpg"
    G.add_photo("Household", "Alex", colour((190, 40, 30)), engine=eng)
    people = G.list_people("Household")
    assert people[0]["person"] == "Alex" and people[0]["n_photos"] == 2
    g = G.Gallery("Household")
    assert g and g.people == ["Alex"] and g.face_emb.shape == (2, 3)
    G.link_source("cam.mp4", "Household")
    assert G.gallery_for("cam.mp4") == "Household" and G.n_people("Household") == 1
    G.delete_person("Household", "Alex")
    assert G.n_people("Household") == 0 and not G.Gallery("Household")
    G.delete_gallery("Household")
    assert G.gallery_for("cam.mp4") is None and not (gdir / "Household").exists()


def test_gallery_rejects_path_traversal(gdir):
    assert G.slug("../x/..") == "x"                       # separators stripped: cannot escape the gallery root
    G.create_gallery("../../etc")
    assert not (gdir.parent.parent / "etc").exists() and (gdir / "etc").is_dir()
    with pytest.raises(ValueError):
        G.slug("..")


# ── rule gating + end-to-end with injected frames ───────────────────────────
def _obs_with_tracks(n_tracks, colours):
    dets = []
    for k in range(n_tracks):
        for i in range(6):
            dets.append(O.Det(t=float(i), cls="person", conf=.9, box=(.1 + .3 * k, .1, .3 + .3 * k, .9), tid=k + 1))
    return SimpleNamespace(video_path="v.mp4", duration=6.0, dets={"coco": dets}, extras={}, done={"basic", "coco"}, times=[float(i) for i in range(6)],
                           tracks=lambda model="coco", classes=None: {t: [d for d in dets if d.tid == t] for t in {d.tid for d in dets}})


def _frame(colours):
    fr = np.zeros((360, 640, 3), np.uint8)
    for k, c in enumerate(colours):
        x0 = int((.1 + .3 * k) * 640)
        fr[36:324, x0:x0 + int(.2 * 640)] = c
    return fr


def test_rule_without_gallery_emits_nothing(gdir):
    assert R.rule_stranger(_obs_with_tracks(1, [(1, 1, 1)]), {}, 3) == []
    G.create_gallery("Empty")
    assert R.rule_stranger(_obs_with_tracks(1, [(1, 1, 1)]), {"gallery": "Empty"}, 3) == []


def test_rule_flags_only_the_stranger(gdir, tmp_path, monkeypatch):
    eng = FakeEngine()
    G.create_gallery("Home")
    G.add_photo("Home", "Red", colour((20, 20, 220)), engine=eng)
    G.add_photo("Home", "Red", colour((30, 20, 210)), engine=eng)
    cols = [(20, 20, 215), (220, 20, 20)]      # track 1 = Red (known), track 2 = blue (stranger)
    obs = _obs_with_tracks(2, cols)
    frames = {float(i): _frame(cols) for i in range(6)}
    monkeypatch.setattr(R, "read_frames", lambda vp, ts, max_side=1920: {t: frames[t] for t in ts})
    monkeypatch.setattr(F, "get_engine", lambda kind=None: eng)
    cfg = {"gallery": "Home", "evidence_dir": str(tmp_path / "ev"), "report": [], "min_face_px": 10, "min_sharp": 0.0,
           "t_match": 0.99, "t_reject": 0.9, "max_yaw": 5}
    cands = R.rule_stranger(obs, cfg, 3)
    labels = {r["track_id"]: r["label"] for r in cfg["report"]}
    assert labels[1] == "known" and labels[2] == "stranger"
    assert len(cands) == 1 and cands[0].track_ids == [2] and cands[0].scenario_id == 3
    m = cands[0].meta
    assert m["identity"]["label"] == "stranger" and m["gallery"] == "Home" and m["bbox_timeline"] and cands[0].box
    assert all(__import__("os").path.isfile(p) for p in m["evidence_crops"])


def test_registry_gate_and_spec():
    assert enabled.status(3) == "candidate" and not enabled.is_enabled(3)
    assert detect(3, "/nonexistent.mp4", None, {"gallery": "x"}) == []        # gated before any model runs
    assert SPECS[3].scope == "sanity" and "gallery" in SPECS[3].needs
    assert SPECS[3].rule.__name__ == "rule_stranger"


def test_run_check_writes_alerts_and_audit(gdir, tmp_path, monkeypatch):
    eng = FakeEngine()
    G.create_gallery("Home")
    G.add_photo("Home", "Red", colour((20, 20, 220)), engine=eng)
    cols = [(220, 20, 20)]
    obs = _obs_with_tracks(1, cols)
    frames = {float(i): _frame(cols) for i in range(6)}
    monkeypatch.setattr(R, "read_frames", lambda vp, ts, max_side=1920: {t: frames[t] for t in ts})
    monkeypatch.setattr(F, "get_engine", lambda kind=None: eng)
    monkeypatch.setattr(stranger_check, "_obs", lambda vp, cd: obs)
    db = tmp_path / "db"
    db.mkdir()
    (db / "alerts.json").write_text(json.dumps([{"alert_id": "keep", "scenario_id": 11, "video_id": "other.mp4"},
                                                {"alert_id": "old", "scenario_id": 3, "video_id": "v.mp4"}]))
    s = stranger_check.run_check("v.mp4", "v.mp4", "Home", str(db), str(tmp_path), config={
        "min_face_px": 10, "min_sharp": 0.0, "t_match": 0.99, "t_reject": 0.9, "max_yaw": 5})
    al = json.loads((db / "alerts.json").read_text())
    ids = [a["alert_id"] for a in al]
    assert "keep" in ids and "old" not in ids and s["n_stranger"] == 1
    new = [a for a in al if a["scenario_id"] == 3][0]
    assert new["video_id"] == "v.mp4" and new["bbox"] and new["bbox_source"] == "detector" and new["identity"]["label"] == "stranger"
    # hidden from the feed while scenario 3 is a candidate
    from blue_lakehouse.alerts import load_alerts
    assert all(a["scenario_id"] != 3 for a in load_alerts(str(db)))
    with pytest.raises(ValueError):
        stranger_check.run_check("v.mp4", "v.mp4", "Nope", str(db), str(tmp_path))


@pytest.mark.skipif(not (F.MODELS / F.SFACE).exists(), reason="face models not downloaded")
def test_real_engine_runs_on_blank_image():
    eng = F.get_engine()
    assert eng.detect(np.full((240, 320, 3), 127, np.uint8)) == []
