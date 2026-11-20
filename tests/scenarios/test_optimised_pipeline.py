"""Shared single-decode pass, observation cache, pass subsets (no models/GPU)."""
import cv2
import numpy as np

from vitasense.scenarios import Candidate, observations as O
from vitasense.scenarios.observations import Det


def _video(tmp_path, n=80, fps=10):
    p = str(tmp_path / "v.mp4")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    for i in range(n):
        fr = np.full((180, 320, 3), 40 + (i % 7) * 3, np.uint8)
        if i in (30, 31):
            fr[50:100, 100:200] = 255            # bright flash
        w.write(fr)
    w.release()
    return p


class _FakeInfer:
    def __init__(self, kind, device=None):
        self.kind = kind

    def __call__(self, fr, t):
        return [Det(t=round(t, 3), cls="person", conf=0.9, box=(0.1, 0.1, 0.3, 0.5), tid=1)]

    def reset(self):
        pass


def test_shared_pass_matches_sequential_functions(tmp_path, monkeypatch):
    p = _video(tmp_path)
    monkeypatch.setattr(O, "_Infer", _FakeInfer)
    a = O.new_obs(p)
    O.run_shared_pass(a, ("coco", "fire"))
    b = O.new_obs(p)
    O.run_basic_pass(b)
    assert a.times == b.times and np.allclose(a.luma, b.luma) and np.allclose(a.motion, b.motion)
    assert a.flash == O.flash_scan(p, 10.0) and a.flash
    assert len(a.gray) == len(a.times) and {"coco", "fire", "flash", "gray", "basic"} <= a.done
    assert [d.t for d in a.dets["coco"]] == a.times


def test_obs_cache_roundtrip_and_content_key(tmp_path, monkeypatch):
    p = _video(tmp_path)
    monkeypatch.setattr(O, "_Infer", _FakeInfer)
    o = O.new_obs(p)
    O.run_shared_pass(o, ("coco",))
    cp = O.obs_cache_path(tmp_path / "c", p, 2.0)
    O.save_obs(o, cp)
    r = O.load_obs(cp, p)
    assert r.times == o.times and r.flash == o.flash and len(r.dets["coco"]) == len(o.dets["coco"])
    q = str(tmp_path / "copy.mp4")
    (tmp_path / "copy.mp4").write_bytes((tmp_path / "v.mp4").read_bytes())
    assert O.obs_cache_path(tmp_path / "c", q, 2.0) == cp          # key = content, not path


def test_candidate_coerces_stringified_numbers():
    c = Candidate(scenario_id=4, video_path="x", start_ts="1.5", end_ts="3", evidence_ts=["1", "2"], box=["0.1", "0.2", "0.3", 1])
    assert c.box == [0.1, 0.2, 0.3, 1.0] and c.start_ts == 1.5 and c.evidence_ts == [1.0, 2.0]


def test_prepare_observations_pass_subset_and_full_cache_reuse(tmp_path, monkeypatch):
    from vitasense import scenarios as S
    p = _video(tmp_path)
    monkeypatch.setattr(O, "_Infer", _FakeInfer)
    seen = []
    real = O.run_shared_pass
    monkeypatch.setattr(O, "run_shared_pass", lambda obs, passes, *a, **k: (seen.append(list(passes)), real(obs, passes, *a, **k))[1])
    cache = str(tmp_path / "c")
    obs = S.prepare_observations(p, {}, cache_dir=cache, passes={"coco", "gallery"})      # no audio -> no helper process
    assert seen == [["coco"]] and "coco" in obs.done and "fire" not in obs.done
    t = {}
    S.prepare_observations(p, {}, cache_dir=cache, passes={"coco"}, timings=t)            # subset cache hit
    assert t["cached"] and len(seen) == 1
