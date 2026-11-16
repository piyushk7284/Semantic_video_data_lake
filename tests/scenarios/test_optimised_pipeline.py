"""Shared single-decode pass, observation cache, shared-sheet batching of VLM questions (no models/GPU)."""
import json

import cv2
import numpy as np

from blue_lakehouse.scenarios import Candidate, observations as O, verify_batch as VB
from blue_lakehouse.scenarios.observations import Det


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


def C(sid, ev=(1.0, 2.0, 3.0), box=None, vid="a.mp4"):
    return Candidate(scenario_id=sid, video_path=vid, start_ts=ev[0], end_ts=ev[-1], evidence_ts=list(ev), box=box, reason="r")


def test_plan_skips_sanity_groups_shared_sheets_and_isolates_pet():
    items = [("k1", C(4)), ("k2", C(26)), ("k3", C(26, ev=(5, 6, 7))), ("k4", C(34)), ("k5", C(17)), ("k6", C(17))]
    groups, skipped = VB.plan(items)
    assert [k for k, _ in skipped] == ["k4"]                       # 34 is sanity scope
    sizes = sorted(len(g) for g in groups)
    assert sizes == [1, 1, 1, 2]                                    # {4,26} share; k3 alone; pet calls never combine
    assert all(len({c.scenario_id for _, c in g}) == len(g) for g in groups)


class FakeClient:
    def __init__(self, answers):
        self.answers, self.calls = answers, 0

    def ask(self, paths, prompt, max_tokens=100):
        self.calls += 1
        return self.answers(prompt)


def test_parse_combined_tolerates_truncation():
    raw = '[{"id": 4, "verdict": "yes", "confidence": 0.9, "reason": "open"}, {"id": 26, "verdict": "no", "confi'
    assert VB.parse_combined(raw, [4, 26]) == {4: ("yes", 0.9, "open")}


def test_verify_group_combined_and_fallback(tmp_path, monkeypatch):
    V = VB.V
    monkeypatch.setattr(V, "make_contact_sheet", lambda c, d=None, crop=True: ("sheet.jpg", ["f.jpg"]))
    g = [("k1", C(4)), ("k2", C(26))]
    full = json.dumps([{"id": 4, "verdict": "yes", "confidence": 0.8, "reason": "a"},
                       {"id": 26, "verdict": "no", "confidence": 0.7, "reason": "b"}])
    cl = FakeClient(lambda p: full)
    r = VB.verify_group(g, cl)
    assert cl.calls == 1 and r["k1"].verdict == "yes" and r["k2"].verdict == "no"
    # missing answer for 26 -> one extra single-question call, which parses the reference JSON format
    part = json.dumps([{"id": 4, "verdict": "yes", "confidence": 0.8, "reason": "a"}])
    cl2 = FakeClient(lambda p: part if "independent tasks" in p else '{"verdict": "no", "confidence": 0.9, "reason": "x"}')
    r2 = VB.verify_group(g, cl2)
    assert cl2.calls == 2 and r2["k2"].verdict == "no" and r2["k2"].confidence == 0.9
    cl3 = FakeClient(lambda p: '{"verdict": "no", "confidence": 0.9, "reason": "x"}')
    VB.verify_group(g, cl3, combine=False)
    assert cl3.calls == 2


def test_contact_sheet_reused_via_sidecar(tmp_path):
    p = _video(tmp_path)
    c = Candidate(scenario_id=4, video_path=p, start_ts=1.0, end_ts=4.0, evidence_ts=[1.0, 2.0, 3.0])
    V = VB.V
    s1, f1 = V.make_contact_sheet(c, str(tmp_path / "ev"), True)
    assert s1 and len(f1) == 3
    import os
    m = os.path.getmtime(s1)
    s2, f2 = V.make_contact_sheet(c, str(tmp_path / "ev"), True)
    assert (s2, f2) == (s1, f1) and os.path.getmtime(s1) == m      # second call did not re-decode / rewrite


def test_prefetch_never_raises():
    VB.prefetch([("k", C(4, vid="/nonexistent.mp4"))], None, True)
