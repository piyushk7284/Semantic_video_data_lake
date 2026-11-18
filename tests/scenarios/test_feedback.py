"""Per-camera operator feedback (scenarios/feedback.py) and its verifier hook."""
import numpy as np
import pytest

from vitasense.scenarios import feedback as FB, verifier as V
from vitasense.scenarios.schema import Candidate


@pytest.fixture(autouse=True)
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("VITASENSE_STATE_DIR", str(tmp_path))


def vec(seed, noise=0.0, base=None):
    r = np.random.default_rng(seed)
    v = r.normal(size=512).astype(np.float32) if base is None else base + noise * r.normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


def test_add_counts_and_supersede():
    a = vec(1)
    assert FB.add("cam.mp4", 6, a, "neg", 10, 13) == {"neg": 1, "pos": 0}
    assert FB.counts("cam.mp4") == {"neg": 1, "pos": 0} and FB.counts("other.mp4") == {"neg": 0, "pos": 0}
    assert FB.add("cam.mp4", 6, a, "pos", 10.5, 12.5) == {"neg": 0, "pos": 1}     # operator changed their mind about that span


def test_rejected_overlap_only_for_same_source_and_span():
    FB.add("cam.mp4", 6, vec(1), "neg", 10, 13)
    assert FB.rejected("cam.mp4", 6, 11, 14) and FB.rejected("cam.mp4", None, 11, 14)
    assert not FB.rejected("cam.mp4", 6, 30, 33) and not FB.rejected("cam.mp4", 51, 11, 14) and not FB.rejected("x.mp4", 6, 11, 14)


def test_judge_rejects_repeat_not_different_look():
    a = vec(1)
    FB.add("cam.mp4", 6, a, "neg", 10, 13)
    same = vec(2, 0.005, a)                  # tiny jitter: the same false alarm again
    other = vec(3)                           # unrelated look
    near = vec(4, 0.12, a)                   # same room/person, different event: must NOT be rejected
    assert FB.judge("cam.mp4", 6, same)[0]
    assert float(near @ a) < FB.NEG_SIM and not FB.judge("cam.mp4", 6, near)[0]
    assert not FB.judge("cam.mp4", 6, other)[0] and not FB.judge("cam.mp4", 51, a)[0] and not FB.judge("x.mp4", 6, a)[0]


def test_positives_lower_threshold_bounded_and_negative_wins():
    a = vec(1)
    for i in range(10):
        FB.add("cam.mp4", 6, a, "pos", 10 * i, 10 * i + 2)
    rej, d, _, _ = FB.judge("cam.mp4", 6, a)
    assert not rej and -FB.POS_MAX - 1e-9 <= d < 0
    assert V._eff_thr(0.8, d) == pytest.approx(0.8 + d) and V._eff_thr(0.1, -0.06) == 0.1      # never below the floor / own threshold
    FB.add("cam.mp4", 6, a, "neg", 200, 203)
    assert FB.judge("cam.mp4", 6, a)[0]


def test_store_capped():
    for i in range(FB.CAP + 5):
        FB.add("cam.mp4", 6, vec(i), "neg", 10 * i, 10 * i + 2)
    assert len(FB.entries("cam.mp4", 6, "neg")) == FB.CAP


def test_verifier_gate_uses_feedback(monkeypatch):
    c = Candidate(scenario_id=6, video_path="/x/cam.mp4", start_ts=10, end_ts=13, score=0.9)
    monkeypatch.setattr(V, "extract_evidence", lambda *a, **k: ["e0.jpg"])
    a = vec(1)
    monkeypatch.setattr(V.EmbCache, "get", lambda self, paths: np.stack([a]))
    assert V._feedback_gate(c, 6, "ev", None, None, {})[0] is None            # nothing stored: free, no embedding work
    FB.add("cam.mp4", 6, a, "neg", 10, 13)
    why, delta, _, _ = V._feedback_gate(c, 6, "ev", None, None, {})
    assert why and "operator feedback" in why and delta == 0.0
    monkeypatch.setattr(V, "_cal", lambda sid: {"mode": "specialist", "threshold": 0.5})
    v = V.verify_candidate(c, "ev")
    assert v.verdict == "no" and v.method == "feedback"
    c2 = Candidate(scenario_id=6, video_path="/x/other.mp4", start_ts=10, end_ts=13, score=0.9)
    assert V.verify_candidate(c2, "ev").verdict == "yes"                       # another camera is unaffected
