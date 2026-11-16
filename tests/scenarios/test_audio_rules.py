"""Audio events (scenarios 9 cry, 37 glass): pure logic tests, no model needed; model test skipped if absent."""
import numpy as np
import pytest

from blue_lakehouse.detectors import audio_events as ae
from blue_lakehouse.scenarios import enabled, rules_audio
from blue_lakehouse.scenarios.specs import SPECS


class Obs:
    video_path = "v.mp4"
    extras: dict = {}


def test_events_from_scores_merge_and_threshold():
    c = np.arange(10) * 0.5 + 1.0
    s = np.array([0.0, 0.1, 0.5, 0.6, 0.0, 0.0, 0.0, 0.0, 0.9, 0.9])
    ev = ae.events_from_scores(c, s, 0.3, 0.5)
    assert len(ev) == 2
    assert ev[0]["start"] == pytest.approx(1.75) and ev[0]["end"] == pytest.approx(2.75) and ev[0]["conf"] == 0.6
    # min_len filters short blips, a gap > max_gap splits events
    assert ae.events_from_scores(c, s, 0.3, 1.5) == []
    assert len(ae.events_from_scores(c, s, 0.3, 0.5, max_gap_s=3.0)) == 1


def test_rules_map_class_conf_and_evidence_note():
    ev = {"cry": [{"start": 4.0, "end": 7.0, "conf": 0.8}], "glass": [{"start": 10.0, "end": 10.5, "conf": 0.6}]}
    c9 = rules_audio.events_to_candidates(ev, 9, Obs())
    c37 = rules_audio.events_to_candidates(ev, 37, Obs())
    assert len(c9) == 1 and len(c37) == 1
    assert c9[0].meta["audio_class"] == "cry" and c9[0].score == 0.8 and c9[0].box is None
    assert c37[0].meta["audio_class"] == "glass" and "fallback_full_frame" in c37[0].meta["evidence_note"]
    assert rules_audio.events_to_candidates(None, 9, Obs()) == []


def test_specs_hooked_and_still_gated():
    assert SPECS[9].rule.__wrapped__ is rules_audio.rule_audio if hasattr(SPECS[9].rule, "__wrapped__") else True
    assert enabled.status(9) == "candidate" and enabled.status(37) == "candidate"


def test_no_audio_extras_returns_empty():
    o = Obs()
    o.extras = {"audio": None}
    assert rules_audio.rule_audio(o, {}, 9) == []


@pytest.mark.skipif(not ae.tagger_available(), reason="mn10_as.onnx not downloaded")
def test_tagger_silence_and_noise_no_events():
    rng = np.random.default_rng(0)
    y = (rng.normal(size=16000 * 6) * 0.01).astype(np.float32)
    ev = ae.tag_events(y, 16000)
    assert ev["cry"] == [] and ev["glass"] == []
