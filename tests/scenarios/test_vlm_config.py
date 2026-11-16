import importlib
import cv2
import numpy as np

V = importlib.import_module("blue_lakehouse.scenarios.verify")
from blue_lakehouse.scenarios.schema import Candidate


def _cand(sid):
    return Candidate(scenario_id=sid, video_path="x.mp4", start_ts=0, end_ts=1, reason="r")


def test_short_prompt_is_shorter_and_keeps_question():
    c = _cand(20)
    full, short = V.build_prompt(c, 3, "full"), V.build_prompt(c, 3, "short")
    assert len(short) < len(full) * 0.8
    assert V.QUESTIONS[20] in short and "uncertain" in short and "verdict" in short


def test_vlm_image_scales_only_non_critical(tmp_path):
    p = str(tmp_path / "s.jpg")
    cv2.imwrite(p, np.zeros((240, 960, 3), np.uint8))
    out = V.vlm_image(p, [20], str(tmp_path))
    assert out != p and cv2.imread(out).shape[1] == int(960 * V.VLM_SCALE)
    assert V.vlm_image(p, [45], str(tmp_path)) == p      # fire stays full-res
    assert V.vlm_image(p, [20, 38], str(tmp_path)) == p  # any critical scenario in a combined call


def test_default_model_env(monkeypatch):
    from blue_lakehouse.vlm import agent_query as aq
    assert aq.SUPPORTED_VLM_MODELS[0] == "mlx-community/Qwen3-VL-4B-Instruct-4bit"
    monkeypatch.setenv("BLUE_VLM_MODEL", "foo/bar")
    assert aq.VLMVerifierM1().requested_model_id == "foo/bar"
