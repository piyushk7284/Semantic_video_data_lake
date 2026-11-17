"""bootstrap_ci: video-level resampling CIs for precision / recall / false-alarm-video rate."""
from vitasense.evals import metrics as M


def test_bootstrap_ci_brackets_point_estimate_and_is_deterministic():
    rows = [(1, 0, 0)] * 12 + [(0, 0, 1)] * 8 + [(0, 1, 0)] * 3 + [(0, 0, 0)] * 17      # 12 hit, 8 missed, 3 FA videos, 17 clean negatives
    ci = M.bootstrap_ci(rows, n=400, seed=1)
    assert ci == M.bootstrap_ci(rows, n=400, seed=1)
    lo, hi = ci["recall"]
    assert lo < 0.6 < hi and 0 <= lo and hi <= 1
    lo, hi = ci["fa_video_rate"]
    assert lo < 3 / 20 < hi
    assert M.bootstrap_ci([]) == {}
