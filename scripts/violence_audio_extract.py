#!/usr/bin/env python
"""Cache AudioSet probabilities (EfficientAT mn10_as, 2 s window / 0.5 s hop) for every fight-eval video that has an audio track.
    PYTHONPATH=src scripts/heavy.sh .venv/bin/python scripts/violence_audio_extract.py
Output: evals/results/_cache/violence/audio/<md5(video)>.npz {centres, P[N,527] float16, dur}; videos without audio get an empty marker."""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_pipeline as E  # noqa: E402
from eval_violence import fight_records  # noqa: E402

OUT = E.CACHE / "violence" / "audio"


def path_for(rec_video: str) -> Path:
    return OUT / (hashlib.md5(rec_video.encode()).hexdigest()[:16] + ".npz")


def main():
    from vitasense.detectors import audio_events as ae
    OUT.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    for r in fight_records():
        p = path_for(r["video"])
        if p.exists():
            continue
        vp = str(E.vid_path(r))
        try:
            y, sr = ae.load_audio(vp)
        except Exception as e:  # noqa: BLE001
            print("audio load failed", r["video"], e)
            y = None
        if y is None:
            np.savez(p, centres=np.zeros(0), P=np.zeros((0, 527), np.float16), dur=0.0)
        else:
            c, P = ae.window_probs(y, sr)
            np.savez(p, centres=c, P=P.astype(np.float16), dur=len(y) / sr)
        n += 1
        if n % 10 == 0:
            print(f"[{time.time() - t0:.0f}s] {n} done", flush=True)
    print(f"done {n} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
