"""Compact 'Correct' / 'Not correct' controls for result cards and alerts (per-camera feedback, scenarios/feedback.py)."""
from __future__ import annotations

import streamlit as st

from vitasense.scenarios import feedback as FB


def hidden(item: dict) -> bool:
    """True when the operator already rejected an overlapping span of this source+scenario."""
    try:
        return FB.rejected(item.get("video_id", ""), item.get("scenario_id"), float(item.get("start", 0)), float(item.get("end", 0)))
    except Exception:
        return False


def _submit(item: dict, kind: str) -> None:
    sid = int(item.get("scenario_id") or 0)
    s, e = float(item.get("start", 0)), float(item.get("end", 0))
    sig = None
    try:
        sig = FB.event_signature(item.get("video_path", ""), s, e, item.get("bbox"), sid)
    except Exception:
        sig = None
    finally:
        try:
            from vitasense.scenarios import verifier as V
            V.unload()      # keep the 8 GB machine light: the verifier model is only needed for this one embedding
        except Exception:
            pass
    n = FB.add(item.get("video_id", ""), sid, sig, kind, s, e)
    st.toast(("Marked not correct: similar events from this camera will be rejected." if kind == "neg"
              else "Marked correct: similar events from this camera get a slightly lower threshold.") + f" ({n['neg']} rejected, {n['pos']} confirmed)")


def buttons(item: dict, key: str, fragment: bool = False) -> None:
    """Two small buttons. 'Not correct' hides the item immediately (the caller filters with `hidden`)."""
    a, b = st.columns(2)
    if a.button(":material/thumb_up:", key=f"fbp_{key}", help="Correct: this is a real event", use_container_width=True):
        with st.spinner("Saving…"):
            _submit(item, "pos")
    if b.button(":material/thumb_down:", key=f"fbn_{key}", help="Not correct: a false alarm / wrong result for this camera",
                use_container_width=True):
        with st.spinner("Saving…"):
            _submit(item, "neg")
        st.rerun(scope="fragment" if fragment else "app")
