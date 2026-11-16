"""Audio-track rules for scenario 9 (baby/child cry) and 37 (glass breaking).

Candidates come from the trained tagger in `detectors.audio_events` (EfficientAT mn10_as, AudioSet
'Baby cry, infant cry' / 'Shatter' + 'Glass'). They carry the audio class, confidence and a bbox-free
evidence note. The candidate `box` stays None on purpose: the alert bbox is derived downstream by
`alerts.boxes.derive_box` (audio scenarios): a visible person region (cry: nearest person, e.g. the
carer/child) when a person is detected in the window, else the whole frame flagged
`fallback_full_frame` for audit. Nothing is invented here: sound has no image location.
Both scenarios are 'candidate' in enabled.json (cannot emit alerts) until the promotion bar is met.
"""
from __future__ import annotations

from .candidates import _mk

_LABEL = {9: ("cry", "infant/child cry"), 37: ("glass", "glass break/shatter")}
_REGION = {
    9: "person region if a person is tracked in the window (carer/child), else whole frame (fallback_full_frame)",
    37: "no reliable visual location for a sound: person nearest the event if any, else whole frame (fallback_full_frame)",
}
_CACHE: dict[str, dict] = {}


def _events(obs) -> dict | None:
    ev = obs.extras.get("audio") if "audio" in obs.extras else None
    if ev is not None and all("conf" in e for k in ("cry", "glass") for e in ev.get(k, [])):
        return ev
    if "audio" in obs.extras and ev is None:
        return None                      # shared pass found no audio track
    from blue_lakehouse.detectors import audio_events as ae
    p = str(obs.video_path)
    if p not in _CACHE:
        y, sr = ae.load_audio(p)
        _CACHE[p] = None if y is None else ae.compute_events(y, sr)
    return _CACHE[p]


def events_to_candidates(ev: dict | None, sid: int, obs, pad: float = 0.5):
    """Pure mapping (unit-testable): audio events -> Candidate list for scenario sid."""
    if not ev:
        return []
    key, human = _LABEL[sid]
    out = []
    for e in ev.get(key, []):
        a, b = max(0.0, e["start"] - pad), e["end"] + pad
        conf = float(e["conf"])
        out.append(_mk(sid, obs, a, b, conf,
                       f"audio tagger: {human} {a:.1f}-{b:.1f}s conf {conf:.2f}", ev=[e["start"], (e["start"] + e["end"]) / 2, e["end"]],
                       audio=True, audio_class=key, audio_conf=conf, audio_span=[e["start"], e["end"]],
                       evidence_note="audio-only evidence (no bbox from sound); " + _REGION[sid]))
    return out


def rule_audio(obs, cfg, sid):
    return events_to_candidates(_events(obs), sid, obs)
