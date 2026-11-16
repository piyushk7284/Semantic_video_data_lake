"""Shared data types for the scenario detect -> verify pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Protocol, runtime_checkable


@dataclass
class Candidate:
    """A cheap, rule-based hypothesis that scenario `scenario_id` happened in [start_ts, end_ts]."""
    scenario_id: int
    video_path: str
    start_ts: float
    end_ts: float
    score: float = 0.5                 # rule confidence 0..1 (NOT a calibrated probability)
    reason: str = ""                   # human-readable why the rule fired
    evidence_ts: list[float] = field(default_factory=list)   # 1-3 timestamps to show the VLM
    box: list[float] | None = None     # normalised [x1,y1,x2,y2] focus region (None = full frame)
    track_ids: list[int] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        # candidates.json written with json default=str turned numpy floats into strings: coerce back
        self.start_ts, self.end_ts = float(self.start_ts), float(self.end_ts)
        self.evidence_ts = [float(x) for x in (self.evidence_ts or [])]
        if self.box is not None:
            self.box = [float(x) for x in self.box]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Verification:
    scenario_id: int
    verdict: str                       # "yes" | "no" | "uncertain"
    confidence: float
    reason: str
    evidence_paths: list[str] = field(default_factory=list)
    sheet_path: str = ""
    raw: str = ""
    scope: str = "verify"              # "verify" = VLM can confirm; "sanity" = VLM only sanity-checks a rule/count

    def to_dict(self) -> dict:
        return asdict(self)


@runtime_checkable
class VLMClient(Protocol):
    """Pluggable VLM. `ask` gets 1 image path (a contact sheet) + prompt, returns raw text."""
    def ask(self, image_paths: list[str], prompt: str, max_tokens: int = 120) -> str: ...
