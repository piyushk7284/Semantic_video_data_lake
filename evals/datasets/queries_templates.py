"""Template retrieval queries derived from labels, for videos without NL queries (used by scripts/eval_pipeline.py search).

fall -> 'a person falling' (fall intervals); person_vehicle / crowd_count -> 'a person walking' / 'a car' over the
labelled intervals (whole-video intervals when the label is coarse). Negatives get no queries.
"""
from __future__ import annotations

TEMPLATES = {
    "fall": [("a person falling", {"fall", "falling"})],
    "person_vehicle": [("a person walking", {"person", "walking", "person_walking"}), ("a car", {"car", "vehicle"})],
    "crowd_count": [("a person walking", None)],
}


def template_queries(rec: dict) -> list[dict]:
    out = []
    if rec.get("negative") or rec.get("media") == "audio":
        return out
    for text, labels in TEMPLATES.get(rec.get("scenario"), []):
        iv = [[i["start"], i["end"]] for i in rec.get("intervals", []) if labels is None or str(i.get("label", "")).lower() in labels]
        if not iv and labels is not None and rec["scenario"] == "person_vehicle":
            continue
        if iv:
            out.append(dict(text=text, intervals=iv))
    return out
