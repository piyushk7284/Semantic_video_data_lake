"""Enabled-scenarios registry gate. Single source of truth: enabled.json (statuses below).
Light on purpose (json only) so alerts/UI can import it without models. Anything not listed is disabled."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

STATUSES = ("validated", "candidate", "withdrawn", "needs_revalidation")
_PATH = Path(__file__).with_name("enabled.json")


@lru_cache(maxsize=1)
def load() -> dict[int, dict]:
    try:
        raw = json.loads(_PATH.read_text()).get("scenarios", {})
    except (OSError, ValueError):
        return {}
    return {int(k): v for k, v in raw.items()}


def reload() -> None:
    load.cache_clear()


def status(scenario_id) -> str:
    """validated | candidate | withdrawn | needs_revalidation; unknown ids are 'withdrawn'."""
    try:
        return load().get(int(scenario_id), {}).get("status", "withdrawn")
    except (TypeError, ValueError):
        return "withdrawn"


def is_enabled(scenario_id, include_candidates: bool = False) -> bool:
    st = status(scenario_id)
    return st == "validated" or (include_candidates and st in ("candidate", "needs_revalidation"))


def is_flag_tier(scenario_id) -> bool:
    """True for scenarios that may emit low-confidence FLAGS (never validated alerts) although not validated:
    enabled.json entry carries "flag_tier": true (weapon 27). Flags are stored separately (flags.json) and labelled."""
    try:
        return bool(load().get(int(scenario_id), {}).get("flag_tier")) and status(scenario_id) != "withdrawn"
    except (TypeError, ValueError):
        return False


def is_alert_unvalidated(scenario_id) -> bool:
    """True for scenarios that emit ALERTS although they have not cleared the promotion bar (enabled.json "alert_unvalidated": true).
    Their alerts are always labelled 'unvalidated' (precision/recall caveats in evals/validation/<id>.md)."""
    try:
        return bool(load().get(int(scenario_id), {}).get("alert_unvalidated")) and status(scenario_id) != "withdrawn"
    except (TypeError, ValueError):
        return False


def is_alerting(scenario_id) -> bool:
    """May produce alerts shown in the Alerts feed: validated, or explicitly allowed as an unvalidated alert."""
    return is_enabled(scenario_id) or is_alert_unvalidated(scenario_id)


def reason(scenario_id) -> str:
    e = load().get(int(scenario_id), {})
    return e.get("reason") or ("not in enabled registry" if not e else "")


def info(scenario_id) -> dict:
    return {"status": status(scenario_id), "reason": reason(scenario_id),
            **{k: load().get(int(scenario_id), {}).get(k) for k in ("validation_evidence", "rule_hash")}}


def enabled_ids(include_candidates: bool = False) -> list[int]:
    return sorted(i for i in load() if is_enabled(i, include_candidates))


def suppressed() -> dict[int, str]:
    """id -> reason for every non-validated scenario (alerts for these are dropped)."""
    return {i: reason(i) for i in load() if not is_enabled(i)}
