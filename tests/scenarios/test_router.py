"""Query router (scenarios/router.py + answers.json): lexical stage, typo correction, semantic decision rule, table integrity, and the measured floor on
the held-out router eval (evals/router/queries.jsonl)."""
import importlib
import json
from pathlib import Path

import pytest

from vitasense.scenarios import router as R
from vitasense.scenarios.registry import SCENARIOS

ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------ table integrity
def test_every_route_is_well_formed():
    for rid, sp in R.specs().items():
        assert sp["answer"] in ("identity", "events", "alerts", "lake"), rid
        assert sp.get("phrases"), rid
        if sp.get("sid") is not None:
            assert int(sp["sid"]) in SCENARIOS, f"route {rid}: scenario {sp['sid']} is not in the registry"
        if sp["answer"] == "identity":
            assert sp["identity_intent"] in ("stranger", "known", "all"), rid
        if sp["answer"] == "events":
            mod = importlib.import_module(f"vitasense.scenarios.{sp['provider']}")
            assert all(callable(getattr(mod, f, None)) for f in ("events", "compute", "version")), f"{sp['provider']} lacks the provider interface"
            assert sp.get("badge") and sp.get("class_label") and sp.get("event_prefix"), rid
    assert R.providers() == sorted({sp["provider"] for sp in R.specs().values() if sp["answer"] == "events"})


def test_each_sid_has_one_route():
    sids = [sp["sid"] for sp in R.specs().values() if sp.get("sid") is not None]
    assert len(sids) == len(set(sids))
    assert R.route_for_sid(30)[0] == "30" and R.route_for_sid(999) is None


def test_filters_reference_registry_scenarios():
    labels = [f["label"] for f in R.filters()]
    assert len(labels) == len(set(labels)) and "Fight" in labels and "Weapon" in labels


# ------------------------------------------------------------------------------------------ lexical stage
@pytest.mark.parametrize("q,rid", [
    ("gun", "27"), ("a man with a gun", "27"), ("show me the pistol", "27"),
    ("person falling", "6"), ("someone fell", "6"), ("man down", "6"),
    ("fight", "30"), ("people fighting", "30"), ("brawl", "30"), ("punching and kicking", "30"),
    ("aggression", "53"), ("someone hitting someone", "53"),
    ("vandalism", "54"), ("graffiti", "54"), ("tampering with a parked car", "54"),
    ("driver on phone", "51"), ("texting while driving", "51"),
    ("known people in the video", "52"), ("stranger", "3"), ("who is in the video", "identity_all"),
    ("cat", "17"), ("dogs playing", "17"),
])
def test_lexical_routes(q, rid):
    assert R.lexical(q).id == rid


@pytest.mark.parametrize("q", ["person", "car", "black car", "a man in a blue jacket", "forklift", "fire", "smoke", "", "   "])
def test_generic_queries_are_not_routed_lexically(q):
    assert R.lexical(q) is None


def test_priority_beats_phrase_length():
    # "people in the video" (identity_all) is longer than "known people" (known person) but names a more specific route
    assert R.lexical("known people in the video").id == "52"


def test_typos_are_corrected_against_the_route_vocabulary():
    assert R.correct("figth") == "fight"
    assert R.correct("agression") == "aggression"
    assert R.lexical("figth").id == "30" and R.lexical("pet agression") is not None
    assert R.correct("red shirt") == "red shirt"            # real English words are never "corrected"
    assert R.correct("person walking") == "person walking"


def test_stemming_matches_inflections():
    assert R.lexical("dogs").id == "17" and R.lexical("falling").id == "6" and R.lexical("vandalising a car").id == "54"


# ------------------------------------------------------------------------------------------ semantic decision rule (pure)
def _sc(routes, generic=0.2):
    return {"routes": routes, "generic": generic}


def test_decide_requires_absolute_similarity_generic_margin_and_runner_up_margin():
    cfg = dict(semantic_min=0.7, semantic_margin_generic=0.1, semantic_margin_second=0.05)
    assert R.decide(_sc({"30": 0.85, "53": 0.5}), cfg) == "30"
    assert R.decide(_sc({"30": 0.65, "53": 0.2}), cfg) is None              # too weak
    assert R.decide(_sc({"30": 0.85, "53": 0.2}, generic=0.8), cfg) is None  # a plain object query is at least as close
    assert R.decide(_sc({"30": 0.85, "53": 0.83}), cfg) is None             # ambiguous between two routes
    assert R.decide(_sc({}), cfg) is None


def test_routing_degrades_to_lexical_when_the_encoder_is_unavailable(monkeypatch):
    monkeypatch.setattr(R, "semantic_scores", lambda q: (_ for _ in ()).throw(OSError("offline")))
    assert R.route("a man with a gun").id == "27"            # lexical still works
    assert R.route("he tumbled to the ground") is None       # semantic stage skipped, ordinary search answers


# ------------------------------------------------------------------------------------------ measured floor on the router eval
def _encoder_available():
    try:
        R.semantic_scores("fight")
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _encoder_available(), reason="sentence-embedding model not available offline")
def test_router_eval_floor_on_held_out_queries():
    rows = [json.loads(l) for l in open(ROOT / "evals/router/queries.jsonl")]
    test = [r for r in rows if r["split"] == "test"]
    assert len(test) >= 100
    pred = {r["q"]: R.route(r["q"]) for r in test}
    pos = [r for r in test if r["expect"] is not None]
    neg = [r for r in test if r["expect"] is None]
    correct = sum(pred[r["q"]] is not None and pred[r["q"]].id == r["expect"] for r in pos)
    wrong = sum(pred[r["q"]] is not None and pred[r["q"]].id != r["expect"] for r in pos)
    false_route = sum(pred[r["q"]] is not None for r in neg)
    # measured 57/80 correct, 1 wrong, 1/40 generic queries routed (evals/results/router_eval.md); floors leave a little slack
    assert correct >= 52 and wrong <= 3 and false_route <= 3, (correct, wrong, false_route)
