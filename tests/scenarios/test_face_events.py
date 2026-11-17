from vitasense.scenarios import face_events as FE

NAMES = ["Hannah Cloke"]


def test_identity_intents():
    assert FE.intent("stranger", NAMES) == {"kind": "stranger", "person": None}
    assert FE.intent("unknown person near the door", NAMES)["kind"] == "stranger"
    assert FE.intent("where is Hannah", NAMES) == {"kind": "person", "person": "Hannah Cloke"}
    assert FE.intent("hannah cloke", NAMES)["kind"] == "person"
    assert FE.intent("known person", NAMES)["kind"] == "known"
    assert FE.intent("who is in the video", NAMES)["kind"] == "all"


def test_non_identity_queries_fall_through():
    for q in ("person", "car", "driver using phone", "fire"):
        assert FE.intent(q, NAMES) is None


def test_scenario_52_registered_as_candidate_and_specialist_verified():
    from vitasense.scenarios import enabled, verifier
    from vitasense.scenarios.specs import SPECS
    assert enabled.status(52) == "candidate" and 52 in verifier.SPECIALIST_ONLY
    assert SPECS[52].rule.__name__ == "rule_known_person"
