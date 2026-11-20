from vitasense.scenarios import face_events as FE

NAMES = ["Hannah Cloke"]


def _intent(q):
    from vitasense.scenarios import router
    return FE.intent(q, NAMES, router.route(q))


def test_identity_intents():
    assert _intent("stranger") == {"kind": "stranger", "person": None}
    assert _intent("unknown person near the door")["kind"] == "stranger"
    assert _intent("where is Hannah") == {"kind": "person", "person": "Hannah Cloke"}
    assert _intent("hannah cloke")["kind"] == "person"
    assert _intent("known person")["kind"] == "known"
    assert _intent("who is in the video")["kind"] == "all"


def test_non_identity_queries_fall_through():
    for q in ("person", "car", "driver using phone", "fire", "fight", "a man with a gun"):
        assert _intent(q) is None


def test_scenario_52_registered_as_validated_and_specialist_verified():
    from vitasense.scenarios import enabled, verifier
    from vitasense.scenarios.specs import SPECS
    assert enabled.status(52) == "validated" and 52 in verifier.SPECIALIST_ONLY
    assert SPECS[52].rule.__name__ == "rule_known_person"
