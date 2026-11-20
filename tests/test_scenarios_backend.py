#!/usr/bin/env python3
"""
Unit and integration verification for the 4 demonstration scenarios:
1. Child unattended near balcony/window (child_balcony_risk)
2. Pet activity monitoring (pet_monitoring)
3. Elderly wandering at night (elderly_wandering)
4. Intrusion alert during night mode (night_intrusion)
"""

import sys
import torch
from vitasense.scenarios.registry import SCENARIO_ENGINE, SCENARIOS
from vitasense.lake.data_lake import parse_attribute_query, SemanticVideoDataLake, is_night_video

def test_scenario_definitions():
    print("\n[+] Checking Scenario Registry Definitions...")
    s16 = SCENARIOS[16]
    assert s16["tag"] == "child_balcony_risk"
    assert s16["base_class"] == "person"
    assert "child near balcony" in s16["keywords"]
    assert "adult standing indoors" in s16["neg_prompt"]

    s17 = SCENARIOS[17]
    assert s17["tag"] == "pet_monitoring"
    assert s17["base_class"] == "animal"
    assert "dog" in s17["detected_classes"] and "cat" in s17["detected_classes"]
    assert "dog barking" in s17["keywords"]

    s18 = SCENARIOS[18]
    assert s18["tag"] == "elderly_wandering"
    assert s18["base_class"] == "person"
    assert "elderly wandering at night" in s18["keywords"]
    assert "daytime sunlight" in s18["neg_prompt"]

    s19 = SCENARIOS[19]
    assert s19["tag"] == "night_intrusion"
    assert s19["base_class"] == "person"
    assert "night intrusion" in s19["keywords"]
    assert "daylight" in s19["neg_prompt"]
    print("    PASSED: All 4 scenario registry definitions verified.")


def test_scenario_matching():
    print("\n[+] Checking Scenario Query Matching...")
    queries = {
        "child unattended near balcony": 16,
        "kid at window": 16,
        "pet activity monitoring": 17,
        "dog barking": 17,
        "cat jumping": 17,
        "elderly wandering at night": 18,
        "dementia wandering": 18,
        "night intrusion": 19,
        "intruder in the dark": 19,
    }
    for q, expected_id in queries.items():
        m = SCENARIO_ENGINE.match_scenario(q)
        assert m is not None, f"Query '{q}' failed to match any scenario"
        assert m["id"] == expected_id, f"Query '{q}' matched {m['id']} instead of {expected_id}"
        print(f"    '{q}' -> Matched Scenario {m['id']}: {m['badge']} {m['name']}")
    print("    PASSED: Scenario query matching verified.")


def test_parse_attribute_query():
    print("\n[+] Checking parse_attribute_query() for the 4 Scenarios...")
    test_cases = [
        ("child unattended near balcony", True, "person"),
        ("kid at window", True, "person"),
        ("toddler balcony", True, "person"),
        ("pet activity monitoring", True, "animal"),
        ("dog barking", True, "dog"),          # a named species keeps its own class
        ("cat jumping", True, "cat"),
        ("elderly wandering at night", True, "person"),
        ("night pacing", True, "person"),
        ("night intrusion", True, "person"),
        ("prowler in the dark", True, "person"),
    ]
    for q, exp_is_attr, exp_base in test_cases:
        is_attr, base_class, attr_term, neg_prompt = parse_attribute_query(q)
        assert is_attr == exp_is_attr, f"Query '{q}': is_attr expected {exp_is_attr}, got {is_attr}"
        assert base_class == exp_base, f"Query '{q}': base_class expected {exp_base}, got {base_class}"
        assert len(neg_prompt) > 10, f"Query '{q}': neg_prompt is empty or too short: '{neg_prompt}'"
        print(f"    '{q}' -> base_class='{base_class}', attr='{attr_term}', neg='{neg_prompt[:40]}...'")
    print("    PASSED: parse_attribute_query() verified.")


def test_compute_class_alignment():
    print("\n[+] Checking compute_class_alignment() Alignment Scores...")
    lake = SemanticVideoDataLake(db_path="./vitasense_lancedb_test", crops_dir="./lake_crops_test")
    dummy_q = torch.zeros((1, 512), dtype=torch.float32)

    # Pet / animal checks: dog and cat must score 1.0
    assert lake.compute_class_alignment(dummy_q, "dog", base_class="animal") == 1.0
    assert lake.compute_class_alignment(dummy_q, "cat", base_class="animal") == 1.0
    assert lake.compute_class_alignment(dummy_q, "horse", base_class="animal") == 1.0
    assert lake.compute_class_alignment(dummy_q, "sheep", base_class="animal") == 1.0
    assert lake.compute_class_alignment(dummy_q, "dog", base_class="pet") == 1.0
    assert lake.compute_class_alignment(dummy_q, "cat", base_class="pet") == 1.0

    # Person / child / elderly / intruder checks: person must score 1.0
    assert lake.compute_class_alignment(dummy_q, "person", base_class="person") == 1.0
    assert lake.compute_class_alignment(dummy_q, "person", base_class="child") == 1.0
    assert lake.compute_class_alignment(dummy_q, "person", base_class="elderly") == 1.0
    assert lake.compute_class_alignment(dummy_q, "person", base_class="intruder") == 1.0

    # Negative check: person should NOT match base_class="animal"
    align_person_as_animal = lake.compute_class_alignment(dummy_q, "person", base_class="animal")
    assert align_person_as_animal < 0.3, f"Person scored {align_person_as_animal} for animal base_class"

    print("    PASSED: compute_class_alignment() scores verified.")


def test_night_video_detection():
    print("\n[+] Checking Night / Low-Light Detection...")
    assert is_night_video("test_dataset/03_burglary_intrusion/Burglary002_x264.mp4") is True
    assert is_night_video("sample_videos/street-walking.mp4") is False
    print("    PASSED: is_night_video() correctly distinguishes night vs daytime.")


if __name__ == "__main__":
    test_scenario_definitions()
    test_scenario_matching()
    test_parse_attribute_query()
    test_compute_class_alignment()
    test_night_video_detection()
    print("\n" + "=" * 60)
    print("🎉 ALL 4 CLIENT DEMONSTRATION SCENARIO TESTS PASSED (100%)")
    print("=" * 60)
