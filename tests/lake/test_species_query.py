"""A query that names one species keeps that species: "cat" must not return dogs (CLIP text embeddings of cat/dog are close)."""
import pytest

from vitasense.lake.data_lake import SemanticVideoDataLake as DL, parse_attribute_query

TARGETS = ["person", "dog", "cat", "horse", "car"]


class _Stub:
    target_classes = TARGETS


@pytest.mark.parametrize("q,base", [("cat", "cat"), ("a cat", "cat"), ("cats", "cat"), ("dog", "dog"), ("dogs", "dog"), ("cat running", "cat"),
                                    ("pet", "animal"), ("animals", "animal"), ("pet activity", "animal")])
def test_parse_keeps_named_species(q, base):
    is_attr, b, *_ = parse_attribute_query(q, TARGETS)
    assert is_attr and b == base


def test_other_species_is_not_a_match():
    assert DL.compute_class_alignment(_Stub(), None, "dog", base_class="cat") == 0.0
    assert DL.compute_class_alignment(_Stub(), None, "horse", base_class="dog") == 0.0


def test_same_species_and_generic_animal_match():
    assert DL.compute_class_alignment(_Stub(), None, "cat", base_class="cat") == 1.0
    assert DL.compute_class_alignment(_Stub(), None, "dog", base_class="animal") == 1.0
    assert DL.compute_class_alignment(_Stub(), None, "cat", base_class="pet") == 1.0
