"""vitasense/tuning.json + lake/taxonomy.json: typed, validated, overridable; and the pipeline actually reads them."""
import json
import re
from pathlib import Path

import pytest

from vitasense import tuning
from vitasense.lake import labels as L
from vitasense.lake import taxonomy as T

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "vitasense"


def test_shipped_files_validate():
    assert tuning.validate() == []
    assert T.validate() == []


def test_every_section_carries_provenance():
    for name, sec in tuning.raw().items():
        if isinstance(sec, dict):
            assert sec.get("_provenance"), f"{name}: where does this number come from?"


def test_values_and_provenance_are_separate():
    sec = tuning.section("pets")
    assert "min_hits" in sec and not any(k.startswith("_") for k in sec)
    assert "High-resolution" in tuning.provenance("pets")


def test_section_is_a_copy():
    a = tuning.section("specialists")
    a["conf"]["hazard"] = 0.99
    assert tuning.section("specialists")["conf"]["hazard"] == 0.18


def test_env_override_applies_and_is_typed(monkeypatch):
    monkeypatch.setenv("VITASENSE_TUNE__pets__min_hits", "5")
    assert tuning.get("pets", "min_hits") == 5 and L.pet_orphan_ok(4, 0.9) is False and L.pet_orphan_ok(5, 0.9) is True
    monkeypatch.delenv("VITASENSE_TUNE__pets__min_hits")
    assert tuning.get("pets", "min_hits") == 3 and L.pet_orphan_ok(3, 0.9) is True
    monkeypatch.setenv("VITASENSE_TUNE__pets__min_conf", "0.5")      # int/float interchange is allowed
    assert tuning.get("pets", "min_conf") == 0.5
    monkeypatch.setenv("VITASENSE_TUNE__pets__min_hits", '"many"')
    with pytest.raises(TypeError):
        tuning.get("pets", "min_hits")
    monkeypatch.setenv("VITASENSE_TUNE__pets__min_hits", "not json")
    with pytest.raises(ValueError):
        tuning.get("pets", "min_hits")


def test_specialist_id_blocks_are_disjoint_and_ordered():
    names = list(tuning.get("specialists", "id_base"))
    rs = sorted(tuning.spec_id_range(n) for n in names)
    assert all(a[1] <= b[0] for a, b in zip(rs, rs[1:]))
    assert tuning.specialist_id_min() == min(r[0] for r in rs) == 50000
    assert tuning.spec_id_range("pets") == (90000, 100000) and tuning.spec_id_base("hazard") == 50001


def test_validate_catches_a_broken_file(monkeypatch, tmp_path):
    bad = json.loads(tuning.PATH.read_text())
    bad["fight_fused"]["lo"] = 0.9
    bad["specialists"]["id_base"]["ppe"] = 70001          # overlaps pose
    del bad["pets"]["_provenance"]
    f = tmp_path / "tuning.json"
    f.write_text(json.dumps(bad))
    monkeypatch.setattr(tuning, "PATH", f)
    errs = tuning.validate()
    assert any("fight_fused" in e for e in errs) and any("overlap" in e for e in errs) and any("pets has no _provenance" in e for e in errs)


def test_taxonomy_groups_and_ids():
    assert T.coco_ids(["person", "cat", "dog"]) == [0, 15, 16]
    assert T.group("pets_pass") == {"cat", "dog"} <= T.group("animals")
    assert L.ANIMAL_CLASSES == T.group("animals") and L.pets_coco_ids() == [15, 16]
    with pytest.raises(KeyError):
        T.coco_ids(["gun"])                          # a non-COCO name is an error, never silently dropped


def test_consumers_read_the_shared_definitions():
    from vitasense.lake.data_lake import SemanticVideoDataLake as D
    from vitasense.scenarios import candidates as C, observations as O, rules_violence as RV
    assert D.HANDHELD_CLASSES == T.group("handheld") and "cell phone" in D.HANDHELD_CLASSES
    assert O.ANIMALS == T.group("animals") and C.PET_CLASSES == T.group("pet_scenario")
    assert O._wft() == tuning.section("weapon_ft") and C.ft_flag_cfg() == tuning.section("weapon_ft_flags")
    assert RV.fused_decode()["hi"] == tuning.get("fight_fused", "hi") and "w_pose" not in RV.fused_decode()
    assert RV.w_pose() == 0.5


def test_threshold_constants_come_from_the_tuning_file():
    from vitasense import scenarios
    from vitasense.detectors import gunshot_detector as G, intrusion_detector as I
    from vitasense.lake import service
    from vitasense.scenarios import feedback, verifier
    assert G._FUSION_THRESHOLD == tuning.get("gunshot", "fusion_threshold") and G._ONSET_RATIO == tuning.get("gunshot", "onset_ratio")
    assert I._SCORE_ALERT == tuning.get("intrusion", "score_alert") and I._NIGHT_LUM_THRESH == tuning.get("intrusion", "night_lum_thresh")
    assert feedback.THR_FLOOR == tuning.get("feedback", "thr_floor") and verifier.TOP_K == tuning.get("verifier", "top_k")
    assert scenarios.TOP_K_CANDIDATES == tuning.get("alerts", "top_k_candidates") and service.DISPLAY_PAD == tuning.get("display", "display_pad")
    assert 0.0 < I._SCORE_SUSPICIOUS < I._SCORE_ALERT < 1.0


def test_fusion_settings_follow_the_tuning_file(monkeypatch):
    from vitasense.scenarios import rules_violence as RV
    monkeypatch.setenv("VITASENSE_TUNE__fight_fused__hi", "0.8")
    assert RV.fused_decode()["hi"] == 0.8


# --- guard: the numbers that used to be scattered must not reappear as literals --------------------------------------------------------------
GUARDS = [
    (r"\b(50001|60001|70001|80001|90001)\b", "specialist track-id block bases live in tuning.json specialists.id_base"),
    (r"\b(70000|80000|90000|100000)\s*(<=|>|<)|<=?\s*k\s*<\s*[0-9]{5}", "specialist id ranges come from tuning.spec_id_range"),
    (r"WEAPON_FT\b|FT_FLAG_CFG\b|\bFUSED\b|\bW_POSE\b", "moved to tuning.json (weapon_ft, weapon_ft_flags, fight_fused)"),
    (r'confs\s*=\s*\{"hazard"', "specialist confidences live in tuning.json specialists.conf"),
    (r'HANDHELD_CLASSES\s*=\s*\{|FIRE_FALSE_CLASSES\s*=\s*\{|ROAD_FALSE_CLASSES\s*=\s*\{|ANIMAL_CLASSES\s*=\s*\{', "class groups live in lake/taxonomy.json"),
    (r"QUERY_WORDS|STRANGER_WORDS|KNOWN_WORDS|ALL_WORDS|_is_driver_phone_query|def is_fall_query|def query_kind", "query routing lives in scenarios/answers.json + router.py"),
]


@pytest.mark.parametrize("pattern,why", GUARDS)
def test_no_reintroduced_hardcoding(pattern, why):
    hits = []
    for f in SRC.rglob("*.py"):
        if f.name in ("tuning.py", "router.py"):
            continue
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if re.search(pattern, line) and not line.lstrip().startswith("#") and "tuning" not in line.split("#")[0] + "":
                hits.append(f"{f.relative_to(ROOT)}:{i}: {line.strip()[:90]}")
    assert not hits, f"{why}:\n" + "\n".join(hits)
