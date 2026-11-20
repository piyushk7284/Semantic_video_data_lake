import glob
import importlib.util
import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "evals", "datasets"))
import schema  # noqa: E402

_spec = importlib.util.spec_from_file_location("fetch_eval_data", os.path.join(ROOT, "scripts", "fetch_eval_data.py"))
fed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fed)


def rec(**kw):
    r = {"video": "eval_data/x/a.mp4", "scenario": "fall", "negative": False,
         "intervals": [{"start": 1.0, "end": 2.0, "label": "fall"}], "split": schema.split_for("eval_data/x/a.mp4"),
         "fps": 30.0, "duration": 10.0, "source": "t", "licence": "t"}
    r.update(kw)
    return r


def test_frames_to_sec():
    assert schema.frames_to_sec(150, 30) == 5.0
    assert schema.frames_to_sec(1, 24) == pytest.approx(0.042, abs=1e-3)
    assert schema.frames_to_sec(450, 29.97) == pytest.approx(15.015, abs=1e-3)


def test_split_deterministic_and_balanced():
    names = [f"clip_{i}.mp4" for i in range(400)]
    s1 = [schema.split_for(n) for n in names]
    assert s1 == [schema.split_for(n) for n in names]
    assert set(s1) == {"dev", "test"}
    assert 0.4 < s1.count("dev") / len(s1) < 0.6
    # directory prefix must not change the split (same source video never splits)
    assert schema.split_for("a/b/clip_3.mp4") == schema.split_for("x/clip_3.mp4")


def test_validate_record_ok_and_errors():
    assert schema.validate_record(rec()) == []
    assert schema.validate_record(rec(scenario="nope"))
    assert schema.validate_record(rec(negative=True))                       # negative with intervals
    assert schema.validate_record(rec(split="dev" if schema.split_for("eval_data/x/a.mp4") == "test" else "test"))
    assert schema.validate_record(rec(intervals=[{"start": 3.0, "end": 2.0, "label": "x"}]))
    assert schema.validate_record(rec(intervals=[{"start": 0, "end": 99.0, "label": "x"}]))
    assert schema.validate_record(rec(video="/abs/a.mp4"))
    assert schema.validate_record(rec(fps=0.0))
    assert schema.validate_record(rec(fps=0.0, media="audio")) == []
    assert schema.validate_record({"video": "a"})
    assert schema.validate_record(rec(queries=[{"text": "x", "intervals": [[2, 1]]}]))


def test_validate_file(tmp_path):
    p = tmp_path / "fall.jsonl"
    p.write_text(json.dumps(rec()) + "\n" + json.dumps(rec(scenario="fire")) + "\n")
    errs = schema.validate(str(p))
    assert any("file for 'fall'" in e for e in errs)
    assert any("duplicate" in e for e in errs)
    p.write_text(json.dumps(rec()) + "\n")
    assert schema.validate(str(p)) == []


def test_make_record_clamps_and_negative():
    info = {"fps": 30.0, "duration": 10.0, "frames": 300}
    r = fed.make_record("eval_data/x/b.mp4", "fall", [{"start": 8, "end": 15, "label": "fall"}, {"start": 12, "end": 14, "label": "fall"}],
                        "s", "l", False, info)
    assert r["intervals"] == [{"start": 8.0, "end": 10.0, "label": "fall"}] and r["needs_review"] is True
    assert schema.validate_record(r) == []
    n = fed.make_record("eval_data/x/b.mp4", "fall", [{"start": 1, "end": 2, "label": "x"}], "s", "l", True, info)
    assert n["intervals"] == [] and schema.validate_record(n) == []


def test_parse_meva_activities():
    t = ("- { act: { act3: { Enter_Vehicle: 1.0 } , id2: 4, timespan: [{tsr0: [1369, 1473]}], src: truth, actors: []} }\n"
         "- { meta: \"x\" }\n"
         "- { act: { act3: { Vehicle_Stopping: 1.0 } , id2: 1, timespan: [{tsr0: [30, 60]}], src: truth, actors: []} }")
    iv = fed.parse_meva_activities(t, 30.0)
    assert iv[0] == {"start": 45.633, "end": 49.1, "label": "enter_vehicle"}
    assert iv[1] == {"start": 1.0, "end": 2.0, "label": "vehicle_stopping"}


def test_budget_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(fed, "BUDGET_FILE", str(tmp_path / "b.json"))
    monkeypatch.setitem(fed.STATE, "budget", 1000)
    fed.guard(900, "ok")
    with pytest.raises(fed.BudgetExceeded):
        fed.guard(1001, "too big")


INFO = {"fps": 25.0, "duration": 100.0, "frames": 2500}


def test_xd_name_and_annotations():
    assert fed.parse_xd_name("v=abc__#1_label_B1-B2-0") == ["B1", "B2"]
    assert fed.parse_xd_name("Movie.2001__#00-25-20_00-29-20_label_A") == ["A"]
    assert fed.parse_xd_name("v=x__#1_label_G-0-0") == ["G"]
    a = fed.parse_xd_annotations("v=x__#1_label_B4-0-0 0 1517 1970 3038\nv=y__#1_label_G-0-0 77 1430\n\n")
    assert a["v=x__#1_label_B4-0-0"] == [(0, 1517), (1970, 3038)] and a["v=y__#1_label_G-0-0"] == [(77, 1430)]


def test_xd_records_for():
    r = fed.xd_records_for("eval_data/xd/a.mp4", "v=y__#1_label_G-0-0", [(25, 75)], INFO)
    assert [(x["scenario"], x["intervals"][0]) for x in r] == [("explosion", {"start": 1.0, "end": 3.0, "label": "explosion"})]
    assert schema.validate_record(r[0]) == []
    multi = fed.xd_records_for("eval_data/xd/b.mp4", "v=z__#1_label_B2-G-0", [(0, 50)], INFO)
    assert {x["scenario"] for x in multi} == {"weapon", "explosion"} and all(x["coarse"] and x["needs_review"] for x in multi)
    neg = fed.xd_records_for("eval_data/xd/c.mp4", "m__#1_label_A", [], INFO)
    assert neg[0]["scenario"] == "normal" and neg[0]["negative"] and neg[0]["intervals"] == []
    assert fed.xd_records_for("eval_data/xd/d.mp4", "r__#1_label_B4-0-0", [(0, 5)], INFO) == []  # riot: no scenario


def test_omnifall_fall_records():
    labels = fed.parse_omnifall_csv("path,label,start,end,subject,cam,dataset\n"
                                    "Subject_1/Fall/01,8,0.0,2.0,1,1,G\nSubject_1/Fall/01,1,2.0,3.5,1,1,G\nSubject_1/Fall/01,2,3.5,9.0,1,1,G\n"
                                    "Subject_1/ADL/01,4,0.0,0.5,1,1,G\n")
    pos = fed.fall_record("eval_data/g/a.mp4", labels["Subject_1/Fall/01"], "s", "l", INFO)
    assert not pos["negative"] and pos["intervals"] == [{"start": 2.0, "end": 3.5, "label": "fall"}] and schema.validate_record(pos) == []
    neg = fed.fall_record("eval_data/g/b.mp4", labels["Subject_1/ADL/01"], "s", "l", INFO)
    assert neg["negative"] and neg["intervals"] == [] and schema.validate_record(neg) == []


def test_split_meva_intervals():
    ivs = [{"start": 1, "end": 2, "label": "person_abandons_package"}, {"start": 3, "end": 4, "label": "person_enters_vehicle"},
           {"start": 5, "end": 6, "label": "person_steals_object"}]
    pv, extra = fed.split_meva_intervals(ivs)
    assert len(pv) == 3
    assert extra["abandoned_object"][0]["label"] == "abandon_package" and extra["burglary_intrusion"][0]["label"] == "theft"


def _gt(fid, tid, x, y, w=20, h=60, cls=1, conf=1):
    return f"{fid},{tid},{x},{y},{w},{h},{conf},{cls},1.0"


def test_derive_dwell():
    # id 1 stands still for 10 s at 10 fps; id 2 walks away; id 3 is a non-pedestrian (class 2) standing; id 4 ignored (conf 0)
    lines = [_gt(f, 1, 100 + (f % 3), 200) for f in range(1, 101)]
    lines += [_gt(f, 2, 10 * f, 200) for f in range(1, 101)]
    lines += [_gt(f, 3, 50, 50, cls=2) for f in range(1, 101)]
    lines += [_gt(f, 4, 300, 300, conf=0) for f in range(1, 101)]
    d = fed.derive_dwell(lines, 10.0, min_s=8.0)
    assert [x["id"] for x in d] == [1]
    assert d[0]["start"] <= 0.2 and d[0]["end"] >= 9.8
    assert fed.derive_dwell(lines, 10.0, min_s=15.0) == []


def test_safe_name_and_hf_url():
    assert fed.safe_name("v=a__#1 label_B1-0-0") == "v_a___1_label_B1-0-0"
    assert fed.hf_url("o/r", "data/v #1.mp4").endswith("/o/r/resolve/main/data/v%20%231.mp4")


def test_pick_syn_subset():
    labels = fed.parse_omnifall_csv("path,label,start,end,subject,cam,dataset\nfall/a,1,0,1,-1,-1,x\nfall/b,1,0,1,-1,-1,x\n"
                                    "walk/c,0,0,1,-1,-1,x\nwalk/d,0,0,1,-1,-1,x\n")
    mem = ["./fall/a.mp4", "./fall/b.mp4", "./walk/c.mp4", "./walk/d.mp4", "./walk/unlabelled.mp4"]
    pick = fed.pick_syn_subset(labels, mem, 1, 1)
    assert len(pick) == 2 and pick[0].startswith("./fall/") and pick[1].startswith("./walk/") and "unlabelled" not in pick[1]
    assert pick == fed.pick_syn_subset(labels, mem, 1, 1)  # deterministic
    assert fed.pick_syn_subset(labels, mem, 5, 5)[:2] != [] and len(fed.pick_syn_subset(labels, mem, 5, 5)) == 4


@pytest.mark.parametrize("path", sorted(p for p in glob.glob(os.path.join(ROOT, "evals", "datasets", "*.jsonl"))
                                      if os.path.basename(p)[:-6] in schema.SCENARIOS))  # crop_labels.jsonl etc. use other schemas
def test_committed_jsonl_valid(path):
    assert schema.validate(path) == []
