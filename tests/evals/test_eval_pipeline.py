import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "evals", "datasets"))
_spec = importlib.util.spec_from_file_location("eval_pipeline", os.path.join(ROOT, "scripts", "eval_pipeline.py"))
ep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ep)


def test_mot15_gt_10_columns_not_filtered_as_class():
    # MOT15: frame,id,x,y,w,h,conf,x3d,y3d,z3d (col 7 is x3d, not a class)
    gt = ep.load_mot_gt([["1", "9", "499", "158", "31.03", "75.17", "1", "-4.1554", "-7.3591", "0"]])
    assert len(gt[1]) == 1 and gt[1][0][0] == 9 and abs(gt[1][0][3] - 530.03) < 1e-6


def test_mot17_gt_class_filter_kept():
    rows = [["1", "1", "10", "10", "5", "5", "1", "1", "0.9"], ["1", "2", "10", "10", "5", "5", "1", "7", "1"], ["1", "3", "1", "1", "5", "5", "0", "1", "1"]]
    assert [t[0] for t in ep.load_mot_gt(rows)[1]] == [1]


def test_real_pets09_gt_nonempty():
    p = os.path.join(ROOT, "eval_data", "mot15", "PETS09-S2L1_gt.txt")
    if os.path.exists(p):
        assert len(ep.load_mot_gt(p)) > 700


def test_search_groups_split():
    mk = lambda t, c, tp: dict(query=t, coarse=c, template=tp, target=ep.query_target(t, tp), p_at_1=1.0, p_at_5=1.0, p_at_k=1.0, recall=1.0)
    qs = [mk("a person walking", False, True), mk("a person falling", False, True), mk("A man in white rides", True, False), mk("An explosion with smoke", False, False)]
    g = ep.search_groups(qs)
    assert g["headline: non-coarse + lake-class target"]["n"] == 1
    assert g["all queries (old definition)"]["n"] == 4
    assert g["target not an indexable lake class (fall / text-only)"]["n"] == 2
    assert g["  of which fall"]["n"] == 1 and g["  of which text-only"]["n"] == 1
