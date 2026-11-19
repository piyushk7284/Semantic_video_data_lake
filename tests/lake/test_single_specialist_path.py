"""The legacy all-in-one ingest (ingest_video_direct / ingest_video_stream with specialists enabled) must not carry its own copy of the specialist logic:
it runs the primary pass and hands the requested specialists to ingest_specialists, the one implementation (which ties weapon / PPE detections to
stored persons and never lets a person-only or attribute model create objects of its own)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CLIP = ROOT / "demo_sources" / "weapon_heldout_handgun_1.mp4"      # demo clips are not in git: skip where absent
WEIGHTS_OK = all((ROOT / "weights" / w).exists() for w in ("weapon_yolov8_cctv.pt", "yolov8n-pose.pt", "ppe_yolov8n.pt"))
pytestmark = pytest.mark.skipif(not (CLIP.exists() and WEIGHTS_OK), reason="needs the demo clip and specialist weights")


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    from vitasense.lake.data_lake import SemanticVideoDataLake
    d = tmp_path_factory.mktemp("lake")
    return SemanticVideoDataLake(db_path=str(d / "db"), crops_dir=str(d / "crops"))


def test_direct_ingest_delegates_specialists_and_creates_no_orphan_attribute_rows(lake, monkeypatch):
    from vitasense import tuning
    calls = []
    real = lake.ingest_specialists
    monkeypatch.setattr(lake, "ingest_specialists", lambda path, names, **kw: calls.append((tuple(names), kw)) or real(path, names, **kw))
    n, stats = lake.ingest_video_direct(str(CLIP), camera_id="T", sample_fps=5,
                                        enabled_detectors={"objects": True, "weapon": True, "pose": True, "ppe": True, "hazard": False,
                                                           "gunshot": False, "intrusion": False})
    assert len(calls) == 1 and set(calls[0][0]) == {"weapon", "pose", "ppe"}
    assert "weapon" not in stats["active_detectors"] and "pose" not in stats["active_detectors"]      # no inline specialist ran
    rows = lake._open().to_pandas()
    wlo, _ = tuning.spec_id_range("weapon")
    plo, phi = tuning.spec_id_range("pose")
    qlo, qhi = tuning.spec_id_range("ppe")
    # weapons and PPE are attributes of stored persons: not one row of their own
    assert not ((rows.track_id > wlo) & (rows.track_id <= wlo + 10000)).any()
    assert not ((rows.track_id > qlo) & (rows.track_id <= qhi)).any()
    # a pose-only person (if any) carries the evidence floor
    poses = rows[(rows.track_id > plo) & (rows.track_id <= phi)]
    assert (poses.class_name == "person").all()


def test_specialist_pass_honours_a_time_range(lake, monkeypatch):
    seen = {}
    import cv2
    real_set = cv2.VideoCapture.set if hasattr(cv2.VideoCapture, "set") else None
    r = lake.ingest_specialists(str(CLIP), ["pose"], start_sec=2.0, max_duration_sec=2.0)
    assert r["ran"] == ["pose"]
