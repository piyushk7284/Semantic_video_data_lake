"""service.py facade, schema migration, LRU cache, verification cache."""
import json

import lancedb
import pytest

from blue_lakehouse.lake import service
from blue_lakehouse.lake.ids import make_event_id, make_video_id
from blue_lakehouse.lake.verify_store import VerificationStore


@pytest.fixture(scope="module")
def legacy_lake(tmp_path_factory):
    """A lake whose table has the OLD schema (no video_id/thumb_path/bbox_timeline)."""
    from blue_lakehouse.lake.data_lake import SemanticVideoDataLake
    root = tmp_path_factory.mktemp("lake")
    db_path, crops = str(root / "db"), str(root / "crops")
    seed = SemanticVideoDataLake(db_path=str(root / "seed"), crops_dir=crops)
    rows = []
    for i, (vp, cls) in enumerate([("/x/a/cam1.mp4", "person"), ("/y/cam2.mp4", "car"), ("/y/cam2.mp4", "person")]):
        rows.append({
            "track_id": i + 1, "camera_id": "C", "class_name": cls, "start_ts": 1.0 + i, "end_ts": 3.0 + i,
            "duration_sec": 2.0, "video_path": vp, "crop_path": str(root / f"c{i}.jpg"),
            "vector": seed.embed_text(f"a photo of a {cls}"), "bbox": [0.1, 0.1, 0.4, 0.5],
        })
    lancedb.connect(db_path).create_table("video_tracklets", data=rows)
    service.configure(db_path=db_path, crops_dir=crops)
    lake = service.get_lake()
    yield lake
    service.configure(db_path="./blue_lancedb", crops_dir="./lake_crops")


def test_migration_adds_columns_and_index(legacy_lake):
    tbl = legacy_lake.db.open_table("video_tracklets")
    assert {"video_id", "thumb_path", "bbox_timeline"} <= set(tbl.schema.names)
    df = tbl.search().select(["video_id", "video_path"]).limit(10).to_pandas()
    assert set(df["video_id"]) == {"cam1.mp4", "cam2.mp4"}
    assert any("video_id" in i.columns for i in tbl.list_indices())
    assert legacy_lake.migrate_schema().get("added_columns") == []  # idempotent


def test_ids_stable():
    assert make_video_id("/a/b/c.mp4") == "c.mp4"
    assert make_event_id("c.mp4", 3, 1.004) == make_event_id("c.mp4", 3, 1.0)


def test_search_schema_json_and_video_filter(legacy_lake, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("query-time video decoding/YOLO is forbidden")
    monkeypatch.setattr(legacy_lake, "resolve_tracklet_bbox", boom)
    ev = service.search("person", min_rel=0, limit=10)
    assert ev
    json.dumps(ev)
    for k in ["event_id", "video_id", "video_path", "start", "end", "score", "class_name", "badges", "scenario_ids",
              "bbox", "bbox_timeline", "crop_path", "thumb_path", "verification"]:
        assert k in ev[0]
    only = service.search("person", video_id="cam2.mp4", min_rel=0)
    assert only and all(e["video_id"] == "cam2.mp4" for e in only)
    assert {v["video_id"] for v in service.list_videos()} == {"cam1.mp4", "cam2.mp4"}


def test_lru_cache_and_invalidation(legacy_lake):
    legacy_lake._search_cache.clear()
    a = service.search("car", min_rel=0)
    assert len(legacy_lake._search_cache) == 1
    a[0]["score"] = -1  # mutation must not poison cache
    b = service.search("car", min_rel=0)
    assert b[0]["score"] != -1 and len(legacy_lake._search_cache) == 1
    legacy_lake.finalize_ingest()
    assert len(legacy_lake._search_cache) == 0


def test_get_and_verify_event_cached(legacy_lake, tmp_path):
    ev = service.search("person", min_rel=0)[0]
    got = service.get_event(ev["event_id"])
    assert got and got["event_id"] == ev["event_id"]
    assert service.get_event("deadbeef0000") is None

    from PIL import Image
    crop = tmp_path / "crop.jpg"
    Image.new("RGB", (64, 64)).save(crop)
    row = legacy_lake.get_event_row(ev["event_id"])
    row["crop_path"] = str(crop)

    calls = []

    class Fake:
        model_id = "fake"

        def verify_evidence(self, p, q):
            calls.append(q)
            from blue_lakehouse.vlm.agent_query import VLMVerdict
            return VLMVerdict(True, 0.94, "[MATCH]: ok")

    r1 = legacy_lake._verify_row(row, "person", vlm_verifier=Fake())
    r2 = legacy_lake._verify_row(row, "person", vlm_verifier=Fake())
    assert r1["is_match"] and r2["cached"] and len(calls) == 1
    # persisted: a brand-new store instance sees it
    assert VerificationStore(legacy_lake.verification_store.path).get(row["event_id"], "person")["is_match"]


def test_verification_store_roundtrip(tmp_path):
    s = VerificationStore(tmp_path / "v.sqlite")
    assert s.get("e", "q") is None
    s.put("e", "q", {"is_match": False, "confidence": 0.1})
    assert VerificationStore(tmp_path / "v.sqlite").get("e")["confidence"] == 0.1
