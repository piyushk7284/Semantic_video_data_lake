"""service.py facade, schema migration, event_id index, merge_insert dedupe, stage tracking, LRU cache."""
import json

import lancedb
import pytest

from vitasense.lake import service
from vitasense.lake.ids import make_event_id, make_video_id
from vitasense import config as cfg


@pytest.fixture(scope="module")
def legacy_lake(tmp_path_factory):
    """A lake whose table has the OLD schema (no video_id/thumb_path/bbox_timeline)."""
    from vitasense.lake.data_lake import SemanticVideoDataLake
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
    service.configure(db_path="./vitasense_lancedb", crops_dir="./lake_crops")


def test_migration_adds_columns_and_index(legacy_lake):
    tbl = legacy_lake.db.open_table("video_tracklets")
    assert {"video_id", "thumb_path", "bbox_timeline"} <= set(tbl.schema.names)
    df = tbl.search().select(["video_id", "video_path"]).limit(10).to_pandas()
    assert set(df["video_id"]) == {"cam1.mp4", "cam2.mp4"}
    cols = {c for i in tbl.list_indices() for c in i.columns}
    assert {"video_id", "event_id", "class_name", "start_ts"} <= cols
    assert "event_id" in tbl.schema.names
    ids = tbl.search().select(["event_id"]).limit(10).to_arrow()["event_id"].to_pylist()
    assert all(len(i) == 12 for i in ids)  # backfilled for legacy rows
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
              "bbox", "bbox_timeline", "crop_path", "thumb_path", "relevance"]:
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


def test_get_event_no_scan(legacy_lake, monkeypatch):
    ev = service.search("person", min_rel=0)[0]

    def boom(*a, **k):
        raise AssertionError("get_event_row must use the event_id index, not scan")
    monkeypatch.setattr(legacy_lake, "_scan", boom)
    got = service.get_event(ev["event_id"])
    assert got and got["event_id"] == ev["event_id"] and got["class_name"] == ev["class_name"]
    assert service.get_event("deadbeef0000") is None


def test_vlm_removed():
    assert not hasattr(service, "verify_event")
    import inspect
    assert "verify" not in inspect.signature(service.search).parameters


def test_write_records_dedupes_reingest(legacy_lake):
    n0 = legacy_lake._open().count_rows()
    base = {"track_id": 77, "camera_id": "C", "class_name": "person", "start_ts": 5.0, "end_ts": 6.0,
            "duration_sec": 1.0, "video_path": "/z/cam3.mp4", "crop_path": "", "bbox": [0.1, 0.1, 0.2, 0.2],
            "vector": legacy_lake.embed_text("person")}
    legacy_lake.write_records([base])
    legacy_lake.write_records([base, dict(base, track_id=78)])
    assert legacy_lake._open().count_rows() == n0 + 2
    ev = legacy_lake.get_event_row(make_event_id("cam3.mp4", 77, 5.0))
    assert ev and ev["video_id"] == "cam3.mp4"
    assert any(v["video_id"] == "cam3.mp4" and v["n_events"] == 2 for v in service.list_videos())


def test_stage_tracking(legacy_lake, tmp_path):
    # legacy videos (rows exist, no record): primary (+all secondary) inferred
    st = legacy_lake.get_stage("/x/a/cam1.mp4")
    assert st["primary"] and set(legacy_lake.LEGACY_SECONDARY) <= st["secondary"] and "pets" not in st["secondary"]
    assert legacy_lake.get_stage("/nowhere/new.mp4") == {"primary": False, "primary_done_sec": 0.0, "secondary": set()}
    legacy_lake._set_stage("new.mp4", primary=True, primary_done_sec=10.0, add_secondary=["pose"])
    legacy_lake._set_stage("new.mp4", add_secondary=["pose", "ppe"])
    st = legacy_lake.get_stage("/q/new.mp4")
    assert st["primary"] and st["secondary"] == {"pose", "ppe"}


def test_specialists_lazy(legacy_lake):
    assert legacy_lake._spec_models == {}  # nothing loaded at construction / by search / migration


def test_config_clip_and_sidecar(monkeypatch):
    monkeypatch.delenv("VITASENSE_CLIP_MODEL", raising=False)
    assert cfg.parse_clip_model() == ("ViT-B-32", "openai")
    assert cfg.clip_sidecar_suffix() == ".clip.npy"  # legacy sidecars stay valid for the default model
    monkeypatch.setenv("VITASENSE_CLIP_MODEL", "ViT-B-16-SigLIP:webli")
    assert cfg.parse_clip_model() == ("ViT-B-16-SigLIP", "webli")
    assert cfg.clip_sidecar_suffix() != ".clip.npy" and cfg.clip_sidecar_suffix().endswith(".npy")
    monkeypatch.delenv("VITASENSE_CLIP_MODEL")
    monkeypatch.setenv("VITASENSE_CLIP_MODEL", "ViT-B-32:laion2b_s34b_b79k")  # legacy name still honoured
    assert cfg.parse_clip_model() == ("ViT-B-32", "laion2b_s34b_b79k")
    monkeypatch.setenv("VITASENSE_YOLO_WEIGHTS", "yolo11n.pt")
    assert cfg.yolo_weights_name() == "yolo11n.pt"
