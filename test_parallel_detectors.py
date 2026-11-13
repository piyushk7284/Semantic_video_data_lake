import os
import shutil
import lancedb
from data_lake import SemanticVideoDataLake

def test_parallel_detectors():
    print("=" * 60)
    print("Testing Parallel Multi-Model Detection & Dynamic Switching")
    print("=" * 60)

    test_db = "/tmp/test_blue_parallel_lancedb"
    if os.path.exists(test_db):
        shutil.rmtree(test_db)

    lake = SemanticVideoDataLake(db_path=test_db)

    video_path = "sample_videos/street-walking.mp4"
    assert os.path.exists(video_path), f"Video not found: {video_path}"

    print(f"\n--- Test 1: Ingestion with default enabled_detectors ---")
    count, stats = lake.ingest_video_direct(
        video_path=video_path,
        camera_id="TEST_CAM_01",
        sample_fps=4,
        batch_size=8,
    )
    print("Ingestion count:", count)
    print("Ingestion stats:", stats)

    assert stats.get("parallel_execution") is True, "Expected parallel_execution to be True"
    assert "active_detectors" in stats, "Expected active_detectors in stats"
    print("Active detectors:", stats["active_detectors"])
    assert "objects" in stats["active_detectors"]

    # Verify LanceDB records and schema
    tbl = lake.db.open_table(lake.table_name)
    schema_names = tbl.schema.names
    print("\nLanceDB Table Schema:", schema_names)
    assert "threat_tag" in schema_names, "threat_tag missing from LanceDB schema"
    assert "pose_tag" in schema_names, "pose_tag missing from LanceDB schema"
    assert "ppe_tag" in schema_names, "ppe_tag missing from LanceDB schema"

    df = tbl.to_pandas()
    print("\nFirst row sample columns:")
    for col in ["track_id", "class_name", "event_tag", "threat_tag", "pose_tag", "ppe_tag"]:
        if col in df.columns:
            print(f"  {col}: {df[col].iloc[0]}")

    print("\n--- Test 2: Dynamic Model Switching (Custom enabled_detectors) ---")
    custom_detectors = {
        "objects": True,
        "hazard": False,
        "weapon": False,
        "pose": True,
        "ppe": False,
    }
    count2, stats2 = lake.ingest_video_direct(
        video_path=video_path,
        camera_id="TEST_CAM_02",
        sample_fps=4,
        batch_size=8,
        enabled_detectors=custom_detectors,
    )
    print("Custom detectors stats:", stats2)
    assert stats2.get("parallel_execution") is True
    assert set(stats2["active_detectors"]) == {"objects", "pose"}, f"Expected ['objects', 'pose'], got {stats2['active_detectors']}"

    print("\n--- Test 3: Search Lakehouse for posture / threat ---")
    results = lake.search_lake("pedestrian walking", limit=3)
    print(f"Search results count: {len(results)}")
    for r in results:
        print(f"  Track {r['track_id']}: {r['class_name']} | relevance: {r['relevance_score']}% | pose: {r.get('pose_tag')} | threat: {r.get('threat_tag')}")

    print("\n✅ ALL PARALLEL MULTI-MODEL DETECTION & DYNAMIC SWITCHING TESTS PASSED!")

if __name__ == "__main__":
    test_parallel_detectors()
