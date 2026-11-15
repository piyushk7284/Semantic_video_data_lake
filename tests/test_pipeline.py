import os
from pathlib import Path
from blue_lakehouse.lake.codec_ingest import BlueSemanticCodecM1
from blue_lakehouse.lake.data_lake import SemanticVideoDataLake


def run_smoke_test():
    print("=== STEP 1: Locating Real CCTV Surveillance Video ===")
    candidates = [
        "sample_videos/street-walking.mp4",
        "sample_videos/person-bicycle-car-detection.mp4",
        "sample_videos/car-detection.mp4",
        "uploaded_videos/street-walking.mp4",
    ]
    test_video = None
    for cand in candidates:
        if os.path.exists(cand):
            test_video = cand
            break

    if not test_video:
        mp4s = list(Path("sample_videos").glob("*.mp4"))
        if mp4s:
            test_video = str(mp4s[0])

    assert test_video is not None and os.path.exists(test_video), f"No real surveillance video found in {candidates}"
    print(f"✓ Using real CCTV video: {test_video} ({os.path.getsize(test_video) / 1024:.1f} KB)")

    print("\n=== STEP 2: Running Layer 1 Semantic Codec (M1 VideoToolbox + P-Frame Gate) ===")
    codec = BlueSemanticCodecM1(test_video)
    stats, active_frames = codec.process_and_compress("chunk_smoke_test.mp4")
    print("Compression Stats:", stats)
    assert stats["gated_active_frames"] > 0, "Expected gated active frames > 0"

    print("\n=== STEP 3: Running Layer 2 ANE Tracklet Indexing into LanceDB ===")
    lake = SemanticVideoDataLake()
    count = lake.ingest_gated_frames(stats["output_path"], active_frames, camera_id="STREET_01")
    print(f"Indexed {count} real tracklets.")
    assert count > 0, "Expected at least 1 tracklet in LanceDB"

    print("\n=== STEP 4: Running Layer 2 Hybrid Vector + Natural Language Search ===")
    results = lake.search_lake("pedestrian walking", limit=3, video_path=stats["output_path"], min_relevance=40.0)
    print(f"Retrieved {len(results)} search results:")
    for r in results:
        print(f"  - Track {r['track_id']}: {r['class_name']} | Relevance: {r['relevance_score']}% | Match: {r.get('matched_description')}")
    assert len(results) > 0, "Expected at least 1 matching search result from real video"

    print("\n✅ ALL REAL VIDEO PIPELINE CHECKS PASSED ON M1!")


if __name__ == "__main__":
    run_smoke_test()
