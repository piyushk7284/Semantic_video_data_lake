from generate_demo_video import create_synthetic_cctv
from codec_ingest import BlueSemanticCodecM1
from data_lake import SemanticVideoDataLake


def run_smoke_test():
    print("=== STEP 1: Generating Synthetic CCTV Video ===")
    create_synthetic_cctv("sample_cctv.mp4", duration_sec=8, fps=20)

    print("=== STEP 2: Running Layer 1 Semantic Codec (M1 VideoToolbox + P-Frame Gate) ===")
    codec = BlueSemanticCodecM1("sample_cctv.mp4")
    stats, active_frames = codec.process_and_compress("chunk_test.mp4")
    print("Compression Stats:", stats)
    assert stats["gated_active_frames"] > 0, "Expected gated active frames > 0"

    print("=== STEP 3: Running Layer 2 ANE Tracklet Indexing into LanceDB ===")
    lake = SemanticVideoDataLake()
    count = lake.ingest_gated_frames(stats["output_path"], active_frames, camera_id="DOCK_01")
    print(f"Indexed {count} tracklets.")
    assert count > 0, "Expected at least 1 tracklet in LanceDB"

    print("=== STEP 4: Running Layer 2 Hybrid Vector + SQL Search ===")
    tbl = lake.db.open_table(lake.table_name)
    q_vec = lake.embed_text("moving vehicle or blue orange cart in warehouse")
    df = tbl.search(q_vec).where("duration_sec >= 0.5").limit(3).to_pandas()
    print(df[["track_id", "camera_id", "class_name", "start_ts", "end_ts", "duration_sec", "crop_path"]])
    assert not df.empty, "Expected search results from LanceDB"
    print("\n✅ ALL CORE PIPELINE CHECKS PASSED ON M1!")


if __name__ == "__main__":
    run_smoke_test()

