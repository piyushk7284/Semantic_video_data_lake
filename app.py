import os
import shutil
import numpy as np
import streamlit as st
from pathlib import Path
from data_lake import SemanticVideoDataLake
from agent_query import VLMVerifierM1

st.set_page_config(page_title="Semantic Video Data Lake (M1 8GB)", layout="wide")
st.title("🎥 Semantic Video Data Lake — Apple M1 (8 GB)")
st.caption(
    "Fast ANE Tracklet Lakehouse (LanceDB + CoreML INT8 YOLO11) · "
    "MobileCLIP-S1 Multimodal Embeddings · "
    "MLX 4-bit VLM Verification"
)

UPLOAD_DIR = Path("./uploaded_videos")
UPLOAD_DIR.mkdir(exist_ok=True)
CROPS_DIR = Path("./lake_crops")
CROPS_DIR.mkdir(exist_ok=True)
LANCEDB_PATH = "./blue_lancedb"


@st.cache_resource
def get_lake():
    return SemanticVideoDataLake()


@st.cache_resource
def get_vlm():
    return VLMVerifierM1()


lake = get_lake()

# ── Session State Management ──────────────────────────────────────────────────
for key, default in [
    ("video_source", None),
    ("last_indexed_video_path", None),
    ("last_stats", None),
    ("search_results", None),
    ("last_search_query", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📹 Video Source")

    source_mode = st.radio(
        "Input source:",
        ["📂 Upload from Computer", "📁 Enter File Path"],
        index=0,
    )

    video_source = None

    if source_mode == "📂 Upload from Computer":
        uploaded = st.file_uploader(
            "Upload a video file",
            type=["mp4", "mov", "avi", "mkv", "m4v"],
            help="Drag & drop or click to browse. Saved to ./uploaded_videos/",
        )
        if uploaded is not None:
            save_path = UPLOAD_DIR / uploaded.name
            if not save_path.exists():
                with open(save_path, "wb") as f:
                    f.write(uploaded.getbuffer())
                st.success(f"Saved → `{save_path}`")
            video_source = str(save_path)
            st.session_state.video_source = video_source
            st.video(str(save_path))
    else:
        manual_path = st.text_input("Video file path:", "sample_cctv.mp4")
        if os.path.exists(manual_path):
            video_source = manual_path
            st.session_state.video_source = video_source
        elif manual_path:
            st.warning("File not found.")

    if video_source is None:
        video_source = st.session_state.video_source

    st.divider()

    # ── Fast Ingestion & Indexing ─────────────────────────────────────────────
    st.subheader("⚡ Ingestion & Indexing")
    camera_id = st.text_input("Camera Tag:", "CAM_DOCK_01")
    sample_fps = st.slider(
        "Sampling Rate (FPS):",
        min_value=1,
        max_value=10,
        value=5,
        help="How many frames per second to inspect with CoreML YOLO11n on Apple Neural Engine.",
    )

    ingest_btn = st.button(
        "🚀 Ingest & Index into Data Lake",
        type="primary",
        disabled=(video_source is None),
    )

    if ingest_btn:
        if not video_source or not os.path.exists(video_source):
            st.error("No valid video selected. Upload or specify a video path first.")
        else:
            with st.spinner("⏳ Extracting tracklets (CoreML ANE YOLO + ByteTrack -> LanceDB)..."):
                num_tracks, d_stats = lake.ingest_video_direct(
                    video_source,
                    camera_id=camera_id,
                    sample_fps=sample_fps,
                )

            st.session_state.last_indexed_video_path = video_source
            st.session_state.last_stats = d_stats
            # Reset previous search results so they don't persist across ingestions
            st.session_state.search_results = None
            st.session_state.last_search_query = None

            st.success(f"✅ Ingestion Complete! Indexed **{num_tracks}** unique object tracklets.")
            st.info(
                f"📊 Processed **{d_stats['sampled_frames']}** sampled frames "
                f"across {d_stats['duration_sec']}s video in seconds."
            )

    st.divider()

    # ── Clear Lake ────────────────────────────────────────────────────────────
    st.subheader("🗑️ Reset")
    if st.button("Clear Data Lake & Crops", type="secondary"):
        try:
            if lake.table_name in lake.db.table_names():
                lake.db.drop_table(lake.table_name)
        except Exception as e:
            st.warning(f"LanceDB clear error: {e}")

        if CROPS_DIR.exists():
            shutil.rmtree(CROPS_DIR)
            CROPS_DIR.mkdir(exist_ok=True)

        st.session_state.video_source = None
        st.session_state.last_indexed_video_path = None
        st.session_state.last_stats = None
        st.session_state.search_results = None
        st.session_state.last_search_query = None

        get_lake.clear()
        st.success("✅ Data lake cleared. Upload a new video to start fresh.")
        st.rerun()


# ── MAIN SEARCH PANEL ──────────────────────────────────────────────────────────
st.header("🔍 Natural Language Video Search + VLM Evidence Auditor")

if st.session_state.last_stats:
    s = st.session_state.last_stats
    st.caption(
        f"Active Video: `{s['video_path']}` · "
        f"Duration: {s['duration_sec']}s · "
        f"Sampled Frames: {s['sampled_frames']}/{s['total_frames']} · "
        f"Tracklets: {s['num_tracklets']}"
    )

col1, col2 = st.columns([3, 1])
with col1:
    query = st.text_input(
        "Ask your cameras anything:",
        value=st.session_state.last_search_query or "person walking",
        placeholder="e.g. person walking, worker, forklift, vehicle, red jacket",
    )
with col2:
    min_dur = st.number_input("Min Duration (s):", min_value=0.0, value=0.0, step=0.5)

col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 2])
with col_ctrl1:
    current_only = st.toggle(
        "🔎 Search only current video",
        value=True,
        help="Scopes query strictly to the current video. Toggle OFF to search across all historical indexed videos.",
    )
with col_ctrl2:
    min_sim = st.slider(
        "Relevance Threshold:",
        min_value=0.10,
        max_value=0.35,
        value=0.18,
        step=0.01,
        help="Filters out irrelevant objects. Increase to be stricter, decrease to be more lenient.",
    )
with col_ctrl3:
    run_vlm = st.checkbox(
        "Run MLX 4-bit VLM Verifier",
        value=False,
        help="Runs Qwen2.5-VL-3B-Instruct-4bit on demand to verify evidence crops.",
    )

# Execute Search
if st.button("🚀 Search Video Data Lake", type="primary"):
    st.session_state.last_search_query = query

    if lake.table_name not in lake.db.table_names():
        st.warning("No tracklets indexed yet. Please ingest a video from the sidebar first.")
        st.session_state.search_results = None
    else:
        target_path = st.session_state.last_indexed_video_path if current_only else None
        with st.spinner(f"Searching for '{query}' in LanceDB..."):
            results = lake.search_lake(
                query=query,
                limit=6,
                min_dur=min_dur,
                video_path=target_path,
                min_similarity=min_sim,
            )
        st.session_state.search_results = results

# Display Results
if st.session_state.search_results is not None:
    results = st.session_state.search_results
    q_text = st.session_state.last_search_query or query

    if not results:
        # Check what classes exist in the current video to provide helpful diagnostic
        target_path = st.session_state.last_indexed_video_path if current_only else None
        available_classes = lake.get_indexed_classes(target_path)
        avail_str = ", ".join(f"`{c}`" for c in available_classes) if available_classes else "none"

        st.info(
            f"❌ No matching tracklets found for **'{q_text}'** above the {int(min_sim * 100)}% relevance threshold.\n\n"
            f"ℹ️ **Objects detected in this video:** {avail_str}. "
            f"Try adjusting your query or lowering the Relevance Threshold slider."
        )
    else:
        st.success(f"Found **{len(results)}** matching tracklet(s) for **'{q_text}'**:")

        for row in results:
            with st.container(border=True):
                c1, c2 = st.columns([1, 3])

                with c1:
                    if os.path.exists(row["crop_path"]):
                        st.image(
                            row["crop_path"],
                            caption=f"Track #{row['track_id']} · {row['class_name']}",
                            width="stretch",
                        )
                    else:
                        st.caption("_(crop not found)_")

                with c2:
                    score_pct = int(min(max(row.get("similarity", 0.0) * 100, 0), 100))
                    st.markdown(
                        f"**Class:** `{row['class_name']}` &nbsp;|&nbsp; "
                        f"**Camera:** `{row['camera_id']}` &nbsp;|&nbsp; "
                        f"🎯 **Relevance:** `{score_pct}%`"
                    )
                    st.markdown(
                        f"**Time Window:** `{row['start_ts']}s – {row['end_ts']}s` "
                        f"&nbsp;·&nbsp; `{row['duration_sec']}s duration`"
                    )
                    st.caption(f"Source: `{row['video_path']}`")

                    # VLM Audit
                    if run_vlm and os.path.exists(row["crop_path"]):
                        with st.spinner("🧠 Auditing with Qwen2.5-VL-3B (MLX 4-bit)…"):
                            vlm = get_vlm()
                            verdict = vlm.verify_evidence(row["crop_path"], q_text)
                        st.success(f"**VLM Audit:** {verdict}")

                    # Video snippet player strictly for this tracklet's time window
                    vpath = row.get("video_path", "")
                    if vpath and os.path.exists(vpath):
                        start_s = max(0, int(row["start_ts"]))
                        end_s = max(start_s + 1, int(np.ceil(row["end_ts"])))
                        with st.expander(f"🎬 Play Video Snippet ({start_s}s – {end_s}s)", expanded=False):
                            st.video(vpath, start_time=start_s, end_time=end_s)
