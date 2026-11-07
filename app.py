import os
import shutil
import numpy as np
import streamlit as st
from pathlib import Path
from codec_ingest import SemanticCodecM1
from data_lake import SemanticVideoDataLake
from agent_query import VLMVerifierM1

st.set_page_config(page_title="Semantic Video Data Lake (M1 8GB MVP)", layout="wide")
st.title("AI-Native Video Data Lake — Apple M1 (8 GB) MVP")
st.caption(
    "Layer 1: Stale-Pixel Semantic Codec (VideoToolbox) · "
    "Layer 2: ANE Tracklet Lakehouse (LanceDB) · "
    "Layer 3: MLX 4-bit VLM Agent"
)

UPLOAD_DIR = Path("./uploaded_videos")
UPLOAD_DIR.mkdir(exist_ok=True)
CROPS_DIR = Path("./lake_crops")
LAKE_VIDEOS_DIR = Path("./lake_videos")
LANCEDB_PATH = "./lancedb"


@st.cache_resource
def get_lake():
    return SemanticVideoDataLake()


@st.cache_resource
def get_vlm():
    return VLMVerifierM1()


lake = get_lake()
# NOTE: get_vlm() is NOT called at startup — loaded lazily to protect M1 8 GB RAM.

# ── Session state ──────────────────────────────────────────────────────────────
for key, default in [
    ("video_source", None),
    ("last_stats", None),
    ("last_indexed_video_path", None),  # output path stored in LanceDB records
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📹 Layer 1: Video Source")

    source_mode = st.radio(
        "Choose input source:",
        ["📂 Upload from Computer", "📁 Enter File Path"],
        index=0,
    )

    video_source = None

    # ── Upload ────────────────────────────────────────────────────────────────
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
            else:
                st.info(f"Already saved: `{save_path}`")
            video_source = str(save_path)
            st.session_state.video_source = video_source
            st.video(str(save_path))

    # ── Manual path ───────────────────────────────────────────────────────────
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

    # ── Compress & Index ──────────────────────────────────────────────────────
    st.subheader("⚙️ Compression & Indexing")
    camera_id = st.text_input("Camera Tag:", "CAM_DOCK_01")
    p_gate = st.slider(
        "P-Frame Activity Gate (bytes):",
        min_value=100, max_value=5000, value=600, step=100,
        help="Frames whose compressed P-frame size exceeds this threshold are passed to AI.",
    )

    compress_btn = st.button(
        "🗜️ Compress & Index into Data Lake",
        type="primary",
        disabled=(video_source is None),
    )

    if compress_btn:
        if not video_source or not os.path.exists(video_source):
            st.error("No valid video selected. Upload or enter a path first.")
        else:
            # Layer 1 ──────────────────────────────────────────────────────────
            with st.spinner("⏳ Layer 1: Stale-Pixel Compositor + Apple HEVC encoding…"):
                codec = SemanticCodecM1(video_source)
                out_name = Path(video_source).stem + "_compressed.mp4"
                stats, active_frames = codec.process_and_compress(
                    output_filename=out_name, p_frame_gate_bytes=p_gate
                )
            st.session_state.last_stats = stats

            # Compression metrics ──────────────────────────────────────────────
            st.success("✅ Layer 1 complete!")

            m1, m2, m3 = st.columns(3)
            m1.metric("Raw Uncompressed", f"{stats['uncompressed_mb']} MB")
            m2.metric("Semantic HEVC Output", f"{stats['comp_mb']} MB")
            m3.metric(
                "💾 Entropy Saved",
                f"{stats['reduction_pct']}%",
                delta=f"-{round(stats['uncompressed_mb'] - stats['comp_mb'], 1)} MB",
                delta_color="inverse",
            )

            # Optional: show input vs output delta for pre-compressed sources
            vs = stats["vs_input_pct"]
            if vs >= 0:
                st.caption(f"📦 Also smaller than input file by **{vs}%** ({stats['orig_mb']} MB → {stats['comp_mb']} MB)")
            else:
                st.caption(
                    f"ℹ️ Input was already compressed ({stats['orig_mb']} MB). "
                    f"Re-encoded output is {stats['comp_mb']} MB — entropy gain is captured vs raw ({stats['uncompressed_mb']} MB)."
                )

            # Visual bar (always positive — vs uncompressed)
            ratio = stats["comp_mb"] / max(0.01, stats["uncompressed_mb"])
            bar_pct = max(2, round(min(ratio, 1.0) * 100, 1))
            st.markdown(
                f"""
                <div style="margin:4px 0 8px;">
                  <div style="font-size:0.75rem;color:#888;margin-bottom:2px;">
                    Bitstream vs raw uncompressed
                  </div>
                  <div style="background:#2d2d2d;border-radius:6px;height:18px;width:100%;">
                    <div style="background:linear-gradient(90deg,#00c853,#69f0ae);
                                width:{bar_pct}%;height:100%;border-radius:6px;">
                    </div>
                  </div>
                  <div style="font-size:0.72rem;color:#aaa;margin-top:2px;">
                    {stats['comp_mb']} MB stored ({bar_pct}% of {stats['uncompressed_mb']} MB raw)
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.info(
                f"🎯 P-Frame Gate: **{stats['gated_active_frames']}** / "
                f"{stats['total_frames']} frames passed to AI "
                f"({round(100 * stats['gated_active_frames'] / max(1, stats['total_frames']), 1)}%)"
            )

            # Layer 2 ──────────────────────────────────────────────────────────
            with st.spinner("⏳ Layer 2: ANE Object Tracking → LanceDB indexing…"):
                num_tracks = lake.ingest_gated_frames(
                    stats["output_path"], active_frames, camera_id=camera_id
                )
            st.session_state.last_indexed_video_path = stats["output_path"]
            st.success(f"✅ Indexed **{num_tracks}** unique object tracklets into LanceDB!")

    st.divider()

    # ── Clear Data Lake ───────────────────────────────────────────────────────
    st.subheader("🗑️ Reset")
    if st.button("Clear Data Lake & Crops", type="secondary"):
        # Drop LanceDB table
        try:
            if lake.table_name in lake.db.table_names():
                lake.db.drop_table(lake.table_name)
        except Exception as e:
            st.warning(f"LanceDB clear: {e}")

        # Remove crop and compressed video directories
        for d in [CROPS_DIR, LAKE_VIDEOS_DIR]:
            if d.exists():
                shutil.rmtree(d)
                d.mkdir(exist_ok=True)

        # Reset session state
        st.session_state.last_stats = None
        st.session_state.last_indexed_video_path = None

        # Bust the lake cache so the new empty DB is used
        get_lake.clear()
        st.success("✅ Data lake cleared. Re-ingest a video to start fresh.")
        st.rerun()


# ── MAIN PANEL ─────────────────────────────────────────────────────────────────
st.header("🔍 Layer 2 & 3: Natural Language Search + VLM Evidence Auditor")

if st.session_state.last_stats:
    s = st.session_state.last_stats
    sign = "↓" if s["vs_input_pct"] >= 0 else "≈"
    st.caption(
        f"Last ingested: `{s['output_path']}` — "
        f"Raw {s['uncompressed_mb']} MB {sign} Compressed {s['comp_mb']} MB "
        f"({s['reduction_pct']}% entropy saved) · "
        f"{s['gated_active_frames']}/{s['total_frames']} frames indexed"
    )

col1, col2, col3 = st.columns([3, 1, 1])
with col1:
    query = st.text_input(
        "Ask your cameras anything:",
        "moving vehicle or object in the loading zone",
    )
with col2:
    min_dur = st.number_input("Min Duration (s):", min_value=0.0, value=0.0, step=0.5)
with col3:
    run_vlm = st.checkbox(
        "Run MLX 4-bit VLM Verifier",
        value=False,
        help="Loads Qwen2.5-VL-3B-4bit on demand. First run downloads ~3 GB.",
    )

# Scope filter: search only the video just ingested, or all historical data
current_only = st.toggle(
    "🔎 Search only current video",
    value=True,
    help="When ON, results are scoped to the last ingested video. Toggle OFF to search across all historical ingestions.",
)

if st.button("🚀 Query Video Data Lake", type="primary"):
    if lake.table_name not in lake.db.table_names():
        st.warning("No tracklets indexed yet. Upload a video and click 'Compress & Index' first.")
    else:
        with st.spinner("Embedding query and searching LanceDB…"):
            tbl = lake.db.open_table(lake.table_name)
            q_vec = lake.embed_text(query)
            search_q = tbl.search(q_vec).limit(5)

            # Apply SQL filters
            filters = []
            if min_dur > 0:
                filters.append(f"duration_sec >= {min_dur}")
            if current_only and st.session_state.last_indexed_video_path:
                # Escape single quotes in path
                safe_path = st.session_state.last_indexed_video_path.replace("'", "''")
                filters.append(f"video_path = '{safe_path}'")

            if filters:
                search_q = search_q.where(" AND ".join(filters))

            df = search_q.to_pandas()

        if df.empty:
            st.info(
                "No tracklets matched your criteria. "
                "Try toggling 'Search only current video' OFF, lowering Min Duration, or re-indexing."
            )
        else:
            st.success(f"Found **{len(df)}** matching tracklet(s):")
            for _, row in df.iterrows():
                with st.container(border=True):
                    c1, c2 = st.columns([1, 3])

                    # ── Crop image ────────────────────────────────────────────
                    with c1:
                        if os.path.exists(row["crop_path"]):
                            st.image(
                                row["crop_path"],
                                caption=f"Track #{row['track_id']} · {row['class_name']}",
                                width="stretch",
                            )
                        else:
                            st.caption("_(crop not found)_")

                    # ── Metadata + VLM ───────────────────────────────────────
                    with c2:
                        st.markdown(f"**Camera:** `{row['camera_id']}`  |  **Class:** `{row['class_name']}`")
                        st.markdown(
                            f"**Time window:** `{row['start_ts']}s – {row['end_ts']}s` "
                            f"&nbsp;·&nbsp; `{row['duration_sec']}s duration`"
                        )
                        st.caption(f"Source: `{row['video_path']}`")

                        if run_vlm and os.path.exists(row["crop_path"]):
                            with st.spinner("🧠 Auditing with Qwen2.5-VL-3B (MLX 4-bit)…"):
                                vlm = get_vlm()
                                verdict = vlm.verify_evidence(row["crop_path"], query)
                            st.success(f"**VLM Audit:** {verdict}")

                        # Video snippet strictly for this tracklet's timewindow
                        vpath = row.get("video_path", "")
                        if vpath and os.path.exists(vpath):
                            start_s = max(0, int(row["start_ts"]))
                            end_s = max(start_s + 1, int(np.ceil(row["end_ts"])))
                            with st.expander(f"🎬 Play Video Snippet ({start_s}s – {end_s}s)", expanded=False):
                                st.video(vpath, start_time=start_s, end_time=end_s)
