import os
import shutil
import numpy as np
import streamlit as st
from pathlib import Path
from data_lake import SemanticVideoDataLake
from agent_query import VLMVerifierM1

st.set_page_config(page_title="Semantic Video Data Lake (M1 8GB)", layout="wide")
st.title("🎥 Semantic Video Data Lake — MVP")
st.caption(
    "Fast ANE Tracklet Lakehouse (LanceDB + CoreML INT8 YOLO11) · "
    "ViT-B-32 (OpenAI) Multimodal Embeddings · "
    "MLX 4-bit VLM Verification"
)

UPLOAD_DIR = Path("./uploaded_videos")
UPLOAD_DIR.mkdir(exist_ok=True)
CROPS_DIR = Path("./lake_crops")
CROPS_DIR.mkdir(exist_ok=True)
LANCEDB_PATH = "./blue_lancedb"


@st.cache_resource
def get_lake(detector_model=None):
    try:
        import data_lake
        return data_lake.SemanticVideoDataLake(detector_model=detector_model)
    except TypeError:
        import importlib
        import data_lake
        importlib.reload(data_lake)
        return data_lake.SemanticVideoDataLake(detector_model=detector_model)


@st.cache_resource
def get_vlm():
    return VLMVerifierM1(model_id="mlx-community/Qwen3-VL-4B-Instruct-4bit")

# ── Session State Management ──────────────────────────────────────────────────
for key, default in [
    ("video_source", None),
    ("last_indexed_video_path", None),
    ("last_stats", None),
    ("search_results", None),
    ("last_search_query", None),
    ("search_query_input", "person walking"),
    ("vlm_cache", {}),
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

    # ── Object Detector Selection ─────────────────────────────────────────────
    st.subheader("🎯 Detection Engine")
    detector_choices = {}
    if os.path.exists("yolo11n.pt"):
        detector_choices["⚡ YOLO11n (Ultra Fast · PyTorch) — Recommended"] = "yolo11n.pt"
    if os.path.exists("yolo11n.mlpackage"):
        detector_choices["⚡ YOLO11n (Ultra Fast · CoreML)"] = "yolo11n.mlpackage"
    if os.path.exists("yolo11s.pt"):
        detector_choices["🎯 YOLO11s (High Accuracy · PyTorch)"] = "yolo11s.pt"
    if os.path.exists("yolo11s.mlpackage"):
        detector_choices["🎯 YOLO11s (High Accuracy · CoreML)"] = "yolo11s.mlpackage"

    if not detector_choices:
        detector_choices["YOLO11n (Ultra Fast)"] = "yolo11n.pt"

    selected_detector_label = st.selectbox(
        "Detector Model:",
        options=list(detector_choices.keys()),
        index=0,
        help="YOLO11n provides real-time 23+ FPS batched detection with minimal memory footprint (5.4MB). YOLO11s provides higher precision (+7.5 mAP) on dense scenes.",
        key="selected_detector_key",
    )
    selected_detector_path = detector_choices[selected_detector_label]
    lake = get_lake(selected_detector_path)

    st.divider()

    # ── Fast Ingestion & Indexing ─────────────────────────────────────────────
    st.subheader("⚡ Ingestion & Indexing")
    camera_id = st.text_input("Camera Tag:", "CAM_DOCK_01")
    sample_fps = st.slider(
        "Sampling Rate (FPS):",
        min_value=1,
        max_value=10,
        value=5,
        help="How many frames per second to inspect with CoreML YOLO on Apple Neural Engine.",
    )

    enable_hazards = st.checkbox(
        "🔥 Detect Fire & Smoke Hazards",
        value=True,
        help="Enables specialized YOLO fire/smoke/explosion detector to index emergency hazard events alongside COCO objects.",
        key="enable_hazards_checkbox",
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
            with st.spinner("⏳ Extracting tracklets (CoreML ANE YOLO + Hazard Detector + ByteTrack -> LanceDB)..."):
                num_tracks, d_stats = lake.ingest_video_direct(
                    video_source,
                    camera_id=camera_id,
                    sample_fps=sample_fps,
                    enable_hazards=enable_hazards,
                )

            st.session_state.last_indexed_video_path = video_source
            st.session_state.last_stats = d_stats
            st.session_state.search_results = None
            st.session_state.last_search_query = None

            st.success(f"✅ Ingestion Complete! Indexed **{num_tracks}** unique object tracklets.")
            st.info(
                f"📊 Processed **{d_stats['sampled_frames']}** sampled frames "
                f"across {d_stats['duration_sec']}s video in seconds."
            )

    st.divider()

    # ── Sidebar Tracklets Inspector Dropdown ───────────────────────────────────
    st.subheader("📋 Tracklet Inspector")
    active_path = st.session_state.last_indexed_video_path or video_source
    tracklets = lake.get_all_tracklets(video_path=active_path)

    if not tracklets and not active_path:
        tracklets = lake.get_all_tracklets()

    if not tracklets:
        st.caption("No tracklets indexed yet.")
    else:
        st.caption(f"**{len(tracklets)} unique tracklet(s)** indexed.")
        options = {
            f"#{t['track_id']} · {t['class_name']} ({t['start_ts']}s – {t['end_ts']}s)": t
            for t in tracklets
        }
        selected_label = st.selectbox(
            "Select tracklet to inspect:",
            options=list(options.keys()),
            key="tracklet_inspector_select",
        )
        selected_t = options[selected_label]

        with st.expander("👁️ Tracklet Preview", expanded=True):
            if os.path.exists(selected_t["crop_path"]):
                st.image(
                    selected_t["crop_path"],
                    caption=f"Track #{selected_t['track_id']} · {selected_t['class_name']}",
                    width="stretch",
                )
            st.markdown(f"**Class:** `{selected_t['class_name']}` &nbsp;|&nbsp; **Camera:** `{selected_t['camera_id']}`")
            if selected_t.get("event_tag"):
                st.markdown(f"**Incident Tag:** `{selected_t['event_tag'].replace('_', ' ').title()}`")
            st.markdown(f"**Window:** `{selected_t['start_ts']}s – {selected_t['end_ts']}s` (`{selected_t['duration_sec']}s duration`)")

            vpath = selected_t.get("video_path", "")
            if vpath and os.path.exists(vpath):
                s_time = max(0, int(selected_t["start_ts"]))
                e_time = max(s_time + 1, int(np.ceil(selected_t["end_ts"])))
                st.video(vpath, start_time=s_time, end_time=e_time)

    st.divider()

    # ── Clear Lake ────────────────────────────────────────────────────────────
    st.subheader("🗑️ Reset")
    if st.button("Clear Data Lake & Crops", type="secondary"):
        try:
            if lake.table_exists():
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
        st.session_state.search_query_input = "person walking"
        st.session_state.vlm_cache = {}

        get_lake.clear()
        get_vlm.clear()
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

with st.form("search_form", border=False):
    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input(
            "Ask your cameras anything:",
            key="search_query_input",
            placeholder="e.g. person walking, worker, chair, laptop, vehicle, red jacket",
        )
    with col2:
        min_dur = st.number_input("Min Duration (s):", min_value=0.0, value=0.0, step=0.5)

    col_ctrl1, col_ctrl2 = st.columns([1, 1])
    with col_ctrl1:
        current_only = st.toggle(
            "🔎 Search only current video",
            value=True,
            help="Scopes query strictly to the current video. Toggle OFF to search across all historical indexed videos.",
        )
    with col_ctrl2:
        min_relevance = st.slider(
            "Relevance Threshold (%):",
            min_value=10,
            max_value=90,
            value=50,
            step=5,
            format="%d%%",
            help="Filters out objects below this relevance confidence. Default is 50%.",
        )

    search_submitted = st.form_submit_button("🚀 Search Video Data Lake", type="primary")

col_vlm, _ = st.columns([2, 2])
with col_vlm:
    run_vlm = st.checkbox(
        "Run Local Qwen3-VL Verifier",
        value=False,
        help="Runs local Qwen3-VL-4B on Apple Silicon to audit evidence crops on demand.",
    )
    if run_vlm:
        st.caption("🧠 Engine: `Qwen3-VL-4B-Instruct-4bit`")

# Execute Search (Triggered immediately on Enter key or clicking Search button)
if search_submitted:
    active_query = (query or "").strip()
    if not active_query:
        st.warning("Please enter a search query.")
    elif not lake.table_exists():
        st.warning("No tracklets indexed yet. Please ingest a video from the sidebar first.")
        st.session_state.search_results = None
    else:
        st.session_state.last_search_query = active_query
        target_path = st.session_state.last_indexed_video_path if current_only else None
        with st.spinner(f"Searching for '{active_query}' in LanceDB..."):
            results = lake.search_lake(
                query=active_query,
                limit=6,
                min_dur=min_dur,
                video_path=target_path,
                min_relevance=float(min_relevance),
            )
        st.session_state.search_results = results

# Display Results
if st.session_state.search_results is not None:
    results = st.session_state.search_results
    q_text = st.session_state.last_search_query or query

    if not results:
        target_path = st.session_state.last_indexed_video_path if current_only else None
        available_classes = lake.get_indexed_classes(target_path)
        avail_str = ", ".join(f"`{c}`" for c in available_classes) if available_classes else "none"

        st.info(
            f"❌ No matching tracklets found for **'{q_text}'** above the {min_relevance}% relevance threshold.\n\n"
            f"ℹ️ **Base categories detected in this video:** {avail_str}. "
            f"If searching for specific visual attributes (e.g. *'with a hat'*), ensure the footage contains subjects visibly wearing that attribute, or adjust the Relevance Threshold slider."
        )
    else:
        st.success(f"Found **{len(results)}** matching tracklet(s) for **'{q_text}'** (Relevance $\\ge {min_relevance}\\%$):")

        for row in results:
            with st.container(border=True):
                c1, c2 = st.columns([1, 3])
                matched_label = row.get("matched_description", row["class_name"])
                attr_detail = row.get("attribute_detail", "")
                attr_verified = row.get("attribute_verified", False)

                with c1:
                    if os.path.exists(row["crop_path"]):
                        st.image(
                            row["crop_path"],
                            caption=f"Track #{row['track_id']} · {matched_label}",
                            width="stretch",
                        )
                    else:
                        st.caption("_(crop not found)_")

                with c2:
                    hazard_badge = ""
                    if row["class_name"] == "fire":
                        hazard_badge = "🔥 "
                    elif row["class_name"] == "smoke":
                        hazard_badge = "💨 "

                    event_tag = str(row.get("event_tag", ""))
                    event_badge = ""
                    if event_tag == "vehicle_collision":
                        event_badge = "💥 [Collision/Accident] "
                    elif event_tag == "person_interaction":
                        event_badge = "⚠️ [Incident Interaction] "
                    elif event_tag == "hazard":
                        event_badge = "🔥 [Hazard] "

                    if matched_label.lower() != row["class_name"].lower():
                        st.markdown(
                            f"🎯 **Matched:** **`{hazard_badge}{event_badge}{matched_label}`** &nbsp;|&nbsp; "
                            f"**Base Class:** `{row['class_name']}` &nbsp;|&nbsp; "
                            f"🎯 **Relevance:** **`{row.get('relevance_score', 0.0)}%`**"
                        )
                    else:
                        st.markdown(
                            f"🎯 **Class:** `{hazard_badge}{event_badge}{row['class_name']}` &nbsp;|&nbsp; "
                            f"**Camera:** `{row['camera_id']}` &nbsp;|&nbsp; "
                            f"🎯 **Relevance:** **`{row.get('relevance_score', 0.0)}%`**"
                        )

                    if attr_detail:
                        badge = "✅" if attr_verified else "ℹ️"
                        st.caption(f"{badge} **Visual Verification:** `{attr_detail}`")

                    st.markdown(
                        f"**Time Window:** `{row['start_ts']}s – {row['end_ts']}s` "
                        f"&nbsp;·&nbsp; `{row['duration_sec']}s duration`"
                    )
                    st.caption(f"Source: `{row['video_path']}`")

                    # VLM Audit (with session state caching to prevent repeated inference on reruns)
                    if run_vlm and os.path.exists(row["crop_path"]):
                        cache_key = (row["crop_path"], q_text)
                        if cache_key in st.session_state.vlm_cache:
                            verdict = st.session_state.vlm_cache[cache_key]
                        else:
                            with st.spinner("🧠 Auditing with Qwen3-VL…"):
                                vlm = get_vlm()
                                verdict = vlm.verify_evidence(row["crop_path"], q_text)
                                st.session_state.vlm_cache[cache_key] = verdict

                        # Strictly check for positive match (avoid matching '[NO MATCH]')
                        v_lower = verdict.lower()
                        is_match = (
                            (verdict.startswith("[MATCH]") or verdict.startswith("MATCH:"))
                            and not verdict.startswith("[NO MATCH]")
                            and not verdict.startswith("NO MATCH:")
                            and "does not support the query" not in v_lower
                            and "not supported" not in v_lower
                            and "no phone" not in v_lower
                        )
                        if is_match:
                            st.success(f"**VLM Audit (Qwen3-VL):** {verdict}")
                        else:
                            st.warning(f"**VLM Audit (Qwen3-VL):** {verdict}")

                    # Video snippet player strictly for this tracklet's time window
                    vpath = row.get("video_path", "")
                    if vpath and os.path.exists(vpath):
                        start_s = max(0, int(row["start_ts"]))
                        end_s = max(start_s + 1, int(np.ceil(row["end_ts"])))
                        with st.expander(f"🎬 Play Video Snippet ({start_s}s – {end_s}s)", expanded=False):
                            st.video(vpath, start_time=start_s, end_time=end_s)
