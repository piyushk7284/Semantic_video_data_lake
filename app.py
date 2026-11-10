import os
import time
import shutil
import numpy as np
import streamlit as st
from pathlib import Path
from data_lake import SemanticVideoDataLake
from agent_query import VLMVerifierM1

st.set_page_config(
    page_title="Video Lakehouse Chat",
    page_icon="🎥",
    layout="centered",
    initial_sidebar_state="collapsed",
)

UPLOAD_DIR = Path("./uploaded_videos")
UPLOAD_DIR.mkdir(exist_ok=True)
CROPS_DIR = Path("./lake_crops")
CROPS_DIR.mkdir(exist_ok=True)
LANCEDB_PATH = "./blue_lancedb"


@st.cache_resource
def get_lake(detector_model=None):
    import data_lake
    return data_lake.SemanticVideoDataLake(detector_model=detector_model)


@st.cache_resource
def get_vlm():
    return VLMVerifierM1(model_id="mlx-community/Qwen3-VL-4B-Instruct-4bit")


# ── Session State Management ──────────────────────────────────────────────────
for key, default in [
    ("messages", []),
    ("active_video_path", None),
    ("active_stats", None),
    ("vlm_cache", {}),
    ("selected_detector_path", "yolo11n.pt"),
    ("enable_hazards", True),
    ("run_vlm", False),
    ("min_relevance", 50),
    ("sample_fps", 5),
    ("processed_videos", set()),
    ("last_uploaded_sig", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# Detector Model Options
detector_choices = {}
if os.path.exists("yolo11n.pt"):
    detector_choices["⚡ YOLO11n (Ultra Fast · PyTorch)"] = "yolo11n.pt"
if os.path.exists("yolo11n.mlpackage"):
    detector_choices["⚡ YOLO11n (Ultra Fast · CoreML)"] = "yolo11n.mlpackage"
if os.path.exists("yolo11s.pt"):
    detector_choices["🎯 YOLO11s (High Accuracy · PyTorch)"] = "yolo11s.pt"
if os.path.exists("yolo11s.mlpackage"):
    detector_choices["🎯 YOLO11s (High Accuracy · CoreML)"] = "yolo11s.mlpackage"
if not detector_choices:
    detector_choices["⚡ YOLO11n (Ultra Fast)"] = "yolo11n.pt"

# Known Sample Surveillance Videos
SAMPLE_VIDEOS = {
    "🚗 Road Accident": "sample_video_hf/RoadAccidents001_x264.mp4",
    "🦹 Robbery / Theft": "sample_video_hf/Robbery032_x264.mp4",
    "🔥 Arson & Fire": "sample_video_hf/Arson014_x264.mp4",
    "💥 Explosion": "sample_video_hf/Explosion005_x264.mp4",
    "📱 Driver Phone Anomaly": "sample_videos/driver-phone-anomaly.mp4",
    "💨 Chemical Fire & Smoke": "sample_videos/chemical-fire-smoke.mp4",
}
# Filter to existing files
available_samples = {k: v for k, v in SAMPLE_VIDEOS.items() if os.path.exists(v)}


# ── TOP MINIMAL NAVBAR ────────────────────────────────────────────────────────
head_col, set_col, reset_col = st.columns([6, 2.5, 1.5], vertical_alignment="center")

with head_col:
    st.markdown("### 🎥 Video Lakehouse")
    if st.session_state.active_video_path:
        vname = Path(st.session_state.active_video_path).name
        st.caption(f"Active Video: `{vname}` · ANE CoreML YOLO + LanceDB")
    else:
        st.caption("Minimal Conversational Video Intelligence · ANE YOLO + Qwen3-VL")

with set_col:
    with st.popover("⚙️ Models & Engine", use_container_width=True):
        st.markdown("**🎯 Detection Engine**")
        det_label = st.selectbox(
            "Detector:",
            options=list(detector_choices.keys()),
            index=0,
            label_visibility="collapsed",
            key="popover_detector",
        )
        selected_detector = detector_choices[det_label]
        st.session_state.selected_detector_path = selected_detector

        st.markdown("**🧠 VLM Verifier**")
        st.session_state.run_vlm = st.toggle(
            "Enable Qwen3-VL 4-bit",
            value=st.session_state.run_vlm,
            help="Audits evidence crops locally on Apple Silicon",
            key="popover_run_vlm",
        )

        st.markdown("**🔥 Hazard Detection**")
        st.session_state.enable_hazards = st.toggle(
            "Detect Fire & Smoke",
            value=st.session_state.enable_hazards,
            help="Specialized YOLO hazard detector for fires and explosions",
            key="popover_hazards",
        )

        st.markdown("**🎚️ Relevance Threshold**")
        st.session_state.min_relevance = st.slider(
            "Min Relevance (%):",
            min_value=10,
            max_value=90,
            value=st.session_state.min_relevance,
            step=5,
            format="%d%%",
            key="popover_relevance",
        )

        st.markdown("**⚡ Sampling FPS**")
        st.session_state.sample_fps = st.slider(
            "Ingestion FPS:",
            min_value=1,
            max_value=10,
            value=st.session_state.sample_fps,
            step=1,
            key="popover_fps",
        )

        if available_samples:
            st.divider()
            st.markdown("**📁 Quick Load Sample Video**")
            sample_keys = ["-- Select a sample clip --"] + list(available_samples.keys())
            sample_sel = st.selectbox(
                "Sample Video:",
                sample_keys,
                index=0,
                label_visibility="collapsed",
                key="popover_sample_switch",
            )
            if sample_sel != "-- Select a sample clip --":
                chosen_path = available_samples[sample_sel]
                vname = Path(chosen_path).name
                st.session_state.messages.append({
                    "role": "user",
                    "content": f"📹 Switched to sample video: `{vname}`",
                    "video_preview": chosen_path,
                })
                ingest_video_now(chosen_path, vname)
                st.rerun()

        st.divider()
        if st.button("🗑️ Clear LanceDB Storage", type="secondary", use_container_width=True):
            try:
                lake_inst = get_lake(selected_detector)
                if lake_inst.table_exists():
                    lake_inst.db.drop_table(lake_inst.table_name)
            except Exception:
                pass
            if CROPS_DIR.exists():
                shutil.rmtree(CROPS_DIR)
                CROPS_DIR.mkdir(exist_ok=True)
            st.session_state.messages = []
            st.session_state.active_video_path = None
            st.session_state.active_stats = None
            st.session_state.vlm_cache = {}
            st.session_state.processed_videos = set()
            st.session_state.last_uploaded_sig = None
            get_lake.clear()
            get_vlm.clear()
            st.success("Data lake cleared.")
            st.rerun()

with reset_col:
    if st.button("🗑️ Reset", use_container_width=True, help="Clear conversation history"):
        st.session_state.messages = []
        st.session_state.vlm_cache = {}
        st.session_state.last_uploaded_sig = None
        st.rerun()

st.divider()

# Initialize Lake instance with selected detector
lake = get_lake(st.session_state.selected_detector_path)


# ── CORE INGESTION & SEARCH HELPERS ───────────────────────────────────────────
def ingest_video_now(video_path: str, filename: str):
    """Ingests video immediately and posts the confirmation message in chat."""
    t0 = time.time()
    with st.spinner(f"⏳ Extracting tracklets from {filename} (YOLO + ByteTrack + Hazard Detector)..."):
        num_tracks, d_stats = lake.ingest_video_direct(
            video_path,
            camera_id="CAM_01",
            sample_fps=st.session_state.sample_fps,
            enable_hazards=st.session_state.enable_hazards,
        )
    elapsed = max(0.01, time.time() - t0)
    fps = d_stats["sampled_frames"] / elapsed

    classes = lake.get_indexed_classes(video_path)
    cls_str = ", ".join(f"`{c}`" for c in classes) if classes else "none"

    st.session_state.active_video_path = video_path
    st.session_state.active_stats = d_stats
    st.session_state.processed_videos.add(video_path)

    st.session_state.messages.append({
        "role": "assistant",
        "content": (
            f"✅ **Ingestion Complete for `{filename}`!**\n\n"
            f"• **Tracklets Indexed:** **{num_tracks}** unique object tubes\n"
            f"• **Duration:** {d_stats['duration_sec']}s ({d_stats['sampled_frames']} sampled frames)\n"
            f"• **Processing Speed:** **{elapsed:.2f}s** (**{fps:.1f} FPS**, {d_stats['duration_sec']/elapsed:.1f}x real-time)\n"
            f"• **Detected Objects:** {cls_str}\n\n"
            f"💬 **What would you like to find?** Ask me anything (e.g. *'car hit motorcycle'*, *'person running'*, *'fire'*, *'robbery'*)!"
        ),
        "video_preview": video_path,
        "classes": classes,
        "stats": d_stats,
    })


def search_and_respond(query_text: str):
    """Executes query search and appends conversational results card."""
    video_path = st.session_state.active_video_path
    if not video_path or not os.path.exists(video_path):
        st.session_state.messages.append({
            "role": "assistant",
            "content": "⚠️ Please upload or select a video first so I can analyze and search it for you!",
        })
        return

    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": query_text,
    })

    vname = Path(video_path).name
    with st.spinner(f"🔍 Searching for '{query_text}' in {vname}..."):
        results = lake.search_lake(
            query=query_text,
            limit=6,
            min_dur=0.0,
            video_path=video_path,
            min_relevance=float(st.session_state.min_relevance),
        )

        # Run Qwen3-VL auditor if enabled
        if st.session_state.run_vlm and results:
            vlm = get_vlm()
            for r in results:
                cpath = r.get("crop_path", "")
                if os.path.exists(cpath):
                    cache_key = (cpath, query_text)
                    if cache_key in st.session_state.vlm_cache:
                        r["vlm_verdict"] = st.session_state.vlm_cache[cache_key]
                    else:
                        verdict = vlm.verify_evidence(cpath, query_text)
                        st.session_state.vlm_cache[cache_key] = verdict
                        r["vlm_verdict"] = verdict

    if not results:
        classes = lake.get_indexed_classes(video_path)
        cls_str = ", ".join(f"`{c}`" for c in classes) if classes else "none"
        st.session_state.messages.append({
            "role": "assistant",
            "content": (
                f"❌ No matching tracklets found for **'{query_text}'** above the {st.session_state.min_relevance}% relevance threshold.\n\n"
                f"ℹ️ **Categories detected in this video:** {cls_str}.\n"
                f"Try searching for one of the detected categories or lower the relevance threshold in settings."
            ),
            "query": query_text,
            "results": [],
        })
    else:
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"Found **{len(results)}** matching event(s) for **'{query_text}'** (Relevance $\\ge {st.session_state.min_relevance}\\%$):",
            "query": query_text,
            "results": results,
        })


def render_result_cards(results: list[dict]):
    """Renders sleek, clean result cards inside the assistant chat bubble."""
    for row in results:
        with st.container(border=True):
            c1, c2 = st.columns([1, 2.5])
            matched_label = row.get("matched_description", row["class_name"])
            attr_detail = row.get("attribute_detail", "")
            attr_verified = row.get("attribute_verified", False)
            crop_path = row.get("crop_path", "")

            with c1:
                if os.path.exists(crop_path):
                    st.image(
                        crop_path,
                        caption=f"Track #{row['track_id']} · {matched_label}",
                        use_container_width=True,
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

                st.markdown(
                    f"**Matched:** **`{hazard_badge}{event_badge}{matched_label}`** &nbsp;|&nbsp; "
                    f"🎯 **`{row.get('relevance_score', 0.0)}%`**"
                )

                if attr_detail:
                    badge = "✅" if attr_verified else "ℹ️"
                    st.caption(f"{badge} **Detail:** `{attr_detail}`")

                st.markdown(
                    f"⏱️ **Window:** `{row['start_ts']}s – {row['end_ts']}s` "
                    f"&nbsp;·&nbsp; `{row['duration_sec']}s duration`"
                )

                # VLM Audit Verdict
                vlm_verdict = row.get("vlm_verdict")
                if vlm_verdict:
                    v_lower = vlm_verdict.lower()
                    is_match = (
                        (vlm_verdict.startswith("[MATCH]") or vlm_verdict.startswith("MATCH:"))
                        and not vlm_verdict.startswith("[NO MATCH]")
                        and not vlm_verdict.startswith("NO MATCH:")
                        and "does not support" not in v_lower
                        and "no phone" not in v_lower
                    )
                    if is_match:
                        st.success(f"**Qwen3-VL:** {vlm_verdict}")
                    else:
                        st.warning(f"**Qwen3-VL:** {vlm_verdict}")

                # Embedded video snippet player
                vpath = row.get("video_path", "")
                if vpath and os.path.exists(vpath):
                    start_s = max(0, int(row["start_ts"]))
                    end_s = max(start_s + 1, int(np.ceil(row["end_ts"])))
                    with st.expander(f"🎬 Play Snippet ({start_s}s – {end_s}s)", expanded=False):
                        st.video(vpath, start_time=start_s, end_time=end_s)


# ── CHAT MESSAGE STREAM ───────────────────────────────────────────────────────
# Instant Video Upload Area (Ingestion starts immediately upon adding video)
direct_upload = None
if not st.session_state.active_video_path:
    with st.container(border=True):
        st.markdown("#### 📹 Add a Video to Begin Analysis")
        st.caption("Extraction and ingestion will begin immediately as soon as the video is added — no query required.")
        direct_upload = st.file_uploader(
            "Upload Video",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            key="direct_file_uploader",
            label_visibility="collapsed",
        )
        if available_samples:
            st.markdown("**Or pick a sample surveillance video:**")
            sample_selected = st.pills(
                "Sample Videos:",
                options=list(available_samples.keys()),
                key="welcome_sample_pills",
                label_visibility="collapsed",
            )
            if sample_selected:
                chosen_path = available_samples[sample_selected]
                vname = Path(chosen_path).name
                st.session_state.messages.append({
                    "role": "user",
                    "content": f"📹 Selected sample video: `{vname}`",
                    "video_preview": chosen_path,
                })
                ingest_video_now(chosen_path, vname)
                st.rerun()
else:
    with st.expander("➕ Upload / Switch Video", expanded=False):
        c_up, c_samp = st.columns([1.5, 1])
        with c_up:
            direct_upload = st.file_uploader(
                "Upload new video (MP4, MOV, AVI, MKV, WEBM):",
                type=["mp4", "mov", "avi", "mkv", "webm"],
                key="switch_file_uploader",
            )
        with c_samp:
            if available_samples:
                st.markdown("**Sample Videos:**")
                sample_keys = ["-- Switch sample --"] + list(available_samples.keys())
                sw_choice = st.selectbox(
                    "Sample:",
                    sample_keys,
                    index=0,
                    label_visibility="collapsed",
                    key="switch_sample_select_inline",
                )
                if sw_choice != "-- Switch sample --":
                    chosen_path = available_samples[sw_choice]
                    vname = Path(chosen_path).name
                    st.session_state.messages.append({
                        "role": "user",
                        "content": f"📹 Switched to sample video: `{vname}`",
                        "video_preview": chosen_path,
                    })
                    ingest_video_now(chosen_path, vname)
                    st.rerun()

# Trigger extraction and ingestion immediately as soon as file is added!
if direct_upload is not None:
    file_sig = f"{direct_upload.name}_{direct_upload.size}"
    if file_sig != st.session_state.get("last_uploaded_sig"):
        st.session_state.last_uploaded_sig = file_sig
        save_path = UPLOAD_DIR / direct_upload.name
        with open(save_path, "wb") as f:
            f.write(direct_upload.getbuffer())

        video_path_str = str(save_path)
        st.session_state.messages.append({
            "role": "user",
            "content": f"📹 Added video: `{direct_upload.name}`",
            "video_preview": video_path_str,
        })
        # EXTRACTION AND INGESTION BEGINS IMMEDIATELY!
        ingest_video_now(video_path_str, direct_upload.name)
        st.rerun()

# Render all existing conversation messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("video_preview") and os.path.exists(msg["video_preview"]):
            st.video(msg["video_preview"])
        if msg.get("content"):
            st.markdown(msg["content"])
        if msg.get("results"):
            render_result_cards(msg["results"])


# ── CHAT INPUT (INDEPENDENT CONVERSATIONAL QUERY) ───────────────────────────────
user_input = st.chat_input(
    "Ask anything about the video (e.g. 'car hit motorcycle', 'fire', 'person')...",
    accept_file=True,
    file_type=["mp4", "mov", "avi", "mkv", "webm"],
)

if user_input:
    # Handle files attached to the chat input (if user attached via paperclip)
    files = getattr(user_input, "files", []) if hasattr(user_input, "files") else []
    query_text = user_input.text if hasattr(user_input, "text") else str(user_input)
    query_text = query_text.strip()

    if files:
        uploaded_file = files[0]
        save_path = UPLOAD_DIR / uploaded_file.name
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        video_path_str = str(save_path)
        st.session_state.messages.append({
            "role": "user",
            "content": f"📹 Added video: `{uploaded_file.name}`",
            "video_preview": video_path_str,
        })

        # Ingest immediately upon upload!
        ingest_video_now(video_path_str, uploaded_file.name)

        # If user also typed a query with the upload, process it immediately!
        if query_text:
            search_and_respond(query_text)

        st.rerun()

    elif query_text:
        # User submitted a query via chat independently
        search_and_respond(query_text)
        st.rerun()
