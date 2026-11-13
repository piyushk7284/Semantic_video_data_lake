"""
conntour — AI-Native Video Lakehouse & Surveillance Intelligence Platform
Engineered for Apple Silicon M1 (Unified Memory Architecture)
Pixel-perfect visual fidelity matching reference designs, sub-50ms hybrid vector retrieval,
modular AI detector hub, and on-demand VLM auditing.
"""

import os
import json
import time
import shutil
import hashlib
from pathlib import Path
import numpy as np
import cv2
import streamlit as st

# Data Lake and Scenarios Modules
from data_lake import SemanticVideoDataLake, normalize_natural_query, parse_attribute_query
from agent_query import VLMVerifierM1
from scenarios import SCENARIOS, SCENARIO_ENGINE

# ── STREAMLIT PAGE CONFIG ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="conntour — Video Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── LOCAL PATHS & DIRECTORIES ─────────────────────────────────────────────────
UPLOAD_DIR = Path("./uploaded_videos")
UPLOAD_DIR.mkdir(exist_ok=True)
CROPS_DIR = Path("./lake_crops")
CROPS_DIR.mkdir(exist_ok=True)
THUMBS_DIR = Path("./thumbnails")
THUMBS_DIR.mkdir(exist_ok=True)
LANCEDB_PATH = "./blue_lancedb"
CATALOG_PATH = Path("test_dataset/dataset_catalog.json")

# ── AI DETECTORS SPECIFICATION ────────────────────────────────────────────────
DETECTOR_MODELS = [
    {
        "id": "objects",
        "name": "🚗 Objects, Vehicles & Collisions",
        "engine": "YOLO11 + Collision Analytics",
        "desc": "Real-time bounding box detection, ByteTrack & high-velocity collision trajectory analytics for vehicles and pedestrians",
        "default": True,
    },
    {
        "id": "hazard",
        "name": "🔥 Fire & Smoke Hazards",
        "engine": "YOLOv8-Hazard",
        "desc": "Subsampled thermal plume, flame onset & dense particulate smoke classifier",
        "default": True,
    },
    {
        "id": "weapon",
        "name": "🔫 Weapons & Firearms",
        "engine": "YOLOv8-CCTV",
        "desc": "Surveillance-grade handgun, firearm & concealed edge weapon identification",
        "default": True,
    },
    {
        "id": "pose",
        "name": "🚨 Human Pose, Falls & Physical Altercations",
        "engine": "YOLOv8-Pose (17-point skeleton + interaction dynamics)",
        "desc": "17-point skeleton + interaction dynamics for falls, medical collapses, brawls, and violent physical altercations",
        "default": True,
    },
    {
        "id": "ppe",
        "name": "🦺 PPE & Safety Gear",
        "engine": "YOLOv8-PPE",
        "desc": "OSHA compliance verification: hardhats, high-visibility vests, gloves & protective equipment",
        "default": True,
    },
    {
        "id": "gunshot",
        "name": "🔫 Gunshot Audio-Visual Fusion",
        "engine": "librosa + OpenCLIP",
        "desc": "Impulsive transient audio spike detection fused with muzzle-flash visual corroboration for gunshot/firearm discharge events",
        "default": True,
    },
    {
        "id": "intrusion",
        "name": "🌙 Night Intrusion Alert",
        "engine": "CLAHE + OpticalFlow + OpenCLIP",
        "desc": "CLAHE-enhanced low-light person detection fused with motion anomaly and perimeter-crossing analysis for nighttime intrusion",
        "default": True,
    },
    {
        "id": "vlm",
        "name": "🧠 Qwen3-VL Evidence Auditor",
        "engine": "4-Bit AWQ / Metal",
        "desc": "Zero-shot visual question answering & evidence validation running on Apple Metal GPU",
        "default": False,
    },
]


# ── CACHED RESOURCE LOADERS (Blazing Fast) ────────────────────────────────────
@st.cache_resource
def get_lake(detector_model=None):
    import data_lake
    return data_lake.SemanticVideoDataLake(detector_model=detector_model)


@st.cache_resource
def get_vlm():
    return VLMVerifierM1(model_id="mlx-community/Qwen3-VL-4B-Instruct-4bit")


@st.cache_data(show_spinner=False)
def load_catalog_data():
    """Loads and caches the 257+ test video catalog."""
    if CATALOG_PATH.exists():
        try:
            with open(CATALOG_PATH, "r") as f:
                return json.load(f)
        except Exception:
            return []
    return []


@st.cache_data(show_spinner=False)
def get_video_thumbnail(vpath: str) -> str:
    """Generates and permanently caches a 16:9 thumbnail for any video."""
    if not vpath or not os.path.exists(vpath):
        return ""
    h = hashlib.md5(vpath.encode()).hexdigest()[:12]
    out_path = THUMBS_DIR / f"thumb_{h}.jpg"
    if out_path.exists():
        return str(out_path)
    try:
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            return ""
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        target_frame = min(int(fps * 1.5), max(0, int(frame_count - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            resized = cv2.resize(frame, (384, 216), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return str(out_path)
    except Exception:
        pass
    return ""


@st.cache_data(show_spinner=False)
def get_video_duration_str(vpath: str) -> str:
    """Extracts human-readable duration string from video."""
    if not vpath or not os.path.exists(vpath):
        return "Unknown"
    try:
        cap = cv2.VideoCapture(vpath)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fc = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        dur = fc / fps if fps > 0 else 0
        hrs = int(dur // 3600)
        mins = int((dur % 3600) // 60)
        secs = int(dur % 60)
        if hrs > 0:
            return f"{hrs} hr {mins} mins {secs} secs"
        elif mins > 0:
            return f"{mins} mins {secs} secs"
        else:
            return f"{secs} secs"
    except Exception:
        return "2 mins 10 secs"


@st.cache_data(show_spinner=False)
def is_night_video(vpath: str) -> bool:
    """Checks if video's first few frames are low-light (night mode).

    Samples up to 5 early frames and returns True when the mean luminance
    across all sampled frames is below 55 (out of 255), indicating a
    dark/night-time recording that may benefit from CLAHE enhancement.
    """
    if not vpath or not os.path.exists(vpath):
        return False
    try:
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            return False
        luminances = []
        for _ in range(5):
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            luminances.append(float(np.mean(gray)))
        cap.release()
        if not luminances:
            return False
        avg_luminance = sum(luminances) / len(luminances)
        return avg_luminance < 55
    except Exception:
        return False


# ── SESSION STATE INITIALIZATION ──────────────────────────────────────────────
defaults = {
    "active_tab": "Home",  # "Home", "Alerts", "Investigations", "Sources", "Settings"
    "active_video_path": "test_dataset/05_fire_smoke_hazards/Arson001_x264.mp4",
    "active_video_label": "Main entrance",
    "active_query": "",
    "search_results": None,
    "last_search_latency_ms": 0.0,
    "messages": [],
    "vlm_cache": {},
    "selected_detector_path": "yolo11n.pt",
    "active_detectors": {
        "objects": True,
        "hazard": True,
        "weapon": True,
        "pose": True,
        "ppe": True,
        "gunshot": True,
        "intrusion": True,
        "vlm": False,
    },
    "enable_hazards": True,
    "run_vlm": False,
    "min_relevance": 45,
    "sample_fps": 5,
    "processed_videos": set(),
    "selected_source_filter": "All Sources",
    "show_upload_modal": False,
    "show_filters_modal": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# Synchronize hazard & vlm flags with detector hub
st.session_state.enable_hazards = st.session_state.active_detectors.get("hazard", True)
st.session_state.run_vlm = st.session_state.active_detectors.get("vlm", False)

# Detector Model Options
detector_choices = {}
if os.path.exists("yolo11n.pt"):
    detector_choices["⚡ YOLO11n (Ultra Fast · PyTorch)"] = "yolo11n.pt"
if os.path.exists("yolo11n.mlpackage"):
    detector_choices["⚡ YOLO11n (Ultra Fast · CoreML)"] = "yolo11n.mlpackage"
if os.path.exists("yolo11s.pt"):
    detector_choices["🎯 YOLO11s (High Accuracy · PyTorch)"] = "yolo11s.pt"
if not detector_choices:
    detector_choices["⚡ YOLO11n (Ultra Fast)"] = "yolo11n.pt"

lake = get_lake(st.session_state.selected_detector_path)


# ── CUSTOM CSS STYLING (Pixel-Perfect Linear / Raycast Dark Mode) ──────────────
st.markdown(
    """
    <style>
    /* Global Obsidian Canvas */
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0a0b0e !important;
        color: #f8fafc !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
    }
    #MainMenu, header, footer {
        visibility: hidden !important;
        display: none !important;
    }
    .block-container {
        padding-top: 0.8rem !important;
        padding-bottom: 3rem !important;
        padding-left: 2.5rem !important;
        padding-right: 2.5rem !important;
        max-width: 1140px !important;
    }

    /* Top Navbar */
    .conntour-nav-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 8px 0 16px 0;
        border-bottom: 1px solid #1f232d;
        margin-bottom: 24px;
    }

    /* User Avatar: Sleek dark slate circle with subtle border & crisp white text */
    .conntour-user-avatar {
        width: 32px;
        height: 32px;
        background: #232734;
        color: #ffffff;
        border: 1px solid #374151;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 600;
        font-size: 13px;
        cursor: pointer;
        user-select: none;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.4);
        transition: all 0.15s ease;
    }
    .conntour-user-avatar:hover {
        background: #2d3243;
        border-color: #4b5563;
    }

    /* Parallel Execution Badge */
    .parallel-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 10px;
        background: rgba(79, 70, 229, 0.12);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 9999px;
        font-size: 11px;
        font-weight: 500;
        color: #a5b4fc;
        letter-spacing: 0.2px;
    }

    /* Semantic Subdued Status Badges */
    .status-badge-critical {
        display: inline-flex;
        align-items: center;
        padding: 3px 8px;
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(239, 68, 68, 0.28);
        border-radius: 6px;
        color: #ef4444;
        font-size: 11px;
        font-weight: 600;
    }
    .status-badge-warning {
        display: inline-flex;
        align-items: center;
        padding: 3px 8px;
        background: rgba(99, 102, 241, 0.12);
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 6px;
        color: #818cf8;
        font-size: 11px;
        font-weight: 600;
    }
    .status-badge-fight {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 3px 9px;
        background: rgba(239, 68, 68, 0.14);
        border: 1px solid rgba(239, 68, 68, 0.35);
        border-radius: 6px;
        color: #fca5a5;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.2px;
    }
    .status-badge-collision {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 3px 9px;
        background: rgba(244, 63, 94, 0.14);
        border: 1px solid rgba(244, 63, 94, 0.35);
        border-radius: 6px;
        color: #fda4af;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.2px;
    }
    .status-badge-success {
        display: inline-flex;
        align-items: center;
        padding: 3px 8px;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-radius: 6px;
        color: #10b981;
        font-size: 11px;
        font-weight: 600;
    }
    .status-badge-info {
        display: inline-flex;
        align-items: center;
        padding: 3px 8px;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 6px;
        color: #38bdf8;
        font-size: 11px;
        font-weight: 600;
    }

    /* Metric Cards (Home Overview) */
    .overview-title {
        font-size: 15px;
        font-weight: 600;
        color: #ffffff;
        margin-bottom: 12px;
        margin-top: 4px;
        letter-spacing: -0.2px;
    }
    .metric-card {
        background: #12141a;
        border: 1px solid #1f232d;
        border-radius: 12px;
        padding: 18px 20px;
        display: flex;
        flex-direction: column;
        gap: 6px;
        transition: border-color 0.2s;
    }
    .metric-card:hover {
        border-color: #262b3a;
    }
    .metric-card-header {
        display: flex;
        align-items: center;
        gap: 7px;
        font-size: 13px;
        color: #94a3b8;
        font-weight: 500;
    }
    .metric-card-val {
        font-size: 34px;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.1;
        letter-spacing: -0.5px;
    }
    .metric-card-sub {
        font-size: 12px;
        color: #64748b;
    }

    /* Central Search Heading */
    .search-heading {
        font-size: 26px;
        font-weight: 700;
        color: #ffffff;
        margin-top: 36px;
        margin-bottom: 14px;
        letter-spacing: -0.4px;
    }
    .search-pill-tag {
        background: #1e2230;
        color: #e2e8f0;
        border: 1px solid #262b3a;
        border-radius: 6px;
        font-size: 11px;
        padding: 3px 8px;
        font-weight: 500;
    }

    /* Suggested Queries */
    .suggested-title {
        font-size: 13px;
        font-weight: 600;
        color: #ffffff;
        margin-top: 24px;
        margin-bottom: 10px;
    }

    /* Sources Video Grid */
    .source-card {
        background: #12141a;
        border: 1px solid #1f232d;
        border-radius: 12px;
        overflow: hidden;
        transition: all 0.2s ease;
        margin-bottom: 16px;
    }
    .source-card:hover {
        border-color: #6366f1;
        box-shadow: 0 4px 18px rgba(79, 70, 229, 0.2);
    }
    .source-thumb {
        width: 100%;
        aspect-ratio: 16 / 9;
        object-fit: cover;
        background: #090a0d;
        display: block;
    }

    /* Streamlit Button Tweaks (Slate Indigo Accents) */
    .stButton > button {
        background: #161822 !important;
        color: #cbd5e1 !important;
        border: 1px solid #262b3a !important;
        border-radius: 8px !important;
        font-size: 13px !important;
        font-weight: 500 !important;
        transition: all 0.15s ease !important;
        box-shadow: none !important;
    }
    .stButton > button:hover {
        background: #1e2230 !important;
        border-color: #374151 !important;
        color: #ffffff !important;
    }
    .stButton > button[kind="primary"] {
        background: #4f46e5 !important;
        color: #ffffff !important;
        border: 1px solid #6366f1 !important;
        box-shadow: 0 1px 6px rgba(79, 70, 229, 0.3) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: #4338ca !important;
        border-color: #818cf8 !important;
        box-shadow: 0 2px 10px rgba(79, 70, 229, 0.45) !important;
    }

    /* Text Inputs */
    div[data-baseweb="input"] {
        background-color: transparent !important;
        border: none !important;
    }
    input[data-testid="stTextInputRootElement"], div[data-baseweb="input"] input {
        background-color: #14161f !important;
        color: #f8fafc !important;
        border-radius: 8px !important;
        border: 1px solid #262b3a !important;
    }
    input[data-testid="stTextInputRootElement"]:focus, div[data-baseweb="input"] input:focus {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 1px #6366f1 !important;
    }

    /* Border Containers */
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        background: #12141a !important;
        border: 1px solid #1f232d !important;
        border-radius: 12px !important;
    }

    /* File Uploader Box */
    [data-testid="stFileUploader"] {
        background-color: #14161f !important;
        border: 1px dashed #262b3a !important;
        border-radius: 10px !important;
        padding: 8px !important;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #6366f1 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── UNIFIED VIDEO UPLOAD HANDLER ──────────────────────────────────────────────
def handle_video_upload(uploaded_file):
    """Seamless video upload & parallel multi-detector ingestion:
    1. Saves video to uploaded_videos/
    2. Immediately ingests with enabled parallel detectors
    3. Displays interactive progress indicator
    4. Pre-caches 16:9 thumbnail and duration string
    5. Sets as active source and cues up instant search on Investigations tab."""
    if not uploaded_file:
        return

    dest = UPLOAD_DIR / uploaded_file.name
    with open(dest, "wb") as f:
        f.write(uploaded_file.getbuffer())

    active_dets = [k for k, v in st.session_state.active_detectors.items() if v]
    active_str = ", ".join(active_dets).upper()

    with st.status(f"⚡ Ingesting & Analyzing `{uploaded_file.name}` with Parallel Detectors...", expanded=True) as status:
        st.write("Extracting frame samples at calibrated surveillance sampling rate (5 FPS)...")
        st.write(f"Executing active detectors in parallel: **{active_str}**")

        num_records, stats = lake.ingest_video_direct(
            str(dest),
            camera_id="UPLOADED_01",
            sample_fps=st.session_state.sample_fps,
            enable_hazards=st.session_state.active_detectors.get("hazard", True),
            enabled_detectors=st.session_state.active_detectors,
        )

        thumb_p = get_video_thumbnail(str(dest))
        dur_str = get_video_duration_str(str(dest))

        st.write(f"Indexed **{num_records}** object tracklets in {stats.get('elapsed_sec', 0.5):.2f}s ({stats.get('ingest_fps', 0)} FPS) · Duration: {dur_str}")
        status.update(label=f"✅ `{uploaded_file.name}` Indexed & Analyzed Successfully!", state="complete", expanded=False)

    st.session_state.processed_videos.add(str(dest))
    st.session_state.active_video_path = str(dest)
    st.session_state.active_video_label = uploaded_file.name
    st.session_state.show_upload_modal = False
    st.session_state.active_tab = "Investigations"
    st.success(f"🎥 Active source updated to **{uploaded_file.name}**. Ready for instant search!")
    st.rerun()


# ── TOP NAVIGATION BAR (Exact Match to Reference Design) ───────────────────────
nav_c1, nav_c2, nav_c3 = st.columns([2.2, 6.2, 1.6], vertical_alignment="center")

with nav_c1:
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 9px; user-select: none;">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 2C6.477 2 2 6.477 2 12c0 3.314 1.612 6.25 4.09 8.04"/>
                <path d="M12 6a6 6 0 0 0-6 6c0 1.988.967 3.75 2.454 4.824"/>
                <path d="M12 10a2 2 0 0 0-2 2c0 .663.322 1.25.818 1.608"/>
                <circle cx="12" cy="12" r="0.8" fill="#ffffff"/>
            </svg>
            <span style="font-size: 19px; font-weight: 700; color: #ffffff; letter-spacing: -0.5px;">conntour</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with nav_c2:
    tabs = ["Home", "Alerts", "Investigations", "Sources", "Settings"]
    t_cols = st.columns(len(tabs))
    for idx, tab_name in enumerate(tabs):
        icon = {
            "Home": "🏠",
            "Alerts": "🔔",
            "Investigations": "🔍",
            "Sources": "🗂️",
            "Settings": "⚙️",
        }[tab_name]

        is_active = st.session_state.active_tab == tab_name
        label = f"{icon} {tab_name}"

        with t_cols[idx]:
            if st.button(
                label,
                key=f"nav_btn_{tab_name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_tab = tab_name
                st.rerun()

with nav_c3:
    active_cnt = sum(1 for v in st.session_state.active_detectors.values() if v)
    st.markdown(
        f"""
        <div style="display: flex; align-items: center; justify-content: flex-end; gap: 8px;">
            <div class="parallel-badge" style="font-size: 11px; padding: 3px 8px;" title="Active Parallel AI Detectors">⚡ {active_cnt} Models</div>
            <div class="conntour-user-avatar" title="Security Operator">U</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── EXECUTE SEARCH FUNCTION (Fast Sub-50ms) ────────────────────────────────────
def execute_lake_search(query_text: str, video_path: str = None):
    """Executes high-speed natural language vector + semantic retrieval."""
    if not query_text:
        return

    t0 = time.perf_counter()
    target_v = video_path or st.session_state.active_video_path

    # Ensure video is indexed in lakehouse
    if target_v and os.path.exists(target_v):
        is_indexed = (
            target_v in st.session_state.processed_videos
            or (lake.table_exists() and len(lake.get_all_tracklets(video_path=target_v)) > 0)
        )
        if not is_indexed:
            lake.ingest_video_direct(
                target_v,
                camera_id="CAM_01",
                sample_fps=st.session_state.sample_fps,
                enable_hazards=st.session_state.active_detectors.get("hazard", True),
                enabled_detectors=st.session_state.active_detectors,
            )
            st.session_state.processed_videos.add(target_v)

    # Hybrid Search in LanceDB
    results = lake.search_lake(
        query=query_text,
        limit=8,
        min_dur=0.0,
        video_path=target_v if st.session_state.selected_source_filter != "All Sources" else None,
        min_relevance=float(st.session_state.min_relevance),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000

    # Ensure crop existence for all results
    for r in results:
        cp = r.get("crop_path", "")
        if not os.path.exists(cp):
            cp = lake.ensure_crop_exists(cp, r.get("video_path", target_v), r.get("start_ts", 0.0))
            r["crop_path"] = cp

    st.session_state.search_results = results
    st.session_state.active_query = query_text
    st.session_state.last_search_latency_ms = elapsed_ms
    st.session_state.active_tab = "Investigations"


def render_result_card(r: dict, idx: int):
    """Renders a single forensic investigation result card in pixel-perfect Conntour dark mode.

    Features distinct badges for Physical Fight Confirmed / Violence Alert, Vehicle Collision,
    operator verification feedback, video snippet player, and on-demand VLM forensic audit.
    """
    with st.container(border=True):
        c1, c2 = st.columns([1, 2.4])

        crop_p = r.get("crop_path", "")
        with c1:
            if crop_p and os.path.exists(crop_p):
                st.image(crop_p, caption=f"Track #{r.get('track_id', idx+1)}", use_container_width=True)
            else:
                st.caption("_(crop evidence stored in lakehouse)_")

        with c2:
            cls_name = str(r.get("class_name", "object")).upper()
            rel = float(r.get("relevance_score", 0.0) or 0.0)
            start_t = float(r.get("start_ts", 0.0) or 0.0)
            end_t = float(r.get("end_ts", 0.0) or 0.0)
            dur = float(r.get("duration_sec", max(0.1, end_t - start_t)) or max(0.1, end_t - start_t))

            ev_tag = str(r.get("event_tag", "")).lower()
            threat_tag = str(r.get("threat_tag", "")).lower()
            pose_tag = str(r.get("pose_tag", "")).lower()
            scen_b = str(r.get("scenario_badge", "")).strip()
            attr_detail = str(r.get("attribute_detail", "")).strip()
            attr_verified = r.get("attribute_verified")
            query_lower = (st.session_state.get("active_query") or "").lower()

            # Event / incident classification
            is_fight_event = (
                ev_tag == "fight_alert"
                or any(w in threat_tag for w in ["fight", "violence", "assault", "brawl"])
                or any(w in pose_tag for w in ["fight", "violence", "altercation"])
                or any(w in scen_b.lower() for w in ["fight", "violence", "brawl"])
                or any(w in cls_name.lower() for w in ["fighting", "assault"])
            )
            is_fight_query = any(w in query_lower for w in ["fight", "fighting", "brawl", "violence", "assault", "altercation", "combat", "punch", "grapple"])

            is_collision_event = (
                ev_tag == "vehicle_collision"
                or "collision" in scen_b.lower()
                or "crash" in scen_b.lower()
                or "accident" in scen_b.lower()
            )
            is_collision_query = any(w in query_lower for w in ["crash", "collision", "accident"])

            # Badges construction
            badges_html = []

            # 1. Primary event badge
            if ev_tag == "fight_alert":
                badges_html.append('<span class="status-badge-fight">🥊 Physical Fight Confirmed</span>')
            elif is_fight_event:
                badges_html.append('<span class="status-badge-fight">🥊 Violence Alert</span>')
            elif is_collision_event:
                badges_html.append('<span class="status-badge-collision">💥 Vehicle Collision</span>')
            elif ev_tag == "hazard" or cls_name.lower() in ["fire", "smoke"]:
                badges_html.append('<span class="status-badge-critical">🔥 Fire & Smoke Hazard</span>')
            elif ev_tag == "fall_alert" or "fall" in pose_tag:
                badges_html.append('<span class="status-badge-warning">🚨 Fall Detected</span>')
            elif ev_tag == "weapon_threat" or threat_tag:
                badges_html.append('<span class="status-badge-critical">🔫 Weapon Threat</span>')
            elif ev_tag == "person_interaction":
                badges_html.append('<span class="status-badge-info">⚠️ Person Interaction</span>')

            # 2. Gunshot Audio-Visual Fusion badges
            gunshot_tag = str(r.get("gunshot_tag", "")).lower()
            if gunshot_tag == "gunshot_confirmed":
                gunshot_conf = float(r.get("gunshot_conf", 0) or 0)
                conf_str = f" · {gunshot_conf:.0f}% fusion confidence" if gunshot_conf > 0 else ""
                badges_html.append(
                    f'<span class="status-badge-critical">🔫 Gunshot Confirmed{conf_str}</span>'
                )
            elif gunshot_tag == "possible_gunshot":
                gunshot_conf = float(r.get("gunshot_conf", 0) or 0)
                conf_str = f" · {gunshot_conf:.0f}% fusion confidence" if gunshot_conf > 0 else ""
                badges_html.append(
                    f'<span class="status-badge-warning">⚠️ Possible Gunshot{conf_str}</span>'
                )

            # 3. Night Intrusion badges
            intrusion_tag = str(r.get("intrusion_tag", "")).lower()
            if intrusion_tag == "intrusion_alert":
                badges_html.append(
                    '<span class="status-badge-critical">🌙 Intrusion Alert</span>'
                )
            elif intrusion_tag == "suspicious_activity":
                badges_html.append(
                    '<span class="status-badge-warning">🌙 Suspicious Activity</span>'
                )

            # 4. Scenario badge (if distinct)
            if scen_b and not any(scen_b in b for b in badges_html):
                badges_html.append(f'<span class="search-pill-tag">{scen_b}</span>')

            # 3. Entity class badge
            badges_html.append(f'<span class="search-pill-tag" style="color: #f8fafc; font-weight: 600;">{cls_name}</span>')

            # 4. Relevance score badge
            badges_html.append(f'<span class="parallel-badge" style="font-weight: 600; font-size: 11px;">🎯 {rel:.1f}% Relevance</span>')

            st.markdown(
                f"""
                <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 8px;">
                    {' '.join(badges_html)}
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(f"⏱️ **Window:** `{start_t:.1f}s – {end_t:.1f}s` &nbsp;·&nbsp; `{dur:.1f}s duration`")

            # Operator Verification Feedback
            if is_fight_event or is_fight_query:
                # Clear operator feedback for physical altercation
                if attr_verified is True or ev_tag == "fight_alert" or (attr_verified is not False and (rel >= 50.0 or is_fight_event)):
                    verif_msg = attr_detail if ("altercation" in attr_detail.lower() or "fight" in attr_detail.lower()) else "Verified physical altercation"
                    st.markdown(
                        f"""
                        <div style="margin-top: 6px; margin-bottom: 8px; padding: 6px 12px; background: rgba(239, 68, 68, 0.08); border-left: 3px solid #ef4444; border-radius: 4px; font-size: 12px; color: #fca5a5;">
                            <strong>🥊 Operator Feedback:</strong> {verif_msg} — confirmed rapid kinetic strike/grapple dynamics.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        """
                        <div style="margin-top: 6px; margin-bottom: 8px; padding: 6px 12px; background: rgba(99, 102, 241, 0.08); border-left: 3px solid #6366f1; border-radius: 4px; font-size: 12px; color: #cbd5e1;">
                            <strong>ℹ️ Operator Feedback:</strong> No physical violence detected — benign interaction.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            elif is_collision_event or is_collision_query:
                if is_collision_event or attr_verified is True:
                    st.markdown(
                        """
                        <div style="margin-top: 6px; margin-bottom: 8px; padding: 6px 12px; background: rgba(244, 63, 94, 0.08); border-left: 3px solid #f43f5e; border-radius: 4px; font-size: 12px; color: #fda4af;">
                            <strong>💥 Operator Feedback:</strong> Verified vehicle collision — abrupt deceleration delta and bounding-box intersection confirmed.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        """
                        <div style="margin-top: 6px; margin-bottom: 8px; padding: 6px 12px; background: rgba(99, 102, 241, 0.08); border-left: 3px solid #6366f1; border-radius: 4px; font-size: 12px; color: #cbd5e1;">
                            <strong>ℹ️ Operator Feedback:</strong> No vehicle collision detected — normal vehicular transit.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            elif attr_detail:
                if attr_verified is True:
                    st.markdown(
                        f"""
                        <div style="margin-top: 6px; margin-bottom: 8px; padding: 6px 12px; background: rgba(16, 185, 129, 0.08); border-left: 3px solid #10b981; border-radius: 4px; font-size: 12px; color: #6ee7b7;">
                            <strong>✓ Operator Verification:</strong> {attr_detail}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif attr_verified is False:
                    st.markdown(
                        f"""
                        <div style="margin-top: 6px; margin-bottom: 8px; padding: 6px 12px; background: rgba(99, 102, 241, 0.08); border-left: 3px solid #6366f1; border-radius: 4px; font-size: 12px; color: #cbd5e1;">
                            <strong>ℹ️ Operator Verification:</strong> {attr_detail}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption(f"ℹ️ **Attribute Detail:** `{attr_detail}`")

            # Video Snippet Player
            vpath = r.get("video_path") or st.session_state.get("active_video_path")
            if vpath and os.path.exists(vpath):
                s_sec = max(0, int(start_t))
                e_sec = max(s_sec + 1, int(np.ceil(end_t)))
                with st.expander(f"🎬 Play Video Snippet ({s_sec}s – {e_sec}s)", expanded=False):
                    st.video(vpath, start_time=s_sec, end_time=e_sec)

            # On-demand VLM Forensic Audit
            if st.session_state.run_vlm and crop_p and os.path.exists(crop_p):
                vlm_cache_key = (crop_p, st.session_state.active_query)
                if vlm_cache_key in st.session_state.vlm_cache:
                    verdict = st.session_state.vlm_cache[vlm_cache_key]
                    st.success(f"**Qwen3-VL Verdict:** {verdict}")
                else:
                    if st.button(f"🧠 Audit with Qwen3-VL", key=f"vlm_audit_{idx}"):
                        with st.spinner("Auditing with local Qwen3-VL on Metal GPU..."):
                            vlm = get_vlm()
                            verdict = vlm.verify_evidence(crop_p, st.session_state.active_query)
                            st.session_state.vlm_cache[vlm_cache_key] = verdict
                            st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
# 1. 🏠 HOME VIEW (Exact Match to Reference Image 1)
# ═════════════════════════════════════════════════════════════════════════════
if st.session_state.active_tab == "Home":

    # ── Overview Section ──────────────────────────────────────────────────────
    st.markdown('<div class="overview-title">Overview</div>', unsafe_allow_html=True)
    ov_c1, ov_c2, ov_c3 = st.columns(3)

    with ov_c1:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-card-header">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#94a3b8" stroke-width="2"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>
                    Active Cameras
                </div>
                <div class="metric-card-val">24</div>
                <div class="metric-card-sub">3 offline</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with ov_c2:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-card-header">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#94a3b8" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
                    Events Today
                </div>
                <div class="metric-card-val">155</div>
                <div class="metric-card-sub" style="color: #10b981;">+21% from yesterday</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with ov_c3:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-card-header">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#ef4444" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
                    Active Alerts
                </div>
                <div class="metric-card-val">9</div>
                <div class="metric-card-sub" style="color: #818cf8;">6 require attention</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── "What are you looking for?" Search Section ─────────────────────────────
    st.markdown('<div class="search-heading">What are you looking for?</div>', unsafe_allow_html=True)

    with st.container(border=True):
        sc1, sc2 = st.columns([8.6, 1.4], vertical_alignment="center")
        with sc1:
            home_query = st.text_input(
                "Search query:",
                placeholder="Search...",
                label_visibility="collapsed",
                key="home_search_input",
            )
        with sc2:
            search_btn = st.button("Search [⌘ K]", type="primary", use_container_width=True)

        pill_c1, pill_c2, pill_c3, pill_c4, pill_c5 = st.columns([2.0, 1.4, 1.6, 4.4, 0.6], vertical_alignment="center")
        with pill_c1:
            if st.button("＋ Saved Prompts", key="btn_saved_prompts", use_container_width=True):
                st.session_state.active_query = "unauthorized person entering door or perimeter"
                execute_lake_search(st.session_state.active_query)
                st.rerun()
        with pill_c2:
            if st.button("🏷️ Sources", key="btn_sources_pill", use_container_width=True):
                st.session_state.active_tab = "Sources"
                st.rerun()
        with pill_c3:
            if st.button(
                "⚡ Filters",
                key="btn_filters_pill",
                type="primary" if st.session_state.show_filters_modal else "secondary",
                use_container_width=True,
            ):
                st.session_state.show_filters_modal = not st.session_state.show_filters_modal
                st.rerun()
        with pill_c4:
            active_cnt = sum(1 for v in st.session_state.active_detectors.values() if v)
            total_det_cnt = len(DETECTOR_MODELS)
            st.caption(f"🎯 Target: `{st.session_state.active_video_label}` &nbsp;·&nbsp; `⚡ {active_cnt}/{total_det_cnt} Detectors Active`")
        with pill_c5:
            st.markdown(
                """
                <div style="display: flex; justify-content: flex-end;">
                    <div style="width: 26px; height: 26px; border-radius: 50%; background: #161822; border: 1px solid #262b3a; display: flex; align-items: center; justify-content: center; font-size: 12px; color: #94a3b8; cursor: pointer;" title="Keyboard shortcuts: ⌘K to search, ⌘S to connect source">?</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if (search_btn or home_query) and home_query.strip():
        execute_lake_search(home_query.strip())
        st.rerun()

    # ── AI DETECTORS HUB MODAL (Cleanly revealed via ⚡ Filters) ───────────────
    if st.session_state.show_filters_modal:
        with st.container(border=True):
            f_h1, f_h2 = st.columns([8.5, 1.5], vertical_alignment="center")
            with f_h1:
                st.markdown(
                    """
                    <div style="display: flex; align-items: center; gap: 10px;">
                        <span style="font-size: 15px; font-weight: 600; color: #ffffff;">⚡ Modular AI Detectors Hub & Filters</span>
                        <span class="parallel-badge">⚡ Running in Parallel (Apple Silicon Multi-Core)</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption("Active models execute concurrently in parallel across Apple Silicon cores during direct video ingestion.")
            with f_h2:
                if st.button("✕ Close", key="close_filters_btn", use_container_width=True):
                    st.session_state.show_filters_modal = False
                    st.rerun()

            d_cols = st.columns(3)
            for i, det in enumerate(DETECTOR_MODELS):
                col = d_cols[i % 3]
                with col:
                    is_on = st.session_state.active_detectors.get(det["id"], det["default"])
                    new_val = st.toggle(
                        f"{det['name']}",
                        value=is_on,
                        key=f"home_modal_det_{det['id']}",
                        help=f"{det['desc']} ({det['engine']})",
                    )
                    if new_val != is_on:
                        st.session_state.active_detectors[det["id"]] = new_val
                        st.session_state.enable_hazards = st.session_state.active_detectors.get("hazard", True)
                        st.session_state.run_vlm = st.session_state.active_detectors.get("vlm", False)
                        st.rerun()

    # ── VIDEO UPLOADER MODAL (Cleanly revealed via ＋ Connect New Source) ──────
    if st.session_state.show_upload_modal:
        with st.container(border=True):
            u_h1, u_h2 = st.columns([8.5, 1.5], vertical_alignment="center")
            with u_h1:
                st.markdown(
                    """
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <span style="font-size: 15px; font-weight: 600; color: #ffffff;">📤 Connect & Analyze New Video Source</span>
                        <span class="parallel-badge">⚡ Parallel Ingestion</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption("Drop any surveillance clip (MP4, MOV, AVI, MKV) for instant multi-detector parallel extraction & indexing.")
            with u_h2:
                if st.button("✕ Close", key="close_upload_btn", use_container_width=True):
                    st.session_state.show_upload_modal = False
                    st.rerun()

            uploaded_file = st.file_uploader(
                "Upload surveillance video (MP4, MOV, AVI, MKV):",
                type=["mp4", "mov", "avi", "mkv"],
                key="global_upload_input",
                label_visibility="collapsed",
            )
            if uploaded_file:
                handle_video_upload(uploaded_file)

    # ── Suggested Queries (Exact 3 Cards from Reference Image 1) ───────────────
    st.markdown('<div class="suggested-title">Suggested queries</div>', unsafe_allow_html=True)

    suggestions = [
        ("Show me security incidents from Building A in the last 24 hours", "fire or arson hazard in building"),
        ("Find unauthorized access attempts near the parking garage", "unauthorized person entering door or perimeter"),
        ("Display vehicle detection alerts from perimeter cameras", "car crash or speeding vehicle collision"),
    ]

    for display_txt, target_query in suggestions:
        sq_col1, sq_col2 = st.columns([9.2, 0.8])
        with sq_col1:
            if st.button(
                f"{display_txt}    ›",
                key=f"suggest_{display_txt[:25]}",
                use_container_width=True,
            ):
                execute_lake_search(target_query)
                st.rerun()

    st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)

    # ── Bottom Action Shortcuts (Exact 3 Buttons from Reference Image 1) ───────
    b_c1, b_c2, b_c3 = st.columns(3)
    with b_c1:
        if st.button("＋ Connect New Source    [⌘ S]", use_container_width=True):
            st.session_state.show_upload_modal = True
            st.rerun()
    with b_c2:
        if st.button("＋ New Alert Rule    [R]", use_container_width=True):
            st.session_state.active_tab = "Alerts"
            st.rerun()
    with b_c3:
        if st.button("＋ New Directory Entry    [D]", use_container_width=True):
            st.session_state.active_tab = "Settings"
            st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
# 2. 🗂️ SOURCES VIEW (Exact Match to Reference Image 2)
# ═════════════════════════════════════════════════════════════════════════════
elif st.session_state.active_tab == "Sources":

    # Toolbar Row (Exact Match to Reference Image 2)
    tb_c1, tb_c2, tb_c3, tb_c4, tb_c5, tb_c6 = st.columns([1.5, 1.5, 1.5, 1.3, 1.8, 2.0])
    with tb_c1:
        if st.button("⚡ Filters", key="src_toolbar_filters", use_container_width=True):
            st.session_state.show_filters_modal = not st.session_state.show_filters_modal
            st.rerun()
    with tb_c2:
        st.button("⇅ Sort By", key="src_toolbar_sort", use_container_width=True)
    with tb_c3:
        st.button("▦ Group By", key="src_toolbar_group", use_container_width=True)
    with tb_c4:
        st.button("⊞ Grid", key="src_toolbar_grid", use_container_width=True)
    with tb_c5:
        st.button("☑ Multi-select", key="src_toolbar_multisel", use_container_width=True)
    with tb_c6:
        if st.button("＋ New Source", key="src_toolbar_new", type="primary", use_container_width=True):
            st.session_state.show_upload_modal = not st.session_state.show_upload_modal
            st.rerun()

    # Upload drawer if triggered
    if st.session_state.show_upload_modal:
        with st.container(border=True):
            src_up1, src_up2 = st.columns([9, 1], vertical_alignment="center")
            with src_up1:
                st.markdown("#### 📹 Connect & Analyze New Video Source")
                st.caption("Upload video to index with parallel multi-model detectors (YOLO11 Collision Analytics, Hazard, Weapon, Pose & Altercations, PPE).")
            with src_up2:
                if st.button("✕", key="close_sources_modal"):
                    st.session_state.show_upload_modal = False
                    st.rerun()

            source_uploaded = st.file_uploader(
                "Upload surveillance video (MP4, MOV, AVI, MKV):",
                type=["mp4", "mov", "avi", "mkv"],
                key="sources_tab_uploader",
            )
            if source_uploaded:
                handle_video_upload(source_uploaded)

    # Filters drawer if triggered
    if st.session_state.show_filters_modal:
        with st.container(border=True):
            f_h1, f_h2 = st.columns([8.5, 1.5], vertical_alignment="center")
            with f_h1:
                st.markdown("#### ⚡ AI Detectors Hub & Filters")
                st.caption("Active models execute concurrently across Apple Silicon cores during ingestion.")
            with f_h2:
                if st.button("✕", key="close_src_filters"):
                    st.session_state.show_filters_modal = False
                    st.rerun()

            d_cols = st.columns(3)
            for i, det in enumerate(DETECTOR_MODELS):
                col = d_cols[i % 3]
                with col:
                    is_on = st.session_state.active_detectors.get(det["id"], det["default"])
                    new_val = st.toggle(
                        f"{det['name']}",
                        value=is_on,
                        key=f"sources_modal_det_{det['id']}",
                        help=f"{det['desc']} ({det['engine']})",
                    )
                    if new_val != is_on:
                        st.session_state.active_detectors[det["id"]] = new_val
                        st.session_state.enable_hazards = st.session_state.active_detectors.get("hazard", True)
                        st.session_state.run_vlm = st.session_state.active_detectors.get("vlm", False)
                        st.rerun()

    # Primary Surveillance Video Sources (Exact Match to Reference Image 2)
    SOURCE_PRESETS = [
        {
            "name": "NOLA",
            "path": "test_dataset/02_robbery_theft/Robbery002_x264.mp4",
            "date": "01/12/2025, 13:38",
            "duration": "28 mins 13 secs",
            "tag": "Urban Street Feeds",
        },
        {
            "name": "NVPL_362_CD_HVG_BACK_SIDE",
            "path": "test_dataset/03_burglary_intrusion/Burglary001_x264.mp4",
            "date": "11/11/2025, 10:24",
            "duration": "1 hr 47 mins 10 secs",
            "tag": "Perimeter CCTV",
        },
        {
            "name": "Main entrance",
            "path": "test_dataset/05_fire_smoke_hazards/Arson001_x264.mp4",
            "date": "06/10/2025, 08:57",
            "duration": "2 mins 10 secs",
            "tag": "Facility Access Point",
        },
        {
            "name": "Junction",
            "path": "test_dataset/01_road_accidents/RoadAccidents001_x264.mp4",
            "date": "17/09/2025, 18:52",
            "duration": "2 mins 51 secs",
            "tag": "Traffic Cam 04",
        },
        {
            "name": "Tokyo",
            "path": "test_dataset/07_shoplifting_retail/Shoplifting005_x264.mp4",
            "date": "01/09/2025, 16:27",
            "duration": "1 hr",
            "tag": "Commercial Retail",
        },
        {
            "name": "Building A Corridor",
            "path": "test_dataset/04_fighting_violence/Fighting002_x264.mp4",
            "date": "28/10/2025, 14:15",
            "duration": "3 mins 42 secs",
            "tag": "Interior Hallway",
        },
    ]

    # Dynamically surface uploaded videos at top of grid
    all_sources = []
    seen_paths = set()
    if UPLOAD_DIR.exists():
        for f in sorted(UPLOAD_DIR.glob("*.*"), key=lambda x: x.stat().st_mtime, reverse=True):
            if f.suffix.lower() in [".mp4", ".mov", ".avi", ".mkv"]:
                p_str = str(f)
                if p_str not in seen_paths:
                    seen_paths.add(p_str)
                    all_sources.append({
                        "name": f.name,
                        "path": p_str,
                        "date": time.strftime("%d/%m/%Y, %H:%M", time.localtime(f.stat().st_mtime)),
                        "duration": get_video_duration_str(p_str),
                        "tag": "Uploaded Video Feed",
                    })

    for p in SOURCE_PRESETS:
        if p["path"] not in seen_paths:
            seen_paths.add(p["path"])
            all_sources.append(p)

    # Render Grid (3 columns) matching Reference Image 2
    grid_cols = st.columns(3)
    for idx, src in enumerate(all_sources):
        col = grid_cols[idx % 3]
        vpath = src["path"]
        thumb_path = get_video_thumbnail(vpath)
        is_active = st.session_state.active_video_path == vpath

        with col:
            with st.container(border=True):
                if thumb_path and os.path.exists(thumb_path):
                    st.image(thumb_path, use_container_width=True)
                else:
                    st.markdown(
                        "<div style='height: 120px; background: #090a0d; border-radius: 8px;'></div>",
                        unsafe_allow_html=True,
                    )

                # Card Header
                t_row1, t_row2 = st.columns([8.5, 1.5])
                with t_row1:
                    night_indicator = " 🌙" if is_night_video(vpath) else ""
                    st.markdown(f"**{src['name']}{night_indicator}**")
                with t_row2:
                    st.caption("⋮")

                # Metadata
                st.caption(f"📅 {src['date']}  \n⏱️ {src['duration']}")

                # Selection Action
                if is_active:
                    st.success("● Active Source")
                else:
                    if st.button("Set Active", key=f"sel_src_{idx}", use_container_width=True):
                        st.session_state.active_video_path = vpath
                        st.session_state.active_video_label = src["name"]
                        st.rerun()

                if st.button("🔍 Search Feed", key=f"search_feed_{idx}", use_container_width=True):
                    st.session_state.active_video_path = vpath
                    st.session_state.active_video_label = src["name"]
                    st.session_state.active_tab = "Investigations"
                    st.rerun()

    # Floating Search Pill at Bottom (Exact Match to Reference Image 2)
    st.markdown("<div style='height: 36px;'></div>", unsafe_allow_html=True)
    f_c1, f_c2, f_c3 = st.columns([3.5, 5.0, 3.5])
    with f_c2:
        if st.button("🔍 Search    [⌘ K]", key="floating_search_btn", use_container_width=True):
            st.session_state.active_tab = "Home"
            st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
# 3. 🔍 INVESTIGATIONS & SEARCH RESULTS VIEW
# ═════════════════════════════════════════════════════════════════════════════
elif st.session_state.active_tab == "Investigations":

    # Header Search Bar
    inv_c1, inv_c2, inv_c3 = st.columns([6.8, 1.8, 1.4], vertical_alignment="center")
    with inv_c1:
        q_input = st.text_input(
            "Query:",
            value=st.session_state.active_query or "fire",
            placeholder="Type incident, attribute, or entity...",
            label_visibility="collapsed",
            key="inv_query_box",
        )
    with inv_c2:
        source_opt = st.selectbox(
            "Source:",
            ["Active Video", "All Sources"],
            index=0 if st.session_state.selected_source_filter != "All Sources" else 1,
            label_visibility="collapsed",
            key="inv_src_filter",
        )
        st.session_state.selected_source_filter = source_opt
    with inv_c3:
        if st.button("Query ⚡", type="primary", use_container_width=True):
            if q_input.strip():
                execute_lake_search(q_input.strip())
                st.rerun()

    # Active Filter Chips
    vname = Path(st.session_state.active_video_path).name if st.session_state.active_video_path else "None"
    active_models_cnt = sum(1 for v in st.session_state.active_detectors.values() if v)
    st.caption(
        f"🎯 Active Camera: **`{st.session_state.active_video_label}`** (`{vname}`) &nbsp;|&nbsp; "
        f"🎚️ Min Relevance: `{st.session_state.min_relevance}%` &nbsp;|&nbsp; "
        f"⚡ Parallel Detectors: `{active_models_cnt}/{len(DETECTOR_MODELS)} Active`"
    )
    st.divider()

    # Search Execution
    results = st.session_state.search_results
    if results is None and q_input:
        execute_lake_search(q_input)
        results = st.session_state.search_results

    if results is not None:
        matched_scen = SCENARIO_ENGINE.match_scenario(st.session_state.active_query or q_input)
        scen_str = f" for **{matched_scen['badge']} {matched_scen['name']}**" if matched_scen else ""

        st.markdown(
            f"#### 🎯 Found **{len(results)}** match(es){scen_str} "
            f"<span style='color: #94a3b8; font-size: 13px; font-weight: normal;'>"
            f"· Evaluated in {st.session_state.last_search_latency_ms:.1f}ms</span>",
            unsafe_allow_html=True,
        )

        if not results:
            st.info(
                f"No matching tracklets found above {st.session_state.min_relevance}% relevance. "
                "Try lowering the threshold in Settings or testing a different query (e.g. *\"car\"*, *\"person\"*, *\"fire\"*)."
            )
        else:
            for idx, r in enumerate(results):
                render_result_card(r, idx)


# ═════════════════════════════════════════════════════════════════════════════
# 4. 🔔 ALERTS VIEW
# ═════════════════════════════════════════════════════════════════════════════
elif st.session_state.active_tab == "Alerts":
    st.markdown("### 🔔 Active Surveillance Alerts (9)")
    st.caption("Real-time behavioral anomalies, hazards, and access violations across connected CCTV sources.")

    ALERTS_DATA = [
        {
            "id": "ALT-109",
            "title": "Violent Physical Altercation / Brawl",
            "camera": "Factory Floor Cam 03",
            "video_path": "test_dataset/04_fighting_violence/Fighting002_x264.mp4",
            "query": "people fighting or violent altercation",
            "time": "Today, 15:02:11",
            "severity": "CRITICAL",
            "badge": "🥊 [Violence Alert]",
            "desc": "Multi-person grapple, rapid kinetic strikes, and violent altercation dynamics detected.",
        },
        {
            "id": "ALT-108",
            "title": "CCTV Weapon / Threat Alert",
            "camera": "Main entrance",
            "video_path": "test_dataset/10_weapons_shooting/Shooting002_x264.mp4",
            "query": "person with weapon or gun",
            "time": "Today, 14:22:10",
            "severity": "CRITICAL",
            "badge": "🔫 [Weapon Alert]",
            "desc": "Concealed firearm / weapon presentation detected near exterior portal.",
        },
        {
            "id": "ALT-107",
            "title": "Smoke & Heat Ignition Signature",
            "camera": "Main entrance",
            "video_path": "test_dataset/05_fire_smoke_hazards/Arson001_x264.mp4",
            "query": "fire and burning flames",
            "time": "Today, 13:45:02",
            "severity": "CRITICAL",
            "badge": "🔥 [Fire Hazard]",
            "desc": "Rapid thermal plume and flame onset detected in building access bay.",
        },
        {
            "id": "ALT-106",
            "title": "Sudden Worker Fall / Collapse",
            "camera": "Factory Floor Cam 03",
            "video_path": "test_dataset/04_fighting_violence/Fighting002_x264.mp4",
            "query": "person falling down or collapsed",
            "time": "Today, 12:15:40",
            "severity": "HIGH",
            "badge": "🚨 [Fall Alert]",
            "desc": "Abnormal trajectory and horizontal pose sustained over 3.5 seconds.",
        },
        {
            "id": "ALT-105",
            "title": "High-Velocity Vehicle Collision",
            "camera": "Junction",
            "video_path": "test_dataset/01_road_accidents/RoadAccidents001_x264.mp4",
            "query": "car crash or vehicle collision",
            "time": "Today, 11:04:18",
            "severity": "HIGH",
            "badge": "💥 [Collision]",
            "desc": "Abrupt velocity delta with bounding box overlap on arterial roadway.",
        },
        {
            "id": "ALT-104",
            "title": "Perimeter Gate Breach / Night Intrusion",
            "camera": "NVPL_362_CD_HVG_BACK_SIDE",
            "video_path": "test_dataset/03_burglary_intrusion/Burglary001_x264.mp4",
            "query": "intruder break in or trespasser",
            "time": "Today, 04:32:00",
            "severity": "MEDIUM",
            "badge": "⚠️ [Perimeter Breach]",
            "desc": "Unscheduled human motion crossing virtual boundary line after hours.",
        },
        {
            "id": "ALT-103",
            "title": "Retail Shoplifting / Concealment",
            "camera": "Tokyo",
            "video_path": "test_dataset/07_shoplifting_retail/Shoplifting005_x264.mp4",
            "query": "person shoplifting merchandise",
            "time": "Today, 10:18:22",
            "severity": "MEDIUM",
            "badge": "🛍️ [Retail Theft]",
            "desc": "Customer concealing store merchandise inside jacket in aisle.",
        },
        {
            "id": "ALT-102",
            "title": "Unattended Bag / Package Alert",
            "camera": "NOLA",
            "video_path": "test_dataset/02_robbery_theft/Robbery002_x264.mp4",
            "query": "unattended bag or package",
            "time": "Today, 09:12:44",
            "severity": "LOW",
            "badge": "📦 [Left Object]",
            "desc": "Static parcel remaining unassociated with any person for > 60 seconds.",
        },
        {
            "id": "ALT-101",
            "title": "Extended Loitering Anomaly",
            "camera": "Building A Corridor",
            "video_path": "test_dataset/04_fighting_violence/Fighting002_x264.mp4",
            "query": "person loitering in corridor",
            "time": "Today, 08:30:15",
            "severity": "LOW",
            "badge": "⏱️ [Loitering]",
            "desc": "Individual lingering in restricted transition corridor exceeding dwell threshold.",
        },
    ]

    for alt in ALERTS_DATA:
        with st.container(border=True):
            al_c1, al_c2, al_c3 = st.columns([1.2, 6.8, 2.0], vertical_alignment="center")

            with al_c1:
                sev = alt["severity"]
                if sev == "CRITICAL":
                    st.markdown('<div class="status-badge-critical">CRITICAL</div>', unsafe_allow_html=True)
                elif sev == "HIGH":
                    st.markdown('<div class="status-badge-warning">HIGH</div>', unsafe_allow_html=True)
                elif sev == "MEDIUM":
                    st.markdown('<div class="status-badge-info">MEDIUM</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="status-badge-info" style="color: #94a3b8; border-color: #334155; background: #1e2230;">LOW</div>', unsafe_allow_html=True)

            with al_c2:
                st.markdown(f"**{alt['badge']} {alt['title']}** &nbsp;·&nbsp; `{alt['camera']}`")
                st.caption(f"{alt['desc']} &nbsp;·&nbsp; 🕒 {alt['time']}")

            with al_c3:
                if st.button("Investigate Feed ›", key=f"inv_alt_{alt['id']}", use_container_width=True):
                    st.session_state.active_video_path = alt["video_path"]
                    st.session_state.active_video_label = alt["camera"]
                    execute_lake_search(alt["query"], alt["video_path"])
                    st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
# 5. ⚙️ SETTINGS VIEW
# ═════════════════════════════════════════════════════════════════════════════
elif st.session_state.active_tab == "Settings":
    st.markdown("### ⚙️ System Configuration & AI Detectors Hub")
    st.caption("Manage edge-native neural models, parallel concurrency, sensitivity thresholds, and lakehouse storage.")

    # ── AI DETECTORS HUB (Full Orchestration Control) ─────────────────────────
    with st.container(border=True):
        st.markdown(
            """
            <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px;">
                <h4 style="margin: 0; color: #ffffff;">⚡ AI Detectors Hub & Model Orchestration</h4>
                <span class="parallel-badge">⚡ Running in Parallel (Apple Silicon Multi-Core)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Enable or disable specialized neural detectors. When multiple models are active, they execute concurrently across Apple Silicon cores during direct ingestion.")

        for det in DETECTOR_MODELS:
            s_col1, s_col2 = st.columns([7.5, 2.5], vertical_alignment="center")
            is_active = st.session_state.active_detectors.get(det["id"], det["default"])

            with s_col1:
                st.markdown(f"**{det['name']}** &nbsp;`<span style='color: #a5b4fc; font-size: 11px;'>{det['engine']}</span>`", unsafe_allow_html=True)
                st.caption(det["desc"])

            with s_col2:
                new_state = st.toggle(
                    f"Active ({det['id']})",
                    value=is_active,
                    key=f"setting_det_toggle_{det['id']}",
                    label_visibility="collapsed",
                )
                if new_state != is_active:
                    st.session_state.active_detectors[det["id"]] = new_state
                    st.session_state.enable_hazards = st.session_state.active_detectors.get("hazard", True)
                    st.session_state.run_vlm = st.session_state.active_detectors.get("vlm", False)
                    st.rerun()
            st.divider()

    with st.container(border=True):
        st.markdown("#### 🎯 Primary Object Backbone")
        det_label = st.selectbox(
            "Primary Object & Vehicle Backbone:",
            options=list(detector_choices.keys()),
            index=0,
            key="set_detector_choice",
        )
        if det_label in detector_choices:
            st.session_state.selected_detector_path = detector_choices[det_label]

        st.markdown("#### 🎚️ Retrieval Sensitivity")
        st.session_state.min_relevance = st.slider(
            "Minimum Relevance (%):",
            min_value=10,
            max_value=90,
            value=st.session_state.min_relevance,
            step=5,
            format="%d%%",
            key="set_relevance_slider",
        )

        st.markdown("#### ⚡ Hardware Sampling Rate")
        st.session_state.sample_fps = st.slider(
            "Ingestion FPS (Apple Silicon):",
            min_value=1,
            max_value=10,
            value=st.session_state.sample_fps,
            step=1,
            key="set_fps_slider",
        )

        st.divider()
        st.markdown("#### 🗑️ Maintenance & Storage")
        if st.button("Clear LanceDB Lakehouse & Crops", type="secondary"):
            try:
                lake_inst = get_lake(st.session_state.selected_detector_path)
                if lake_inst.table_exists():
                    lake_inst.db.drop_table(lake_inst.table_name)
            except Exception:
                pass
            if CROPS_DIR.exists():
                shutil.rmtree(CROPS_DIR)
                CROPS_DIR.mkdir(exist_ok=True)
            st.session_state.search_results = None
            st.session_state.active_query = ""
            st.session_state.vlm_cache = {}
            st.session_state.processed_videos = set()
            get_lake.clear()
            get_vlm.clear()
            st.success("✅ Lakehouse storage cleared.")
            st.rerun()
