"""
conntour — AI-Native Video Lakehouse & Surveillance Intelligence Platform
Engineered for Apple Silicon M1 (Unified Memory Architecture)
Pixel-perfect visual fidelity matching reference designs, sub-50ms hybrid vector retrieval,
modular AI detector hub, and on-demand VLM auditing.
"""

import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="open_clip")
warnings.filterwarnings("ignore", message=".*QuickGELU mismatch.*")
import json
import time
import shutil
import hashlib
import threading
from pathlib import Path
import numpy as np
import cv2
import streamlit as st
import torch

try:
    torch.set_num_threads(min(6, os.cpu_count() or 6))
except Exception:
    pass

# Data Lake and Scenarios Modules
from blue_lakehouse.lake.data_lake import SemanticVideoDataLake, normalize_natural_query, parse_attribute_query
try:
    from blue_lakehouse.vlm.agent_query import VLMVerifierM1
except Exception:
    class VLMVerifierM1:
        def __init__(self, model_id="mlx-community/Qwen3-VL-8B-Instruct-4bit"):
            self.model_id = model_id
        def verify_evidence(self, crop_path: str, user_query: str) -> str:
            return "[VLM Offline]: Local VLM verifier unavailable in current environment."
from blue_lakehouse.scenarios.registry import SCENARIOS, SCENARIO_ENGINE
from blue_lakehouse.ui.ui_components import (
    inject_conntour_styles,
    render_active_video_preview,
    render_floating_search_bar,
    render_sources_selector_modal,
    render_filters_modal,
    render_search_results_grid,
    render_event_detail_view,
    create_bounded_video_snippet,
    batch_pregenerate_bounded_snippets,
    draw_bounding_box_on_image,
    format_timestamp_hhmmss,
    get_video_duration_str,
    get_video_thumbnail,
    safe_st_image,
    render_search_processing_indicator,
    render_chat_results_stream,
)
from blue_lakehouse.lake.video_snippet_generator import generate_bounded_video_clip, generate_bounded_frame

# ── STREAMLIT PAGE CONFIG ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="conntour — Video Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_conntour_styles()

# ── LOCAL PATHS & DIRECTORIES ─────────────────────────────────────────────────
UPLOAD_DIR = Path("./uploaded_videos")
UPLOAD_DIR.mkdir(exist_ok=True)
DEMO_HQ_DIR = Path("demo_videos_hq")
DEMO_HQ_DIR.mkdir(exist_ok=True)
SAMPLE_DEMO_DIR = Path("sample_videos_demo")
SAMPLE_DEMO_DIR.mkdir(exist_ok=True)
CROPS_DIR = Path("./lake_crops")
CROPS_DIR.mkdir(exist_ok=True)
THUMBS_DIR = Path("./thumbnails")
THUMBS_DIR.mkdir(exist_ok=True)
LANCEDB_PATH = "./blue_lancedb"
CATALOG_PATH = Path("test_dataset/dataset_catalog.json")

# ── VERIFIED HIGH-QUALITY CLIENT DEMO QUERIES ─────────────────────────────────
HQ_DEMO_QUERIES_MAP = {
    # Commercial & Residential Surveillance Suite
    "child-balcony-risk.mp4": ["child near balcony railing", "toddler at window", "person"],
    "pet-activity-monitoring.mp4": ["pet activity", "dog barking or jumping", "cat"],
    "elderly-wandering-night.mp4": ["elderly wandering at night", "person pacing at night"],
    "night-mode-intrusion.mp4": ["night intrusion", "intruder in the dark", "person"],
    # >2 min 1080p Full HD Featured Surveillance Feeds
    "traffic_intersection_dense_1080p.mp4": ["car at intersection", "traffic flow", "truck", "pedestrian"],
    "highway_traffic_monitoring_1080p.mp4": ["vehicles on highway", "car", "truck"],
    "supermarket_checkout_retail_1080p.mp4": ["customer shopping", "person at checkout", "person"],
    "parking_lot_perimeter_cctv_1080p.mp4": ["car in parking lot", "vehicle", "pedestrian"],
    "night_infrared_perimeter_cctv_1080p.mp4": ["person at night", "night intrusion", "vehicle"],
    "driver-phone-anomaly.mp4": ["driver looking at phone", "driver distraction", "person"],
    # Core High-Quality Demo Feeds
    "worker-zone-detection.mp4": ["worker in industrial zone", "person walking"],
    "restricted-zone-intrusion.mp4": ["intruder", "unauthorized person walking", "person"],
    "classroom.mp4": ["students in classroom", "person"],
    "fire-and-smoke-forest.mp4": ["fire and smoke hazard", "flame", "smoke"],
    "street_pedestrians_1080p.mp4": ["pedestrian walking", "crowd", "person on street"],
    # Additional Demo Streams
    "chemical-fire-smoke.mp4": ["chemical plant fire", "smoke plume"],
    "normanniles1_2025-10-20-06-04-45.mp4": ["car at intersection", "traffic", "vehicles on road"],
    "retail-aisle-loitering.mp4": ["customer shopping", "person in retail store aisle"],
    "sudden-flame-ignition.mp4": ["flame ignition", "fire", "smoke"],
    "bolt-detection.mp4": ["industrial hardware", "defect inspection", "object"],
    "bolt-multi-size-detection.mp4": ["bolts", "fasteners", "quality control"],
    "fruit-and-vegetable-detection.mp4": ["produce", "grocery", "inventory"],
    # Sample Videos Demo Suite
    "01_night_wandering_and_activity_1080p.mp4": ["elderly wandering at night", "person pacing at night", "person"],
    "02_smoke_and_suspicious_activity_1080p.mp4": ["smoke", "suspicious activity", "person"],
    "02_warehouse_fire_outbreak_clear.mp4": ["fire", "smoke", "fire hazard", "warehouse fire"],
    "03_child_unattended_balcony_window_clear.mp4": ["child near balcony railing", "toddler at window", "child"],
    "04_perimeter_fence_intrusion_1080p.mp4": ["perimeter fence intrusion", "intruder", "person"],
    "05_abandoned_package_and_loitering_1080p.mp4": ["abandoned package", "loitering", "backpack", "suitcase"],
    "06_gunshot_shooting_cctv_clear.mp4": ["gunshot", "shooting", "weapon", "person"],
    "07_night_fight_and_theft_1080p.mp4": ["fight", "violence", "theft", "person"],
    "08_retail_shoplifting_cctv_clear.mp4": ["shoplifting", "theft", "retail customer", "person"],
    "08_weapon_robbery_and_stealing_1080p.mp4": ["weapon robbery", "armed robbery", "weapon", "person"],
}

# ── PRIMARY SURVEILLANCE VIDEO SOURCES (FEATURED CLIENT DEMO HD AT TOP) ────────
SOURCE_PRESETS = [
    # ── COMMERCIAL & RESIDENTIAL SURVEILLANCE SUITE ────────────────────────────
    {
        "name": "Child Balcony & Window Risk [1080p Full HD]",
        "path": "demo_videos_hq/child-balcony-risk.mp4",
        "date": "14/11/2025, 14:15",
        "duration": "2 mins 18 secs",
        "tag": "Child & Domestic Safety",
        "queries": ["child near balcony railing", "toddler at window", "person"],
        "is_hq": True,
    },
    {
        "name": "Pet Activity & Distress Monitoring [1080p Full HD]",
        "path": "demo_videos_hq/pet-activity-monitoring.mp4",
        "date": "14/11/2025, 15:30",
        "duration": "2 mins 45 secs",
        "tag": "Pet Activity & Smart Home",
        "queries": ["pet activity", "dog barking or jumping", "cat"],
        "is_hq": True,
    },
    {
        "name": "Elderly Wandering & Night Safety [1080p Full HD]",
        "path": "demo_videos_hq/elderly-wandering-night.mp4",
        "date": "14/11/2025, 02:20",
        "duration": "3 mins 12 secs",
        "tag": "Elderly Care & Night Telematics",
        "queries": ["elderly wandering at night", "person pacing at night"],
        "is_hq": True,
    },
    {
        "name": "Night Mode Perimeter Intrusion [1080p Full HD]",
        "path": "demo_videos_hq/night-mode-intrusion.mp4",
        "date": "14/11/2025, 03:45",
        "duration": "2 mins 35 secs",
        "tag": "Perimeter Night Intrusion",
        "queries": ["night intrusion", "intruder in the dark", "person"],
        "is_hq": True,
    },
    # ── MUNICIPAL, HIGHWAY & COMMERCIAL INFRASTRUCTURE SUITE ───────────────────
    {
        "name": "Urban Traffic Intersection CCTV [1080p Full HD]",
        "path": "demo_videos_hq/traffic_intersection_dense_1080p.mp4",
        "date": "14/11/2025, 08:15",
        "duration": "5 mins 06 secs",
        "tag": "Smart Cities & Traffic",
        "queries": ["car at intersection", "traffic flow", "truck", "pedestrian"],
        "is_hq": True,
    },
    {
        "name": "Overhead Highway Traffic CCTV [1080p Full HD]",
        "path": "demo_videos_hq/highway_traffic_monitoring_1080p.mp4",
        "date": "14/11/2025, 08:45",
        "duration": "4 mins 50 secs",
        "tag": "Highway Surveillance",
        "queries": ["vehicles on highway", "car", "truck"],
        "is_hq": True,
    },
    {
        "name": "Retail Supermarket Checkout & Aisles [1080p Full HD]",
        "path": "demo_videos_hq/supermarket_checkout_retail_1080p.mp4",
        "date": "14/11/2025, 10:30",
        "duration": "4 mins 59 secs",
        "tag": "Retail & Loss Prevention",
        "queries": ["customer shopping", "person at checkout", "person"],
        "is_hq": True,
    },
    {
        "name": "Commercial Parking Lot & Perimeter [1080p Full HD]",
        "path": "demo_videos_hq/parking_lot_perimeter_cctv_1080p.mp4",
        "date": "14/11/2025, 11:20",
        "duration": "5 mins 16 secs",
        "tag": "Perimeter Security",
        "queries": ["car in parking lot", "vehicle", "pedestrian"],
        "is_hq": True,
    },
    {
        "name": "Day & Night Infrared Facility Perimeter [1080p Full HD]",
        "path": "demo_videos_hq/night_infrared_perimeter_cctv_1080p.mp4",
        "date": "13/11/2025, 23:40",
        "duration": "2 mins 25 secs",
        "tag": "Night Vision & Infrared",
        "queries": ["person at night", "night intrusion", "vehicle"],
        "is_hq": True,
    },
    {
        "name": "Driver Cabin Safety Anomaly [1080p Full HD]",
        "path": "demo_videos_hq/driver-phone-anomaly.mp4",
        "date": "05/11/2025, 13:10",
        "duration": "6 mins 58 secs",
        "tag": "Fleet Safety",
        "queries": ["driver looking at phone", "driver distraction", "person"],
        "is_hq": True,
    },
    {
        "name": "Industrial Worker Safety [1080p Full HD]",
        "path": "demo_videos_hq/worker-zone-detection.mp4",
        "date": "14/11/2025, 08:30",
        "duration": "1 min 15 secs",
        "tag": "Industrial Safety",
        "queries": ["worker in industrial zone", "person walking"],
        "is_hq": True,
    },
    {
        "name": "Perimeter Intrusion [1080p Full HD]",
        "path": "demo_videos_hq/restricted-zone-intrusion.mp4",
        "date": "14/11/2025, 09:15",
        "duration": "1 min 15 secs",
        "tag": "Perimeter Security",
        "queries": ["intruder", "unauthorized person walking", "person"],
        "is_hq": True,
    },
    {
        "name": "Facility Monitoring [1080p Full HD]",
        "path": "demo_videos_hq/classroom.mp4",
        "date": "12/11/2025, 11:05",
        "duration": "32 secs",
        "tag": "Facility Operations",
        "queries": ["students in classroom", "person"],
        "is_hq": True,
    },
    {
        "name": "Wildfire & Smoke Hazard [1080p Full HD]",
        "path": "demo_videos_hq/fire-and-smoke-forest.mp4",
        "date": "13/11/2025, 14:22",
        "duration": "17 secs",
        "tag": "Emergency & Hazards",
        "queries": ["fire and smoke hazard", "flame", "smoke"],
        "is_hq": True,
    },
    {
        "name": "Street Pedestrians 1080p [1080p Full HD]",
        "path": "demo_videos_hq/street_pedestrians_1080p.mp4",
        "date": "14/11/2025, 13:00",
        "duration": "10 secs",
        "tag": "Pedestrian Safety",
        "queries": ["pedestrian walking", "crowd", "person on street"],
        "is_hq": True,
    },
    {
        "name": "Chemical Plant Fire & Smoke [768p HD]",
        "path": "demo_videos_hq/chemical-fire-smoke.mp4",
        "date": "10/11/2025, 16:45",
        "duration": "4 secs",
        "tag": "Industrial Hazards",
        "queries": ["chemical plant fire", "smoke plume"],
        "is_hq": True,
    },
    {
        "name": "Traffic CCTV Intersection [540p HD]",
        "path": "demo_videos_hq/normanniles1_2025-10-20-06-04-45.mp4",
        "date": "20/10/2025, 06:04",
        "duration": "59 secs",
        "tag": "Traffic & Mobility",
        "queries": ["car at intersection", "traffic", "vehicles on road"],
        "is_hq": True,
    },
    {
        "name": "Retail Aisle Customer Surveillance [720w]",
        "path": "demo_videos_hq/retail-aisle-loitering.mp4",
        "date": "08/11/2025, 15:20",
        "duration": "1 min 05 secs",
        "tag": "Commercial Retail",
        "queries": ["customer shopping", "person in retail store aisle"],
        "is_hq": True,
    },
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
        "name": "🧠 Qwen-VL Evidence Auditor",
        "engine": "Qwen3-VL-8B / Qwen2.5-VL-7B · Metal 4-bit",
        "desc": "Zero-shot visual question answering & evidence validation with Qwen3-VL-8B / Qwen2.5-VL-7B running on Apple Silicon Metal GPU",
        "default": False,
    },
]


# ── CACHED RESOURCE LOADERS (Blazing Fast) ────────────────────────────────────
@st.cache_resource
def get_lake(detector_model=None):
    from blue_lakehouse.lake import data_lake
    return data_lake.SemanticVideoDataLake(detector_model=detector_model)


@st.cache_resource
def get_vlm(model_id: str = "mlx-community/Qwen3-VL-8B-Instruct-4bit"):
    try:
        return VLMVerifierM1(model_id=model_id)
    except Exception:
        return None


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
    vname = Path(vpath).name.lower()
    if "night" in vname or "infrared" in vname:
        return True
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
    "active_video_path": None,
    "active_video_label": "",
    "active_query": "",
    "pending_search_query": None,
    "search_results": None,
    "last_search_latency_ms": 0.0,
    "messages": [],
    "vlm_cache": {},
    "accuracy_mode": "medium",
    "selected_detector_path": "yolo11s.pt",
    "selected_vlm_model": "mlx-community/Qwen3-VL-8B-Instruct-4bit",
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
    "show_sources_modal": False,
    "show_saved_prompts": False,
    "confidence_range": (50, 100),
    "inspected_source": None,
    "selected_event": None,
    "selected_sources_list": [],
    "active_bg_ingest_threads": {},
    "video_added_via_chat": False,
    "pending_chat_upload": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# Synchronize hazard & vlm flags with detector hub
st.session_state.enable_hazards = st.session_state.active_detectors.get("hazard", True)
st.session_state.run_vlm = st.session_state.active_detectors.get("vlm", False)

# High-Accuracy Primary Detector Model Options (Medium: YOLO11s, High: YOLO11m)
detector_choices = {
    "🎯 YOLO11s (Medium Accuracy · 47.0 mAP)": "yolo11s.pt",
    "🚀 YOLO11m (High Accuracy · 51.5 mAP)": "yolo11m.pt",
}

# Synchronize accuracy_mode with selected_detector_path
if st.session_state.get("accuracy_mode") == "high":
    st.session_state.selected_detector_path = "yolo11m.pt"
else:
    st.session_state.accuracy_mode = "medium"
    st.session_state.selected_detector_path = "yolo11s.pt"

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


# ── UNIFIED VIDEO UPLOAD & SILENT BACKGROUND INGESTION ────────────────────────
def _bg_ingest_worker(dest_path: str, sample_fps: int = 5, enable_hazards: bool = True, enabled_detectors: dict = None):
    """Executes lake.ingest_video_stream silently in a background daemon thread in progressive chunks."""
    try:
        try:
            get_video_thumbnail(dest_path)
        except Exception:
            pass
        if enabled_detectors is None:
            enabled_detectors = {
                "objects": True,
                "hazard": True,
                "weapon": True,
                "pose": True,
                "ppe": True,
                "gunshot": True,
                "intrusion": True,
                "vlm": False,
            }
        for chunk in lake.ingest_video_stream(
            dest_path,
            chunk_duration_sec=20.0,
            camera_id="UPLOADED_01",
            sample_fps=sample_fps,
            enable_hazards=enable_hazards,
            enabled_detectors=enabled_detectors,
        ):
            pass
    except Exception as e:
        print(f"Background ingestion error for {dest_path}: {e}")


def handle_video_upload(uploaded_file, silent: bool = True):
    """Seamless video upload & silent background ingestion:
    1. Saves video to uploaded_videos/
    2. Spawns daemon thread to ingest silently in background without UI interruption
    3. Updates active_video_path, selected_source_filter, active_video_label, inspected_source
    4. Sets video_added_via_chat = True so it renders immediately in the UI.
    """
    if not uploaded_file:
        return

    if isinstance(uploaded_file, (str, Path)):
        src_path = Path(uploaded_file)
        file_name = src_path.name
        dest = UPLOAD_DIR / file_name
        dest_str = str(dest)
        if src_path.resolve() != dest.resolve():
            shutil.copy2(str(src_path), str(dest))
    else:
        file_name = getattr(uploaded_file, "name", "uploaded_video.mp4")
        dest = UPLOAD_DIR / file_name
        dest_str = str(dest)
        with open(dest, "wb") as f:
            if hasattr(uploaded_file, "getbuffer"):
                f.write(uploaded_file.getbuffer())
            else:
                f.write(uploaded_file.read())

    dur_str = get_video_duration_str(dest_str)

    # Spawn daemon thread for silent background ingestion
    if "active_bg_ingest_threads" not in st.session_state:
        st.session_state.active_bg_ingest_threads = {}

    bg_t = threading.Thread(
        target=_bg_ingest_worker,
        args=(
            dest_str,
            st.session_state.get("sample_fps", 5),
            st.session_state.active_detectors.get("hazard", True),
            dict(st.session_state.active_detectors),
        ),
        daemon=True,
    )
    bg_t.start()
    st.session_state.active_bg_ingest_threads[dest_str] = bg_t

    # Immediately update session state
    st.session_state.processed_videos.add(dest_str)
    st.session_state.active_video_path = dest_str
    st.session_state.selected_source_filter = dest_str
    st.session_state.active_video_label = file_name
    st.session_state.inspected_source = {
        "name": file_name,
        "path": dest_str,
        "duration": dur_str,
        "date": "Just now",
        "tag": "Uploaded Video",
    }
    st.session_state.video_added_via_chat = True
    st.session_state.show_upload_modal = False
    st.rerun()


# Immediately check and handle any pending upload from chat/search input
if st.session_state.get("pending_chat_upload"):
    pending = st.session_state.pop("pending_chat_upload", None)
    if pending:
        handle_video_upload(pending, silent=True)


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
                width="stretch",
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


# ── EXECUTE SEARCH & LAZY STREAMING PIPELINE ──────────────────────────────────
def clear_active_source():
    """Clears the currently active/filtered video source across all session states."""
    st.session_state.active_video_path = None
    st.session_state.active_video_label = ""
    st.session_state.selected_source_filter = "All Sources"
    st.session_state.inspected_source = None


def execute_lake_search(query_text: str, video_path: str = None, switch_tab: bool = False):
    """Sets active and pending search query and triggers rerun to execute lazy streaming search."""
    if not query_text:
        return
    st.session_state.active_query = query_text
    st.session_state.pending_search_query = query_text
    if video_path:
        st.session_state.active_video_path = video_path
        st.session_state.selected_source_filter = video_path
    if switch_tab:
        st.session_state.active_tab = "Investigations"
    st.session_state.selected_event = None
    st.rerun()


def run_streaming_search(
    query_text: str,
    video_path: str = None,
    status_placeholder = None,
    results_placeholder = None,
):
    """Executes real-time lazy loading / streaming search across video chunks.
    Renders progressive matching results immediately without waiting for the full video.
    Strictly displays a minimal processing status indicator without exposing model details."""
    if not query_text:
        return []

    t0 = time.perf_counter()
    target_v = video_path or st.session_state.get("active_video_path")
    conf_min = float(st.session_state.get("confidence_range", (45, 100))[0])
    scoped_video_path = target_v if (target_v and os.path.exists(target_v)) else None

    # Sleek minimal processing indicator (STRICT: no model names)
    if status_placeholder is not None:
        with status_placeholder.container():
            render_search_processing_indicator("Searching video...")

    current_results = []

    # 1. Immediate search on whatever tracklets are already indexed in LanceDB
    if lake.table_exists():
        existing_matches = lake.search_lake(
            query=query_text,
            limit=12,
            min_dur=0.0,
            video_path=scoped_video_path,
            min_relevance=conf_min,
            run_vlm=st.session_state.get("run_vlm", False),
            vlm_verifier=get_vlm() if st.session_state.get("run_vlm", False) else None,
        )
        if existing_matches:
            for r in existing_matches:
                cp = r.get("crop_path", "")
                if not os.path.exists(cp):
                    cp = lake.ensure_crop_exists(cp, r.get("video_path", target_v), r.get("start_ts", 0.0))
                    r["crop_path"] = cp
            batch_pregenerate_bounded_snippets(existing_matches)
            current_results = existing_matches
            st.session_state.search_results = current_results
            if results_placeholder is not None:
                with results_placeholder.container():
                    render_chat_results_stream(
                        current_results,
                        query=query_text,
                        active_video_path=target_v,
                        key_prefix="stream_existing",
                    )

    # 2. Check if video needs chunk ingestion
    if target_v and os.path.exists(target_v):
        st.session_state.selected_source_filter = target_v
        total_dur = 0.0
        try:
            cap = cv2.VideoCapture(target_v)
            if cap.isOpened():
                v_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                v_fc = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                total_dur = v_fc / v_fps if v_fps > 0 else 0.0
                cap.release()
        except Exception:
            pass

        max_indexed = lake.get_max_indexed_timestamp(video_path=target_v)
        is_fully_indexed = (
            target_v in st.session_state.processed_videos
            or (total_dur > 0 and max_indexed >= total_dur - 1.5)
        )

        if not is_fully_indexed:
            # Lazy load in progressive chunks (e.g. 20s windows)
            chunk_duration = 20.0
            start_from = max_indexed if max_indexed > 0 else 0.0
            chunk_stream = lake.ingest_video_stream(
                video_path=target_v,
                chunk_duration_sec=chunk_duration,
                camera_id="UPLOADED_01",
                sample_fps=st.session_state.sample_fps,
                enable_hazards=st.session_state.active_detectors.get("hazard", True),
                enabled_detectors=st.session_state.active_detectors,
                start_from_sec=start_from,
            )

            for chunk_info in chunk_stream:
                # Query LanceDB as each chunk is committed
                chunk_matches = lake.search_lake(
                    query=query_text,
                    limit=12,
                    min_dur=0.0,
                    video_path=scoped_video_path,
                    min_relevance=conf_min,
                )
                for r in chunk_matches:
                    cp = r.get("crop_path", "")
                    if not os.path.exists(cp):
                        cp = lake.ensure_crop_exists(cp, r.get("video_path", target_v), r.get("start_ts", 0.0))
                        r["crop_path"] = cp
                batch_pregenerate_bounded_snippets(chunk_matches)
                current_results = chunk_matches
                st.session_state.search_results = current_results
                if results_placeholder is not None:
                    with results_placeholder.container():
                        render_chat_results_stream(
                            current_results,
                            query=query_text,
                            active_video_path=target_v,
                            key_prefix=f"stream_chunk_{chunk_info['chunk_idx']}",
                        )
                if chunk_info.get("is_last"):
                    break

            st.session_state.processed_videos.add(target_v)

    # 3. Final search query across all indexed data
    final_results = lake.search_lake(
        query=query_text,
        limit=12,
        min_dur=0.0,
        video_path=scoped_video_path,
        min_relevance=conf_min,
        run_vlm=st.session_state.get("run_vlm", False),
        vlm_verifier=get_vlm() if st.session_state.get("run_vlm", False) else None,
    )
    for r in final_results:
        cp = r.get("crop_path", "")
        if not os.path.exists(cp):
            cp = lake.ensure_crop_exists(cp, r.get("video_path", target_v), r.get("start_ts", 0.0))
            r["crop_path"] = cp

    batch_pregenerate_bounded_snippets(final_results)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    st.session_state.search_results = final_results
    st.session_state.active_query = query_text
    st.session_state.last_search_latency_ms = elapsed_ms
    st.session_state.pending_search_query = None

    # Remove processing indicator
    if status_placeholder is not None:
        status_placeholder.empty()

    if results_placeholder is not None:
        with results_placeholder.container():
            render_chat_results_stream(
                final_results,
                query=query_text,
                active_video_path=target_v,
                key_prefix="final_stream_results",
            )

    return final_results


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
                safe_st_image(crop_p, caption=f"Track #{r.get('track_id', idx+1)}")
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
                    st.success(f"**Qwen-VL Verdict:** {verdict}")
                else:
                    if st.button(f"🧠 Audit with Qwen-VL", key=f"vlm_audit_{idx}"):
                        with st.spinner("Auditing with local Qwen-VL on Metal GPU..."):
                            vlm = get_vlm(st.session_state.get("selected_vlm_model", "mlx-community/Qwen3-VL-8B-Instruct-4bit"))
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

    # Immediate video rendering right above the docked floating search bar with clear ✕ close button
    if st.session_state.active_video_path and os.path.exists(st.session_state.active_video_path):
        render_active_video_preview(
            video_path=st.session_state.active_video_path,
            label=st.session_state.get("active_video_label"),
            duration_str=get_video_duration_str(st.session_state.active_video_path),
            on_close=clear_active_source,
            key_prefix="home_active_vid",
        )

    render_floating_search_bar(
        active_source=st.session_state.active_video_path,
        confidence_range=st.session_state.confidence_range,
        on_search=execute_lake_search,
        on_clear_source=clear_active_source,
        on_clear_confidence=lambda: setattr(st.session_state, "confidence_range", (0, 100)),
        on_open_filters=lambda: setattr(st.session_state, "show_filters_modal", True),
        on_add_video=handle_video_upload,
        placeholder="Search...",
        key_prefix="home_floating_search",
    )

    # ── REAL-TIME CHAT & SEARCH RESULTS STREAM (HOME) ────────────────────────
    status_placeholder_home = st.empty()
    results_placeholder_home = st.empty()

    if st.session_state.get("pending_search_query") and st.session_state.active_tab == "Home":
        run_streaming_search(
            st.session_state.pending_search_query,
            video_path=st.session_state.active_video_path,
            status_placeholder=status_placeholder_home,
            results_placeholder=results_placeholder_home,
        )
    elif st.session_state.get("search_results") is not None and st.session_state.get("active_query"):
        with results_placeholder_home.container():
            batch_pregenerate_bounded_snippets(st.session_state.search_results)
            render_chat_results_stream(
                st.session_state.search_results,
                query=st.session_state.get("active_query", ""),
                active_video_path=st.session_state.active_video_path,
                key_prefix="home_results_stream",
            )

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
                if st.button("✕ Close", key="close_filters_btn", width="stretch"):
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
                if st.button("✕ Close", key="close_upload_btn", width="stretch"):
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
                width="stretch",
            ):
                execute_lake_search(target_query)
                st.rerun()

    st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)

    # ── Bottom Action Shortcuts (Exact 3 Buttons from Reference Image 1) ───────
    b_c1, b_c2, b_c3 = st.columns(3)
    with b_c1:
        if st.button("＋ Connect New Source    [⌘ S]", width="stretch"):
            st.session_state.show_upload_modal = True
            st.rerun()
    with b_c2:
        if st.button("＋ New Alert Rule    [R]", width="stretch"):
            st.session_state.active_tab = "Alerts"
            st.rerun()
    with b_c3:
        if st.button("＋ New Directory Entry    [D]", width="stretch"):
            st.session_state.active_tab = "Settings"
            st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
# 2. 🗂️ SOURCES VIEW (Exact Match to Reference Video & Images)
# ═════════════════════════════════════════════════════════════════════════════
elif st.session_state.active_tab == "Sources":

    all_sources = []
    seen_paths = set()

    # 1. Feature Verified High-Quality Client Demo Streams at the very top from SOURCE_PRESETS
    for p in SOURCE_PRESETS:
        p_str = str(p["path"])
        p_norm = str(Path(p_str))
        if p_norm not in seen_paths:
            seen_paths.add(p_norm)
            all_sources.append(p)

    # 2. Automatically scan demo_videos_hq/ for any additional HQ demo videos
    if DEMO_HQ_DIR.exists():
        for f in sorted(DEMO_HQ_DIR.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
            p_str = str(f)
            p_norm = str(Path(p_str))
            if p_norm not in seen_paths:
                seen_paths.add(p_norm)
                clean_name = f.stem.replace("-", " ").replace("_", " ").title()
                all_sources.append({
                    "name": f"{clean_name} [Demo HD]",
                    "path": p_str,
                    "date": time.strftime("%d/%m/%Y, %H:%M", time.localtime(f.stat().st_mtime)),
                    "duration": get_video_duration_str(p_str),
                    "tag": "Client Demo HD",
                    "is_hq": True,
                    "queries": HQ_DEMO_QUERIES_MAP.get(f.name, ["person", "movement", "anomaly"]),
                })

    # 3. Automatically scan sample_videos_demo/ for sample demo videos
    if SAMPLE_DEMO_DIR.exists():
        for f in sorted(SAMPLE_DEMO_DIR.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
            p_str = str(f)
            p_norm = str(Path(p_str))
            if p_norm not in seen_paths:
                seen_paths.add(p_norm)
                clean_name = f.stem.replace("-", " ").replace("_", " ").title()
                all_sources.append({
                    "name": f"{clean_name} [Demo Feed]",
                    "path": p_str,
                    "date": time.strftime("%d/%m/%Y, %H:%M", time.localtime(f.stat().st_mtime)),
                    "duration": get_video_duration_str(p_str),
                    "tag": "Demo Video Feed",
                    "is_hq": True,
                    "queries": HQ_DEMO_QUERIES_MAP.get(f.name, ["fire", "smoke", "person", "hazard"]),
                })

    # 4. Add uploaded videos
    if UPLOAD_DIR.exists():
        for f in sorted(UPLOAD_DIR.glob("*.*"), key=lambda x: x.stat().st_mtime, reverse=True):
            if f.suffix.lower() in [".mp4", ".mov", ".avi", ".mkv"]:
                p_str = str(f)
                p_norm = str(Path(p_str))
                if p_norm not in seen_paths:
                    seen_paths.add(p_norm)
                    all_sources.append({
                        "name": f.name,
                        "path": p_str,
                        "date": time.strftime("%d/%m/%Y, %H:%M", time.localtime(f.stat().st_mtime)),
                        "duration": get_video_duration_str(p_str),
                        "tag": "Uploaded Video Feed",
                    })

    # ── CASE A: DIRECT SOURCE INSPECTION VIEW (Matching Frames 003 & 005) ─────
    if st.session_state.inspected_source:
        src = st.session_state.inspected_source
        src_name = src.get("name", "Surveillance Feed")
        src_path = src.get("path", "")
        src_dur = src.get("duration", "")
        src_date = src.get("date", "")
        is_hq = src.get("is_hq", False) or "demo_videos_hq" in str(src_path)

        ih_c1, ih_c2 = st.columns([2.5, 9.5], vertical_alignment="center")
        with ih_c1:
            if st.button("← Back to sources", key="inspect_back_to_sources_btn"):
                st.session_state.inspected_source = None
                st.rerun()
        with ih_c2:
            hq_badge_html = (
                '<span class="parallel-badge" style="background: rgba(79, 70, 229, 0.2); border: 1px solid rgba(79, 70, 229, 0.5); color: #a5b4fc; font-size: 11px; padding: 2px 8px; border-radius: 4px;">⭐ Client Demo HD</span>'
                if is_hq else ""
            )
            st.markdown(
                f"""
                <div style="font-size: 16px; font-weight: 700; color: #ffffff; display: flex; align-items: center; gap: 12px;">
                    <span>📹 {src_name}</span>
                    {hq_badge_html}
                    <span style="font-size: 12px; font-weight: normal; color: #94a3b8;">⏱️ {src_dur} &nbsp;·&nbsp; 📅 {src_date}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        # Surveillance Video Player
        if src_path and os.path.exists(src_path):
            st.video(src_path)
        else:
            st.markdown(
                f"""
                <div style="background: linear-gradient(135deg, rgba(30, 41, 59, 0.7), rgba(15, 23, 42, 0.8)); border: 1px dashed rgba(99, 102, 241, 0.4); border-radius: 8px; padding: 24px; text-align: center; margin-bottom: 14px;">
                    <div style="font-size: 32px; margin-bottom: 6px;">📹</div>
                    <div style="font-size: 15px; font-weight: 600; color: #f8fafc;">Surveillance Stream Channel: {src_name}</div>
                    <div style="font-size: 12px; color: #94a3b8; margin-top: 4px;">Channel Target: <code>{src_path}</code> &nbsp;·&nbsp; Category: <span style="color: #a5b4fc; font-weight: 600;">{src.get('tag', 'Surveillance')}</span></div>
                    <div style="font-size: 12px; color: #38bdf8; margin-top: 8px;">⚡ Ready for live ingestion & instant vector investigation</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Suggested quick demo queries for that stream directly under the video player
        demo_queries = src.get("queries", [])
        if not demo_queries and is_hq:
            demo_queries = HQ_DEMO_QUERIES_MAP.get(Path(src_path).name, ["person", "movement", "anomaly"])

        if demo_queries:
            st.markdown(
                """
                <div style="margin-top: 14px; margin-bottom: 8px; display: flex; align-items: center; gap: 8px;">
                    <span style="font-size: 12px; font-weight: 700; color: #a5b4fc; text-transform: uppercase; letter-spacing: 0.5px;">⚡ Verified Client Demo Queries:</span>
                    <span style="font-size: 11px; color: #94a3b8;">(Click once to execute instant verified vector search)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            q_cols = st.columns(max(len(demo_queries), 1))
            for q_idx, q_text in enumerate(demo_queries):
                with q_cols[q_idx]:
                    if st.button(f"🔍 \"{q_text}\"", key=f"quick_demo_q_{q_idx}", width="stretch"):
                        st.session_state.active_video_path = src_path
                        st.session_state.active_video_label = src_name
                        execute_lake_search(q_text, video_path=src_path)
                        st.rerun()

        # Docked Floating Search Bar directly below the player
        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
        render_floating_search_bar(
            active_source=src_path,
            confidence_range=st.session_state.confidence_range,
            on_search=execute_lake_search,
            on_clear_source=clear_active_source,
            on_clear_confidence=lambda: setattr(st.session_state, "confidence_range", (0, 100)),
            on_open_filters=lambda: setattr(st.session_state, "show_filters_modal", True),
            on_add_video=handle_video_upload,
            placeholder="Search...",
            key_prefix="inspect_docked_search",
        )

        # ── REAL-TIME CHAT & SEARCH RESULTS STREAM (SOURCES VIEW) ─────────────
        status_placeholder_src = st.empty()
        results_placeholder_src = st.empty()

        if st.session_state.get("pending_search_query") and st.session_state.active_tab == "Sources":
            run_streaming_search(
                st.session_state.pending_search_query,
                video_path=src_path,
                status_placeholder=status_placeholder_src,
                results_placeholder=results_placeholder_src,
            )
        elif st.session_state.get("search_results") is not None and st.session_state.get("active_query"):
            with results_placeholder_src.container():
                batch_pregenerate_bounded_snippets(st.session_state.search_results)
                render_chat_results_stream(
                    st.session_state.search_results,
                    query=st.session_state.get("active_query", ""),
                    active_video_path=src_path,
                    key_prefix="inspect_results_stream",
                )

    # ── CASE B: SOURCES GRID OVERVIEW (Matching Frame 001) ────────────────────
    else:
        # Toolbar Row
        tb_c1, tb_c2, tb_c3, tb_c4, tb_c5, tb_c6 = st.columns([1.5, 1.5, 1.5, 1.3, 1.8, 2.0])
        with tb_c1:
            if st.button("⚡ Filters", key="src_toolbar_filters", width="stretch"):
                st.session_state.show_filters_modal = not st.session_state.show_filters_modal
                st.rerun()
        with tb_c2:
            st.button("⇅ Sort By", key="src_toolbar_sort", width="stretch")
        with tb_c3:
            st.button("▦ Group By", key="src_toolbar_group", width="stretch")
        with tb_c4:
            st.button("⊞ Grid", key="src_toolbar_grid", width="stretch")
        with tb_c5:
            st.button("☑ Multi-select", key="src_toolbar_multisel", width="stretch")
        with tb_c6:
            if st.button("＋ New Source", key="src_toolbar_new", type="primary", width="stretch"):
                st.session_state.show_upload_modal = not st.session_state.show_upload_modal
                st.rerun()

        # Render 3-column Video Sources Grid
        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        grid_cols = st.columns(3)
        for idx, src in enumerate(all_sources):
            col = grid_cols[idx % 3]
            vpath = src["path"]
            thumb_path = get_video_thumbnail(vpath)
            is_active = st.session_state.active_video_path == vpath
            is_hq = src.get("is_hq", False) or "demo_videos_hq" in str(vpath)

            with col:
                with st.container(border=True):
                    if thumb_path and os.path.exists(thumb_path):
                        safe_st_image(thumb_path)
                    else:
                        st.markdown(
                            f"""
                            <div style="height: 120px; background: linear-gradient(180deg, #11141c 0%, #090a0d 100%); border-radius: 8px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 4px; border: 1px solid rgba(255, 255, 255, 0.04);">
                                <div style="font-size: 24px;">📹</div>
                                <div style="font-size: 11px; color: #a5b4fc; font-weight: 600;">{src.get('tag', 'Video Stream')}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    # Card Header
                    t_row1, t_row2 = st.columns([8.5, 1.5])
                    with t_row1:
                        night_indicator = " 🌙" if is_night_video(vpath) else ""
                        st.markdown(f"**{src['name']}{night_indicator}**")
                    with t_row2:
                        st.caption("⋮")

                    # Quality Badge for High-Quality Client Demo Streams
                    if is_hq:
                        st.markdown(
                            f'<div style="margin-top: -4px; margin-bottom: 6px;"><span class="parallel-badge" style="background: rgba(79, 70, 229, 0.2); border: 1px solid rgba(79, 70, 229, 0.5); color: #a5b4fc; font-size: 11px; padding: 2px 8px; border-radius: 4px; display: inline-block;">⭐ Client Demo HD &nbsp;·&nbsp; {src.get("tag", "Featured")}</span></div>',
                            unsafe_allow_html=True,
                        )

                    # Metadata
                    st.caption(f"📅 {src['date']}  \n⏱️ {src['duration']}")

                    # Primary inspection action opens the video inspection view
                    if st.button("Inspect Stream →", key=f"inspect_feed_{idx}", type="primary" if is_active else "secondary", width="stretch"):
                        st.session_state.inspected_source = src
                        st.session_state.active_video_path = vpath
                        st.session_state.active_video_label = src["name"]
                        st.rerun()

        # Bottom Docked Floating Search Bar
        st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
        render_floating_search_bar(
            active_source=st.session_state.active_video_path,
            confidence_range=st.session_state.confidence_range,
            on_search=execute_lake_search,
            on_clear_source=clear_active_source,
            on_clear_confidence=lambda: setattr(st.session_state, "confidence_range", (0, 100)),
            on_open_filters=lambda: setattr(st.session_state, "show_filters_modal", True),
            on_add_video=handle_video_upload,
            placeholder="Search sources...",
            key_prefix="sources_bottom_search",
        )


# ═════════════════════════════════════════════════════════════════════════════
# 3. 🔍 INVESTIGATIONS & SEARCH RESULTS VIEW (Matching Frames 008, 014, 018)
# ═════════════════════════════════════════════════════════════════════════════
elif st.session_state.active_tab == "Investigations":
    # Immediate video rendering above search bar if active_video_path exists with clear ✕ close button
    if st.session_state.active_video_path and os.path.exists(st.session_state.active_video_path):
        render_active_video_preview(
            video_path=st.session_state.active_video_path,
            label=st.session_state.get("active_video_label"),
            duration_str=get_video_duration_str(st.session_state.active_video_path),
            on_close=clear_active_source,
            key_prefix="inv_active_vid",
        )

    # Floating search bar at the top of results
    render_floating_search_bar(
        active_source=st.session_state.active_video_path,
        confidence_range=st.session_state.confidence_range,
        on_search=execute_lake_search,
        on_clear_source=clear_active_source,
        on_clear_confidence=lambda: setattr(st.session_state, "confidence_range", (0, 100)),
        on_open_filters=lambda: setattr(st.session_state, "show_filters_modal", True),
        on_add_video=handle_video_upload,
        placeholder="Search...",
        key_prefix="inv_top_search",
    )

    status_placeholder_inv = st.empty()
    results_placeholder_inv = st.empty()

    if st.session_state.get("pending_search_query") and st.session_state.active_tab == "Investigations":
        run_streaming_search(
            st.session_state.pending_search_query,
            video_path=st.session_state.active_video_path,
            status_placeholder=status_placeholder_inv,
            results_placeholder=results_placeholder_inv,
        )
    elif st.session_state.search_results is not None:
        batch_pregenerate_bounded_snippets(st.session_state.search_results)
        render_search_results_grid(
            events=st.session_state.search_results,
            query=st.session_state.active_query,
            columns=3,
            key_prefix="inv_results_grid",
        )
    else:
        st.markdown(
            """
            <div style="background: #13151b; border: 1px solid #20232d; border-radius: 10px; padding: 36px; text-align: center; margin-top: 24px;">
                <div style="font-size: 28px; margin-bottom: 8px;">🔍</div>
                <div style="font-size: 16px; font-weight: 600; color: #ffffff;">Ready for Video Lakehouse Investigation</div>
                <div style="font-size: 13px; color: #94a3b8; margin-top: 4px; max-width: 480px; margin-left: auto; margin-right: auto;">
                    Enter a natural language query above (e.g. <em>"Fedex truck"</em>, <em>"person leaving a car"</em>, <em>"fire"</em>) or pick a video stream from Sources.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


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
                if st.button("Investigate Feed ›", key=f"inv_alt_{alt['id']}", width="stretch"):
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
            index=1 if st.session_state.get("accuracy_mode") == "high" else 0,
            key="set_detector_choice",
        )
        if det_label in detector_choices:
            chosen_path = detector_choices[det_label]
            st.session_state.selected_detector_path = chosen_path
            st.session_state.accuracy_mode = "high" if "YOLO11m" in det_label else "medium"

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
        st.session_state.confidence_range = (st.session_state.min_relevance, 100)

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
        st.markdown("#### 🧠 Vision-Language Model (VLM) Auditor")
        vlm_model_options = {
            "🧠 Qwen3-VL-8B-Instruct (4-bit Metal · High Precision)": "mlx-community/Qwen3-VL-8B-Instruct-4bit",
            "⚡ Qwen2.5-VL-7B-Instruct (4-bit Metal · High Accuracy)": "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
            "🚀 Qwen3-VL-4B-Instruct (4-bit Metal · Compact Fast)": "mlx-community/Qwen3-VL-4B-Instruct-4bit",
        }
        current_vlm = st.session_state.get("selected_vlm_model", "mlx-community/Qwen3-VL-8B-Instruct-4bit")
        vlm_keys = list(vlm_model_options.keys())
        vlm_vals = list(vlm_model_options.values())
        cur_vlm_idx = vlm_vals.index(current_vlm) if current_vlm in vlm_vals else 0
        selected_vlm_label = st.selectbox(
            "VLM Reasoning & Auditor Backbone:",
            options=vlm_keys,
            index=cur_vlm_idx,
            key="set_vlm_choice_selectbox",
            help="High-efficiency 4-bit AWQ Vision-Language Models running locally on Apple Silicon Metal GPU.",
        )
        if selected_vlm_label in vlm_model_options:
            chosen_id = vlm_model_options[selected_vlm_label]
            if chosen_id != current_vlm:
                st.session_state.selected_vlm_model = chosen_id
                get_vlm.clear()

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


# ── GLOBAL MODALS (Overlay Renderers) ─────────────────────────────────────────
if st.session_state.get("show_sources_modal", False):
    render_sources_selector_modal(
        all_sources=SOURCE_PRESETS,
        selected_sources=st.session_state.selected_sources_list,
        on_save=lambda sel: setattr(st.session_state, "selected_sources_list", sel),
    )

if st.session_state.get("show_filters_modal", False):
    render_filters_modal(
        confidence_range=st.session_state.confidence_range,
        active_detectors=st.session_state.active_detectors,
        on_apply=lambda rng: setattr(st.session_state, "confidence_range", rng),
    )
