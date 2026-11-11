import os
import json
import shutil
import numpy as np
import streamlit as st
from pathlib import Path
from data_lake import SemanticVideoDataLake, normalize_natural_query, parse_attribute_query
from agent_query import VLMVerifierM1
from scenarios import SCENARIOS, SCENARIO_ENGINE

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

# Initialize Lake instance with active detector
lake = get_lake(st.session_state.selected_detector_path)


# ── TOP MINIMAL NAVBAR ────────────────────────────────────────────────────────
head_col, scen_col, data_col, eval_col, set_col, reset_col = st.columns([3.2, 2.0, 2.0, 1.8, 1.7, 1.1], vertical_alignment="center")

with head_col:
    st.markdown("### 🎥 Video Lakehouse")
    if st.session_state.active_video_path:
        vname = Path(st.session_state.active_video_path).name
        st.caption(f"Active: `{vname}`")
    else:
        st.caption("Minimal Video Intelligence Chat")

with scen_col:
    with st.popover("📋 50 Scenarios", use_container_width=True):
        st.markdown("### 🎯 50 AI Surveillance Scenarios")
        st.caption("Supported on-demand scenarios (Indoor & Outdoor). Query any in chat:")
        t_in, t_out = st.tabs(["🏠 Indoor (25)", "🌆 Outdoor (25)"])
        with t_in:
            for cat_name, s_list in SCENARIO_ENGINE.get_categories("indoor").items():
                st.markdown(f"**{cat_name}**")
                for s in s_list:
                    st.caption(f"{s['badge']} **{s['name']}**  \n*e.g.* `\"{s['keywords'][0]}\"`")
                st.divider()
        with t_out:
            for cat_name, s_list in SCENARIO_ENGINE.get_categories("outdoor").items():
                st.markdown(f"**{cat_name}**")
                for s in s_list:
                    st.caption(f"{s['badge']} **{s['name']}**  \n*e.g.* `\"{s['keywords'][0]}\"`")
                st.divider()

with data_col:
    with st.popover("📁 Test Videos", use_container_width=True):
        st.markdown("### 🎬 Benchmark Test Videos")
        catalog_path = Path("test_dataset/dataset_catalog.json")
        if catalog_path.exists():
            try:
                with open(catalog_path, "r") as f:
                    cat_items = json.load(f)

                cat_groups = {}
                for item in cat_items:
                    folder = item.get("category", "General")
                    clean_cat = folder.split("_", 1)[-1].replace("_", " ").title() if "_" in folder else folder.title()
                    cat_groups.setdefault(clean_cat, []).append(item)

                selected_cat_name = st.selectbox("Category:", list(cat_groups.keys()), key="catalog_cat_select")
                cat_vids = cat_groups[selected_cat_name]

                vid_map = {f"{v['filename']} ({v['size_mb']} MB)": v for v in cat_vids}
                selected_vid_label = st.selectbox("Video:", list(vid_map.keys()), key="catalog_vid_select")
                selected_vid = vid_map[selected_vid_label]

                st.caption(f"**Tags:** {', '.join(selected_vid.get('scenario_tags', [])[:3])}")
                gt_info = selected_vid.get("ground_truth", {})
                if gt_info:
                    spans = gt_info.get("temporal_spans_frames")
                    gt_label = gt_info.get("label", "")
                    if spans:
                        spans_str = ", ".join(f"Frames {s[0]}-{s[1]}" for s in spans)
                        st.caption(f"🎯 **Ground Truth:** `{gt_label}` ({spans_str})")
                    elif gt_label:
                        st.caption(f"🎯 **Ground Truth:** `{gt_label}` ({gt_info.get('tier', '').replace('_', ' ')})")
                if selected_vid.get("recommended_queries"):
                    st.caption(f"💡 *Suggested:* `\"{selected_vid['recommended_queries'][0]}\"`")

                if st.button("▶️ Load Video into Chat", type="primary", use_container_width=True):
                    v_path = selected_vid["path"]
                    if os.path.exists(v_path):
                        st.session_state.active_video_path = v_path
                        suggested_q = selected_vid["recommended_queries"][0] if selected_vid.get("recommended_queries") else ""
                        gt_msg = ""
                        if gt_info:
                            if gt_info.get("temporal_spans_frames"):
                                spans_str = ", ".join(f"Frames {s[0]}-{s[1]}" for s in gt_info["temporal_spans_frames"])
                                gt_msg = f"  \n🎯 **Ground Truth:** `{gt_info.get('label')}` ({spans_str})"
                            elif gt_info.get("label"):
                                gt_msg = f"  \n🎯 **Ground Truth:** `{gt_info.get('label')}`"

                        # Pre-index video if not already indexed
                        is_indexed = (
                            v_path in st.session_state.processed_videos
                            or (lake.table_exists() and len(lake.get_all_tracklets(video_path=v_path)) > 0)
                        )
                        num_tr = 0
                        if not is_indexed:
                            with st.spinner(f"Indexing {selected_vid['filename']} into lakehouse..."):
                                num_tr, d_stats = lake.ingest_video_direct(
                                    v_path,
                                    camera_id="CAM_01",
                                    sample_fps=st.session_state.sample_fps,
                                    enable_hazards=st.session_state.enable_hazards,
                                )
                                st.session_state.active_stats = d_stats
                                st.session_state.processed_videos.add(v_path)
                        else:
                            st.session_state.processed_videos.add(v_path)
                            num_tr = len(lake.get_all_tracklets(video_path=v_path))

                        st.session_state.messages.append({
                            "role": "user",
                            "content": f"Loaded `{selected_vid['filename']}` ({selected_cat_name}).{gt_msg}  \n*Suggested query:* `\"{suggested_q}\"`",
                            "video_preview": v_path,
                        })
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": (
                                f"🎬 **{selected_vid['filename']}** is ready! Indexed **{num_tr}** tracklets.\n\n"
                                f"💡 You can query for objects, visual attributes, or incidents (e.g. *\"{suggested_q}\"*, *\"car\"*, *\"fire\"*)."
                            ),
                        })
                        st.rerun()
            except Exception as e:
                st.warning(f"Could not load catalog: {e}")
        else:
            test_vids = list(Path("test_dataset").glob("**/*.mp4")) if Path("test_dataset").exists() else []
            if test_vids:
                st.info(f"Downloading in progress... {len(test_vids)} videos downloaded so far.")
            else:
                st.info("Run `python download_test_dataset.py` to populate test videos.")

with eval_col:
    with st.popover("📊 Evals", use_container_width=True):
        st.markdown("### 📊 Benchmark Evals & Metrics")
        from evals.metric_tracker import MetricTracker
        from evals.eval_engine import run_benchmark

        tracker = MetricTracker()
        latest = tracker.get_latest()

        if latest:
            m = latest.get("summary_metrics", {})
            st.caption(f"Run `{latest.get('run_id')}` · Commit `{latest.get('git_commit')}`")

            # 4 Key Metrics in Columns
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric("mAP", f"{m.get('mAP', 0.0) * 100:.1f}%")
            kpi2.metric("P@1", f"{m.get('p_at_1', 0.0) * 100:.1f}%")
            kpi3.metric("MRR", f"{m.get('mrr', 0.0):.3f}")
            kpi4.metric("Latency", f"{m.get('avg_latency_ms', 0.0):.0f}ms")

            # Comparison with previous run if available
            comp = tracker.compare_latest()
            if comp and "metric_deltas" in comp:
                d_map = comp["metric_deltas"].get("mAP", {}).get("delta", 0.0)
                d_p1 = comp["metric_deltas"].get("p_at_1", {}).get("delta", 0.0)
                delta_str = f"mAP: {d_map:+.1%} · P@1: {d_p1:+.1%}"
                st.caption(f"📈 **vs Previous Run:** {delta_str}")

            st.divider()

            # Category Breakdown
            st.markdown("**📁 Category Breakdown**")
            cat_metrics = latest.get("category_metrics", {})
            if cat_metrics:
                cat_rows = []
                for cat, c_data in sorted(cat_metrics.items()):
                    c_name = cat.split("_", 1)[-1].replace("_", " ").title() if "_" in cat else cat.title()
                    cat_rows.append({
                        "Category": c_name,
                        "mAP": f"{c_data.get('mAP', 0.0)*100:.1f}%",
                        "P@1": f"{c_data.get('p_at_1', 0.0)*100:.1f}%",
                        "Pass Rate": f"{c_data.get('pass_rate_pct', 0.0):.0f}%",
                    })
                st.dataframe(cat_rows, use_container_width=True, hide_index=True)

            # Failure Cases for targeted improvements
            failures = latest.get("failure_cases", [])
            if failures:
                with st.expander(f"⚠️ {len(failures)} Failure Cases (Areas for Improvement)"):
                    for f_case in failures[:6]:
                        st.markdown(
                            f"• **{f_case.get('video')}** (`{f_case.get('category')}`):  \n"
                            f"  Query: *\"{f_case.get('query')}\"* → Predicted: `{f_case.get('retrieved_top1')}` ({f_case.get('relevance')}%)  \n"
                            f"  *Reason:* {f_case.get('reason')}"
                        )
            else:
                st.success("✅ 100% of tested queries passed Top-1 Precision!")
        else:
            st.info("No evaluations recorded yet. Click below to run a benchmark.")

        st.divider()
        if st.button("▶️ Run Quick Benchmark (10 videos)", type="primary", use_container_width=True):
            with st.spinner("Running benchmark evaluation across scenario categories..."):
                run_benchmark(lake=lake, suite_name="quick", sample_fps=st.session_state.sample_fps)
                st.rerun()

with set_col:
    with st.popover("⚙️ Settings", use_container_width=True):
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
            get_lake.clear()
            get_vlm.clear()
            st.success("Data lake cleared.")
            st.rerun()

with reset_col:
    if st.button("🗑️ Reset", use_container_width=True, help="Clear conversation history"):
        st.session_state.messages = []
        st.session_state.vlm_cache = {}
        st.rerun()

st.divider()

# Initialize Lake instance with selected detector
lake = get_lake(st.session_state.selected_detector_path)


# ── CORE RESULT CARD RENDERER ─────────────────────────────────────────────────
def render_result_cards(results: list[dict]):
    """Renders sleek, clean result cards inside the assistant chat bubble."""
    for row in results:
        with st.container(border=True):
            c1, c2 = st.columns([1, 2.5])
            matched_label = row.get("matched_description", row["class_name"])
            attr_detail = row.get("attribute_detail", "")
            attr_verified = row.get("attribute_verified", False)
            crop_path = row.get("crop_path", "")
            if not os.path.exists(crop_path):
                crop_path = lake.ensure_crop_exists(
                    crop_path, row.get("video_path", ""), row.get("start_ts", 0.0)
                )
                row["crop_path"] = crop_path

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

                scen_badge = str(row.get("scenario_badge", ""))
                if scen_badge:
                    scen_badge = f"{scen_badge} "

                st.markdown(
                    f"**Matched:** **`{hazard_badge}{event_badge}{scen_badge}{matched_label}`** &nbsp;|&nbsp; "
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
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(
            "Attach a video clip in the chat below to begin."
        )

# Render all existing conversation messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("video_preview") and os.path.exists(msg["video_preview"]):
            st.video(msg["video_preview"])
        if msg.get("status_steps"):
            with st.status(msg.get("status_summary", "Complete"), state="complete", expanded=False):
                for step in msg["status_steps"]:
                    st.write(step)
        if msg.get("content"):
            st.markdown(msg["content"])
        if msg.get("results"):
            render_result_cards(msg["results"])


# ── CHAT INPUT (VIDEO UPLOAD & CONVERSATIONAL QUERY) ───────────────────────────
user_input = st.chat_input(
    "Ask a question or attach a video clip...",
    accept_file=True,
    file_type=["mp4", "mov", "avi", "mkv", "webm"],
)

if user_input:
    files = getattr(user_input, "files", []) if hasattr(user_input, "files") else []
    raw_text = user_input.text if hasattr(user_input, "text") else str(user_input)
    query_text = raw_text.strip() if raw_text else ""

    new_video_path = None
    if files:
        uploaded_file = files[0]
        save_path = UPLOAD_DIR / uploaded_file.name
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        new_video_path = str(save_path)
        st.session_state.active_video_path = new_video_path

    # Immediately render the user message container so video is playable right away
    user_msg = {"role": "user"}
    if new_video_path:
        user_msg["video_preview"] = new_video_path
    if query_text:
        user_msg["content"] = query_text
    st.session_state.messages.append(user_msg)

    with st.chat_message("user"):
        if new_video_path and os.path.exists(new_video_path):
            st.video(new_video_path)
        if query_text:
            st.markdown(query_text)

    # Immediately render assistant message container with live status updates
    active_video = st.session_state.active_video_path
    with st.chat_message("assistant"):
        if not active_video or not os.path.exists(active_video):
            resp_text = "Please attach a video clip in the chat below to begin analysis."
            st.markdown(resp_text)
            st.session_state.messages.append({
                "role": "assistant",
                "content": resp_text,
            })
        else:
            status_steps = []
            results = None
            d_stats = None
            num_tracks = 0

            with st.status("Working...", expanded=True) as status:
                try:
                    # Stage 1: Extraction & Ingestion for active video
                    target_video = active_video or new_video_path
                    is_indexed = (
                        target_video in st.session_state.processed_videos
                        or (lake.table_exists() and len(lake.get_all_tracklets(video_path=target_video)) > 0)
                    )

                    if target_video and os.path.exists(target_video) and not is_indexed:
                        v_name = Path(target_video).name
                        status.update(label=f"Extracting tracklets from {v_name}...", state="running")
                        st.write(f"📹 Ingesting `{v_name}` into lakehouse (YOLO + ByteTrack + CLIP)...")

                        num_tracks, d_stats = lake.ingest_video_direct(
                            target_video,
                            camera_id="CAM_01",
                            sample_fps=st.session_state.sample_fps,
                            enable_hazards=st.session_state.enable_hazards,
                        )
                        st.session_state.active_stats = d_stats
                        st.session_state.processed_videos.add(target_video)

                        p_frames = d_stats.get("processed_frames", d_stats.get("sampled_frames", d_stats.get("total_frames", 0))) if d_stats else 0
                        ingest_fps = d_stats.get("ingest_fps", 0.0) if d_stats else 0.0
                        fps_badge = f" ({ingest_fps:.1f} FPS)" if ingest_fps > 0 else ""

                        step_str = (
                            f"✅ Extracted **{num_tracks}** tracklets across "
                            f"**{p_frames}** frames{fps_badge}"
                        )
                        st.write(step_str)
                        status_steps.append(step_str)
                    elif target_video:
                        st.session_state.processed_videos.add(target_video)
                        st.write("⚡ Video already indexed in lakehouse.")
                        status_steps.append("⚡ Video already indexed in lakehouse.")

                    # Stage 2: Semantic Lakehouse Search (if query provided)
                    if query_text:
                        norm = normalize_natural_query(query_text)
                        clean_query = norm["clean_query"]
                        is_count = norm["is_count"]
                        is_summary = norm["is_summary"]
                        scen = SCENARIO_ENGINE.match_scenario(query_text)

                        status.update(label="Querying video lakehouse...", state="running")
                        if scen:
                            st.write(f"🎯 Scenario Activated: **{scen['badge']} {scen['name']}**")
                            status_steps.append(f"🎯 Evaluated {scen['badge']} {scen['name']}")
                        else:
                            st.write(f"🔍 Analyzing intent: *'{clean_query}'*...")
                            status_steps.append(f"🔍 Searched lakehouse for '{clean_query}'")

                        if is_summary:
                            all_tracks = lake.get_all_tracklets(video_path=active_video)
                            results = all_tracks[:6]
                        else:
                            results = lake.search_lake(
                                query=query_text,
                                limit=6,
                                min_dur=0.0,
                                video_path=active_video,
                                min_relevance=float(st.session_state.min_relevance),
                            )

                        # Stage 3: Local VLM Verification (if enabled)
                        if st.session_state.run_vlm and results and not is_summary:
                            status.update(label="Auditing evidence crops with Qwen3-VL...", state="running")
                            st.write("🧠 Verifying visual evidence with local VLM...")
                            status_steps.append("🧠 Audited evidence crops with Qwen3-VL")
                            vlm = get_vlm()
                            for r in results:
                                cpath = r.get("crop_path", "")
                                if not os.path.exists(cpath):
                                    cpath = lake.ensure_crop_exists(
                                        cpath, r.get("video_path", ""), r.get("start_ts", 0.0)
                                    )
                                    r["crop_path"] = cpath
                                if os.path.exists(cpath):
                                    ckey = (cpath, clean_query)
                                    if ckey in st.session_state.vlm_cache:
                                        r["vlm_verdict"] = st.session_state.vlm_cache[ckey]
                                    else:
                                        verdict = vlm.verify_evidence(cpath, clean_query)
                                        st.session_state.vlm_cache[ckey] = verdict
                                        r["vlm_verdict"] = verdict

                    status.update(label="Complete", state="complete", expanded=False)

                except Exception as e:
                    status.update(label="Error encountered", state="error", expanded=True)
                    st.error(f"Pipeline error: {str(e)}")
                    st.stop()

            # Render assistant text & result cards
            if query_text:
                norm = normalize_natural_query(query_text)
                clean_query = norm["clean_query"]
                is_count = norm["is_count"]
                is_summary = norm["is_summary"]
                scen = SCENARIO_ENGINE.match_scenario(query_text)

                if is_summary:
                    all_tracks = lake.get_all_tracklets(video_path=active_video)
                    if all_tracks:
                        class_counts = {}
                        for t in all_tracks:
                            class_counts[t["class_name"]] = class_counts.get(t["class_name"], 0) + 1
                        breakdown = ", ".join(f"**{c}** ({cnt})" for c, cnt in sorted(class_counts.items(), key=lambda x: x[1], reverse=True))
                        resp_text = (
                            f"📊 **Video Summary:** Detected **{len(all_tracks)}** unique tracklets across this video.\n\n"
                            f"**Entities observed:** {breakdown}."
                        )
                    else:
                        resp_text = "No tracklets currently indexed for this video."
                    st.markdown(resp_text)
                    if results:
                        render_result_cards(results)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": resp_text,
                        "results": results,
                        "status_summary": f"Completed (Summary of {len(all_tracks)} tracklets)",
                        "status_steps": status_steps,
                    })
                elif results:
                    count_prefix = f"I counted **{len(results)}** match(es)" if is_count else f"Found **{len(results)}** match(es)"
                    if scen:
                        resp_text = f"{count_prefix} for **{scen['badge']} {scen['name']}**:"
                    elif clean_query != query_text.lower().strip():
                        resp_text = f"{count_prefix} for **'{clean_query}'** (interpreted from *'{query_text}'*):"
                    else:
                        resp_text = f"{count_prefix} for **'{clean_query}'**:"
                    st.markdown(resp_text)
                    render_result_cards(results)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": resp_text,
                        "results": results,
                        "status_summary": f"Completed ({len(results)} matches)",
                        "status_steps": status_steps,
                    })
                else:
                    is_attr, base_class, attr_term, _ = parse_attribute_query(clean_query, lake.target_classes)
                    if scen:
                        resp_text = (
                            f"I analyzed the video tracklets, but found no confident matches for **{scen['badge']} {scen['name']}**."
                        )
                    elif is_attr:
                        resp_text = (
                            f"I analyzed the video tracklets, but found no confident matches for **'{clean_query}'** "
                            f"(the detected {base_class}s did not exhibit this visual attribute)."
                        )
                    else:
                        resp_text = f"I analyzed this video, but found no matching tracklets for **'{clean_query}'**."
                    st.markdown(resp_text)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": resp_text,
                        "results": [],
                        "status_summary": "Completed (0 matches)",
                        "status_steps": status_steps,
                    })
            else:
                stat_line = ""
                if d_stats:
                    p_frames = d_stats.get("processed_frames", d_stats.get("sampled_frames", d_stats.get("total_frames", 0)))
                    ingest_fps = d_stats.get("ingest_fps", 0.0)
                    fps_badge = f" ({ingest_fps:.1f} FPS)" if ingest_fps > 0 else ""
                    stat_line = f" Extracted **{num_tracks}** tracklets across **{p_frames}** frames{fps_badge}."
                resp_text = (
                    f"Video indexed successfully!{stat_line}\n\n"
                    "Ask me anything about this video (e.g. *'show cars'*, *'person in black'*, *'any accident or collision'*, *'fire or smoke'*)."
                )
                st.markdown(resp_text)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": resp_text,
                    "status_summary": f"Completed ({num_tracks} tracklets indexed)",
                    "status_steps": status_steps,
                })
