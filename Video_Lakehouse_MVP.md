> **Historical document.** This is the original MVP design and agent build specification. It is kept for reference and is no longer kept in sync with the code (for example, the detector is now YOLO11s on MPS, the embedding model is OpenCLIP ViT-B-32 rather than MobileCLIP, and the VLM stage described below, Qwen2.5-VL/MLX, has been removed entirely and replaced by a lightweight CLIP verifier). The package is now `vitasense` and the env vars are `VITASENSE_*`; class names such as `BlueVLMVerifierM1` below no longer exist. For current documentation see [README.md](README.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/SCENARIOS.md](docs/SCENARIOS.md) and [docs/OPERATIONS.md](docs/OPERATIONS.md).

# AGENT BUILD SPECIFICATION: VitaSense Semantic Video Data Lake MVP (Apple M1 8GB Edition)

## 1. Objective & Role
You are an autonomous AI software engineer running inside **Antigravity**. Your task is to build, verify, and test a complete, working end-to-end MVP of a **3-Layer Semantic Video Data Lake** (modeled after `myblue.ai`), engineered specifically for an **Apple Silicon M1 Mac with 8 GB of Unified Memory**.

### Hardware & Memory Constraints (CRITICAL — DO NOT VIOLATE)
* **Target Hardware:** Apple M1 (arm64) with 8 GB Unified Memory (~5.2 GB usable ceiling before macOS swap thrashing).
* **4-Engine Silicon Distribution:**
  1. **Apple VideoToolbox (`hevc_videotoolbox`):** Hardware H.265 video encoding (0% CPU/GPU overhead).
  2. **ARM CPU (`OpenCV MOG2` + `ByteTrack` + `LanceDB`):** Background pixel replacement, Kalman object tracking, and memory-mapped (`mmap`) disk vector/SQL queries.
  3. **16-Core Apple Neural Engine (`CoreML INT8`):** Runs `yolo11n.mlpackage` for foreground object detection (~65 MB RAM).
  4. **Apple Metal GPU (`MLX` + `MobileCLIP`):** Runs `MobileCLIP-S1` for tracklet embeddings and `mlx-community/Qwen2.5-VL-3B-Instruct-4bit` on-demand for cropped visual verification.
* **Strict Memory Hygiene:**
  * NEVER load a 7B model. Use `mlx-community/Qwen2.5-VL-3B-Instruct-4bit`.
  * Resize all cropped evidence images to a maximum of `384x384` before passing them to `mlx-vlm` to keep visual KV-cache tokens under 250 MB.
  * Call `mx.metal.clear_cache()` and `gc.collect()` after every VLM inference.

---

## 2. Target Repository Structure
Create the following files in the current workspace directory:

```text
.
├── requirements.txt
├── setup_models.py          # Compiles YOLO11n to CoreML INT8 + downloads OpenCLIP
├── codec_ingest.py          # Layer 1: Stale-Pixel Optical-Flow Compositor + P-Frame Gate
├── data_lake.py             # Layer 2: ANE Tracklet Extractor + LanceDB Multimodal Table
├── agent_query.py           # Layer 3: MLX 4-bit VLM Verifier + Standing Alert Engine
├── test_pipeline.py         # End-to-end automated verification script for Antigravity
└── app.py                   # Interactive Streamlit Command Center UI
```

---

## 3. Exact File Implementations

### File 1: `requirements.txt`
```text
ultralytics>=8.3.0
coremltools>=8.0
opencv-python-headless>=4.10.0.84
av>=13.0.0
lancedb>=0.15.0
pyarrow>=17.0.0
pandas>=2.2.0
open-clip-torch>=2.26.1
torch>=2.4.0
torchvision>=0.19.0
mlx>=0.19.0
mlx-vlm>=0.1.11
Pillow>=10.4.0
streamlit>=1.39.0
lapx>=0.5.9
```

---

### File 2: `setup_models.py`
Compiles `yolo11n.pt` to `yolo11n.mlpackage` (INT8 CoreML for Apple Neural Engine) and pre-caches `MobileCLIP-S1`.

```python
import os
from ultralytics import YOLO
import open_clip

def main():
    print("[1/2] Exporting YOLO11n to CoreML INT8 (.mlpackage) for M1 Neural Engine...")
    if not os.path.exists("yolo11n.mlpackage"):
        model = YOLO("yolo11n.pt")
        model.export(format="coreml", int8=True, imgsz=640)
    print("✓ yolo11n.mlpackage ready.")

    print("[2/2] Pre-caching MobileCLIP-S1 weights...")
    open_clip.create_model_and_transforms("MobileCLIP-S1", pretrained="datacompdr")
    print("✓ MobileCLIP-S1 cached.")

if __name__ == "__main__":
    main()
```

---

### File 3: `generate_demo_video.py`
Generates a realistic noisy synthetic CCTV video (`sample_cctv.mp4`) with simulated camera thermal noise in the background and moving foreground subjects (or uses a real video if provided) so the pipeline can be tested immediately.

```python
import cv2
import numpy as np

def create_synthetic_cctv(filename="sample_cctv.mp4", duration_sec=12, fps=25):
    width, height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    total_frames = duration_sec * fps

    # Base static warehouse background
    base_bg = np.full((height, width, 3), 60, dtype=np.uint8)
    cv2.rectangle(base_bg, (100, 100), (400, 600), (80, 80, 90), -1)  # Shelf A
    cv2.rectangle(base_bg, (850, 150), (1150, 550), (70, 85, 80), -1) # Loading Dock Zone
    cv2.putText(base_bg, "CAM_01: WAREHOUSE DOCK", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)

    for i in range(total_frames):
        frame = base_bg.copy()
        # Add realistic sensor thermal noise across entire frame (wastes bitrate in standard H.264/H.265)
        noise = np.random.randint(-8, 8, (height, width, 3), dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Simulate active event between 2s and 9s (moving vehicle/object)
        if 2 * fps <= i <= 9 * fps:
            progress = (i - 2 * fps) / (7 * fps)
            x = int(150 + progress * 800)
            y = 380
            # Draw moving truck/cart shape
            cv2.rectangle(frame, (x, y), (x + 160, y + 90), (30, 140, 230), -1)
            cv2.circle(frame, (x + 35, y + 90), 18, (20, 20, 20), -1)
            cv2.circle(frame, (x + 125, y + 90), 18, (20, 20, 20), -1)

        out.write(frame)

    out.release()
    print(f"✓ Generated synthetic noisy CCTV feed: {filename} ({total_frames} frames)")

if __name__ == "__main__":
    create_synthetic_cctv()
```

---

### File 4: `codec_ingest.py`
Implements **Layer 1: The Stale-Pixel Optical-Flow/MOG2 Compositor + Hardware `hevc_videotoolbox` Encoder + P-Frame Byte-Size Activity Gate**.

```python
import os
import cv2
import av
import numpy as np
from pathlib import Path

class BlueSemanticCodecM1:
    def __init__(self, input_source: str, output_dir: str = "./lake_videos"):
        self.input_source = input_source
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=25, detectShadows=False
        )
        self.persistent_bg = None
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    def process_and_compress(self, output_filename="compressed_chunk.mp4", p_frame_gate_bytes=600):
        cap = cv2.VideoCapture(self.input_source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.input_source}")

        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_path = str(self.output_dir / output_filename)
        container = av.open(out_path, mode="w")

        # Try Apple Silicon Hardware HEVC first; fallback to libx265 if unavailable
        try:
            stream = container.add_stream("hevc_videotoolbox", rate=fps)
            stream.options = {"q:v": "60"}
        except Exception:
            stream = container.add_stream("libx265", rate=fps)
            stream.options = {"crf": "28", "preset": "ultrafast"}

        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"

        active_frames_metadata = []
        total_frames = 0
        p_frame_sizes = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if self.persistent_bg is None:
                self.persistent_bg = frame.astype(np.float32)
            elif total_frames % 25 == 0:
                cv2.accumulateWeighted(frame, self.persistent_bg, 0.02)

            bg_uint8 = cv2.convertScaleAbs(self.persistent_bg)

            # 1. Foreground activity mask
            fg_mask = self.bg_subtractor.apply(frame)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel)
            fg_mask = cv2.dilate(fg_mask, self.kernel, iterations=2)

            # 2. Stale-Pixel Compositing: overwrite static background noise with persistent reference
            active_pixel_ratio = np.count_nonzero(fg_mask) / float(width * height)
            composited_frame = np.where(fg_mask[..., None] > 0, frame, bg_uint8)

            # 3. Encode frame & inspect compressed P-frame packet byte size
            av_frame = av.VideoFrame.from_ndarray(composited_frame, format="bgr24")
            for packet in stream.encode(av_frame):
                container.mux(packet)
                if not packet.is_keyframe and packet.size > 0:
                    p_frame_sizes.append(packet.size)

            # 4. Gate downstream AI at 5 FPS only when foreground entropy is present
            if total_frames % max(1, (fps // 5)) == 0:
                recent_pkt_size = p_frame_sizes[-1] if p_frame_sizes else 0
                if recent_pkt_size > p_frame_gate_bytes or active_pixel_ratio > 0.005:
                    active_frames_metadata.append({
                        "frame_idx": total_frames,
                        "timestamp_sec": round(total_frames / fps, 2),
                        "packet_bytes": int(recent_pkt_size),
                        "active_ratio": round(active_pixel_ratio, 4),
                        "raw_frame": frame.copy(),
                        "fg_bbox": cv2.boundingRect(fg_mask) if active_pixel_ratio > 0.005 else None
                    })

            total_frames += 1

        for packet in stream.encode():
            container.mux(packet)
        container.close()
        cap.release()

        orig_bytes = os.path.getsize(self.input_source) if os.path.exists(self.input_source) else 1
        comp_bytes = os.path.getsize(out_path)
        stats = {
            "total_frames": total_frames,
            "gated_active_frames": len(active_frames_metadata),
            "orig_mb": round(orig_bytes / (1024 * 1024), 2),
            "comp_mb": round(comp_bytes / (1024 * 1024), 2),
            "reduction_pct": round((1.0 - (comp_bytes / max(1, orig_bytes))) * 100, 1),
            "output_path": out_path
        }
        return stats, active_frames_metadata
```

---

### File 5: `data_lake.py`
Implements **Layer 2: CoreML ANE Object Tracking (`ByteTrack`) + Motion-Contour Fallback + `MobileCLIP-S1` Embeddings + `LanceDB` Multimodal Table**.

```python
import os
import cv2
import torch
import lancedb
import open_clip
import numpy as np
from PIL import Image
from pathlib import Path
from ultralytics import YOLO

class SemanticVideoDataLake:
    def __init__(self, db_path="./vitasense_lancedb", crops_dir="./lake_crops"):
        self.crops_dir = Path(crops_dir)
        self.crops_dir.mkdir(parents=True, exist_ok=True)

        # Load CoreML INT8 model if exported, otherwise fallback to yolo11n.pt
        model_path = "yolo11n.mlpackage" if os.path.exists("yolo11n.mlpackage") else "yolo11n.pt"
        self.detector = YOLO(model_path)

        # Load lightweight MobileCLIP-S1 on CPU/MPS
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            "MobileCLIP-S1", pretrained="datacompdr"
        )
        self.tokenizer = open_clip.get_tokenizer("MobileCLIP-S1")
        self.clip_model.eval()

        self.db = lancedb.connect(db_path)
        self.table_name = "video_tracklets"

    def embed_image(self, pil_img: Image.Image) -> list[float]:
        with torch.no_grad():
            tensor = self.preprocess(pil_img).unsqueeze(0)
            feat = self.clip_model.encode_image(tensor)
            feat /= feat.norm(dim=-1, keepdim=True)
            return feat.squeeze().cpu(). numpy().astype(np.float32).tolist()

    def embed_text(self, text: str) -> list[float]:
        with torch.no_grad():
            tokens = self.tokenizer([text])
            feat = self.clip_model.encode_text(tokens)
            feat /= feat.norm(dim=-1, keepdim=True)
            return feat.squeeze().cpu().numpy().astype(np.float32).tolist()

    def ingest_gated_frames(self, video_path: str, active_frames: list, camera_id="CAM_01") -> int:
        tracklets = {}

        for item in active_frames:
            frame = item["raw_frame"]
            ts = item["timestamp_sec"]
            h, w, _ = frame.shape

            # 1. Run YOLO + ByteTrack on Apple Neural Engine
            results = self.detector.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False, conf=0.30)
            detected_any = False

            if results and results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                clss = results[0].boxes.cls.cpu().numpy().astype(int)

                for box, tid, cls_id in zip(boxes, track_ids, clss):
                    detected_any = True
                    x1, y1, x2, y2 = box
                    cls_name = self.detector.names[cls_id]
                    self._update_tracklet(
                        tracklets, int(tid), camera_id, cls_name, ts, frame, (x1, y1, x2, y2), video_path
                    )

            # 2. Fallback: If non-COCO synthetic/industrial motion occurred, log motion tracklet
            if not detected_any and item.get("fg_bbox") is not None:
                bx, by, bw, bh = item["fg_bbox"]
                if bw * bh > 1500:
                    self._update_tracklet(
                        tracklets, 999, camera_id, "moving_object", ts, frame, (bx, by, bx + bw, by + bh), video_path
                    )

        # Persist unique Object Tubes into LanceDB
        records = []
        for tid, t in tracklets.items():
            # Resize evidence crop to max 384x384 to protect 8GB M1 RAM during VLM calls
            crop_bgr = t["best_crop"]
            ch, cw = crop_bgr.shape[:2]
            scale = min(384 / max(1, cw), 384 / max(1, ch), 1.0)
            if scale < 1.0:
                crop_bgr = cv2.resize(crop_bgr, (int(cw * scale), int(ch * scale)))

            crop_filename = f"{camera_id}_track_{tid}_{int(t['start_ts']*10)}.jpg"
            crop_path = str(self.crops_dir / crop_filename)
            cv2.imwrite(crop_path, crop_bgr)

            pil_crop = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
            records.append({
                "track_id": int(t["track_id"]),
                "camera_id": str(t["camera_id"]),
                "class_name": str(t["class_name"]),
                "start_ts": float(t["start_ts"]),
                "end_ts": float(t["end_ts"]),
                "duration_sec": round(float(t["end_ts"] - t["start_ts"]), 2),
                "video_path": str(t["video_path"]),
                "crop_path": crop_path,
                "vector": self.embed_image(pil_crop)
            })

        if records:
            if self.table_name in self.db.table_names():
                tbl = self.db.open_table(self.table_name)
                tbl.add(records)
            else:
                self.db.create_table(self.table_name, data=records)

        return len(records)

    def _update_tracklet(self, tracklets, tid, camera_id, cls_name, ts, frame, xyxy, video_path):
        x1, y1, x2, y2 = xyxy
        h, w, _ = frame.shape
        pad_x, pad_y = int((x2 - x1) * 0.15), int((y2 - y1) * 0.15)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return
        area = (x2 - x1) * (y2 - y1)

        if tid not in tracklets:
            tracklets[tid] = {
                "track_id": tid,
                "camera_id": camera_id,
                "class_name": cls_name,
                "start_ts": ts,
                "end_ts": ts,
                "max_area": area,
                "best_crop": crop.copy(),
                "video_path": video_path
            }
        else:
            tracklets[tid]["end_ts"] = ts
            if area >= tracklets[tid]["max_area"]:
                tracklets[tid]["max_area"] = area
                tracklets[tid]["best_crop"] = crop.copy()
```

---

### File 6: `agent_query.py`
Implements **Layer 3: Apple MLX 4-bit VLM Evidence Verifier (`Look Where It Counts`) + Standing SOP Alerts**.

```python
import gc
import mlx.core as mx
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

class BlueVLMVerifierM1:
    def __init__(self, model_id="mlx-community/Qwen2.5-VL-3B-Instruct-4bit"):
        self.model_id = model_id
        self.model = None
        self.processor = None
        self.config = None

    def load_model(self):
        if self.model is None:
            self.model, self.processor = load(self.model_id)
            self.config = load_config(self.model_id)

    def verify_evidence(self, crop_path: str, user_query: str) -> str:
        self.load_model()
        prompt = (
            f"You are an automated CCTV safety and operations auditor. "
            f"Query: '{user_query}'. "
            f"Examine this cropped evidence image. Reply in 1-2 short sentences: "
            f"State whether it matches the query and describe the object/subject visible."
        )
        formatted_prompt = apply_chat_template(
            self.processor, self.config, prompt, num_images=1
        )
        res = generate(
            self.model,
            self.processor,
            formatted_prompt,
            [crop_path],
            max_tokens=70,
            temp=0.0,
            verbose=False
        )
        mx.metal.clear_cache()
        gc.collect()
        return res.text if hasattr(res, "text") else str(res)
```

---

### File 7: `test_pipeline.py`
Automated CLI verification test script that Antigravity MUST run to prove all 3 layers work within the 8 GB RAM envelope.

```python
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
```

---

### File 8: `app.py`
Interactive Streamlit Command Center combining Layer 1 Compression Metrics, Layer 2 Hybrid Search, and Layer 3 On-Demand MLX 4-bit VLM Reasoning.

```python
import os
import streamlit as st
from generate_demo_video import create_synthetic_cctv
from codec_ingest import BlueSemanticCodecM1
from data_lake import SemanticVideoDataLake
from agent_query import BlueVLMVerifierM1

st.set_page_config(page_title="VitaSense Semantic Video Data Lake (M1 8GB MVP)", layout="wide")
st.title("VitaSense AI-Native Video Data Lake — Apple M1 (8 GB) MVP")
st.caption("Layer 1: Stale-Pixel Semantic Codec (VideoToolbox) · Layer 2: ANE Tracklet Lakehouse (LanceDB) · Layer 3: MLX 4-bit VLM Agent")

@st.cache_resource
def get_lake():
    return SemanticVideoDataLake()

@st.cache_resource
def get_vlm():
    return BlueVLMVerifierM1()

lake = get_lake()

with st.sidebar:
    st.header("Layer 1: Edge Ingestion")
    video_source = st.text_input("Video File Path:", "sample_cctv.mp4")

    if st.button("Generate Demo CCTV Video"):
        with st.spinner("Generating synthetic CCTV video..."):
            create_synthetic_cctv(video_source)
        st.success(f"Generated {video_source}!")

    camera_id = st.text_input("Camera Tag:", "CAM_DOCK_01")

    if st.button("Compress & Index into Data Lake", type="primary"):
        if not os.path.exists(video_source):
            st.error(f"File {video_source} not found. Click 'Generate Demo CCTV Video' first.")
        else:
            with st.spinner("Layer 1: Running Stale-Pixel Compositor + Apple HEVC..."):
                codec = BlueSemanticCodecM1(video_source)
                stats, active_frames = codec.process_and_compress()
            st.metric("Storage Saved", f"{stats['reduction_pct']}%", f"{stats['orig_mb']}MB → {stats['comp_mb']}MB")
            st.info(f"P-Frame Gate passed {stats['gated_active_frames']} / {stats['total_frames']} frames to AI.")

            with st.spinner("Layer 2: Extracting Object Tubes on M1 Neural Engine -> LanceDB..."):
                num_tracks = lake.ingest_gated_frames(stats["output_path"], active_frames, camera_id=camera_id)
            st.success(f"Indexed {num_tracks} unique object tracklets into LanceDB!")

st.header("Layer 2 & 3: Natural Language Search + VLM Evidence Auditor")
col1, col2, col3 = st.columns([3, 1, 1])
with col1:
    query = st.text_input("Ask your cameras anything:", "moving vehicle or object in the loading zone")
with col2:
    min_dur = st.number_input("Min Duration (s):", min_value=0.0, value=0.5, step=0.5)
with col3:
    run_vlm = st.checkbox("Run MLX 4-bit VLM Verifier", value=True)

if st.button("Query Video Data Lake"):
    if lake.table_name not in lake.db.table_names():
        st.warning("No tracklets indexed yet. Use the sidebar to ingest a video first.")
    else:
        tbl = lake.db.open_table(lake.table_name)
        q_vec = lake.embed_text(query)
        search_q = tbl.search(q_vec).limit(4)
        if min_dur > 0:
            search_q = search_q.where(f"duration_sec >= {min_dur}")
        df = search_q.to_pandas()

        if df.empty:
            st.info("No tracklets matched your SQL + Vector criteria.")
        else:
            for _, row in df.iterrows():
                with st.container(border=True):
                    c1, c2, c3 = st.columns([1, 2, 2])
                    with c1:
                        if os.path.exists(row["crop_path"]):
                            st.image(row["crop_path"], caption=f"Track #{row['track_id']} ({row['class_name']})")
                    with c2:
                        st.markdown(f"**Camera:** `{row['camera_id']}` | **Class:** `{row['class_name']}`")
                        st.markdown(f"**Time Window:** `{row['start_ts']}s – {row['end_ts']}s` (`{row['duration_sec']}s`)")
                        if run_vlm and os.path.exists(row["crop_path"]):
                            with st.spinner("Auditing crop with Qwen2.5-VL-3B-Instruct-4bit (MLX)..."):
                                vlm = get_vlm()
                                verdict = vlm.verify_evidence(row["crop_path"], query)
                            st.success(f"**VLM Audit:** {verdict}")
                    with c3:
                        if os.path.exists(row["video_path"]):
                            st.video(row["video_path"], start_time=int(row["start_ts"]))
```

---

## 4. Antigravity Execution Instructions (Run Sequentially)

Execute the following commands in the terminal and fix any environment issues automatically:

1. **Verify System FFmpeg:**
   Run `which ffmpeg || brew install ffmpeg pkg-config`
2. **Create Virtual Environment & Install Dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Compile CoreML ANE Model & Cache MobileCLIP:**
   ```bash
   source .venv/bin/activate && python setup_models.py
   ```
4. **Run Automated End-to-End Verification Test:**
   ```bash
   source .venv/bin/activate && python test_pipeline.py
   ```
5. **Launch the Streamlit Command Center:**
   ```bash
   source .venv/bin/activate && streamlit run app.py
   ```