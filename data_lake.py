import os
import cv2
import torch
import lancedb
import open_clip
import numpy as np
from PIL import Image
from pathlib import Path
from ultralytics import YOLO


CATEGORY_SYNONYMS = {
    "person": ["person", "people", "man", "woman", "worker", "pedestrian", "someone", "human", "crowd", "guy", "individual"],
    "vehicle": ["vehicle", "car", "truck", "bus", "van", "motorcycle", "bike", "bicycle", "cart", "forklift", "automobile", "suv"],
    "chair": ["chair", "seat", "stool", "bench", "armchair"],
    "tv": ["tv", "television", "monitor", "screen", "display"],
    "laptop": ["laptop", "computer", "notebook", "macbook", "pc"],
    "dining table": ["table", "desk", "dining table", "counter"],
    "bowl": ["bowl", "plate", "dish", "cup"],
    "animal": ["dog", "cat", "bird", "horse", "animal", "pet"],
}


def calculate_relevance_score(raw_sim: float, detected_class: str, query: str) -> float:
    """Calculates an intuitive, calibrated 0-100% relevance score combining CLIP visual
    similarity with object detector class verification."""
    clip_normalized = float(np.clip((raw_sim - 0.14) / (0.32 - 0.14), 0.0, 1.0))
    q_lower = query.lower().strip()
    cls_lower = str(detected_class).lower()

    # Check if detected class directly matches or is a category synonym
    class_match = False
    if cls_lower in q_lower:
        class_match = True
    else:
        for cat, synonyms in CATEGORY_SYNONYMS.items():
            if (cls_lower == cat or cls_lower in synonyms) and any(s in q_lower for s in synonyms):
                class_match = True
                break

    if class_match:
        # High confidence baseline (65%) boosted by visual alignment (up to 100%)
        final_score = 0.65 + 0.35 * clip_normalized
    else:
        # Check if the query specifically targeted a different known category
        target_category = None
        for cat, synonyms in CATEGORY_SYNONYMS.items():
            if any(s in q_lower for s in synonyms):
                target_category = cat
                break
        if target_category and target_category != cls_lower:
            final_score = 0.25 * clip_normalized  # Heavy penalty for category mismatch
        else:
            final_score = 0.50 * clip_normalized  # Generic descriptive query

    return round(float(final_score * 100), 1)


def expand_query(text: str) -> list[str]:
    text_lower = text.lower().strip()
    synonyms = [text_lower]
    for cat, words in CATEGORY_SYNONYMS.items():
        if any(w in text_lower for w in words):
            synonyms.append(cat)
            synonyms.extend(words[:3])
            break
    return list(dict.fromkeys(synonyms))


class SemanticVideoDataLake:
    def __init__(self, db_path="./blue_lancedb", crops_dir="./lake_crops"):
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

    def table_exists(self) -> bool:
        try:
            res = self.db.list_tables()
            tables = res.tables if hasattr(res, "tables") else res
            return self.table_name in tables
        except Exception:
            return self.table_name in self.db.table_names()

    def embed_image(self, pil_img: Image.Image) -> list[float]:
        with torch.no_grad():
            tensor = self.preprocess(pil_img).unsqueeze(0)
            feat = self.clip_model.encode_image(tensor)
            feat /= feat.norm(dim=-1, keepdim=True)
            return feat.squeeze().cpu().numpy().astype(np.float32).tolist()

    def embed_text(self, text: str) -> list[float]:
        expanded = expand_query(text)
        prompts = []
        for term in expanded[:3]:
            prompts.extend([f"a photo of a {term}", f"a surveillance shot of {term}", term])
        with torch.no_grad():
            tokens = self.tokenizer(prompts)
            feat = self.clip_model.encode_text(tokens)
            feat /= feat.norm(dim=-1, keepdim=True)
            feat = feat.mean(dim=0, keepdim=True)
            feat /= feat.norm(dim=-1, keepdim=True)
            return feat.squeeze().cpu().numpy().astype(np.float32).tolist()

    def get_indexed_classes(self, video_path: str = None) -> list[str]:
        if not self.table_exists():
            return []
        tbl = self.db.open_table(self.table_name)
        df = tbl.to_pandas()
        if df.empty:
            return []
        if video_path:
            df = df[df["video_path"] == video_path]
        return sorted(df["class_name"].dropna().unique().tolist())

    def get_all_tracklets(self, video_path: str = None) -> list[dict]:
        """Returns all unique indexed tracklets, optionally scoped to video_path."""
        if not self.table_exists():
            return []
        tbl = self.db.open_table(self.table_name)
        df = tbl.to_pandas()
        if df.empty:
            return []
        if video_path:
            df = df[df["video_path"] == video_path]
        df = df.drop_duplicates(subset=["video_path", "track_id", "start_ts"])
        df = df.sort_values(by="start_ts", ascending=True)
        return df.to_dict(orient="records")

    def search_lake(
        self,
        query: str,
        limit: int = 6,
        min_dur: float = 0.0,
        video_path: str = None,
        min_relevance: float = 50.0,
    ) -> list[dict]:
        if not self.table_exists():
            return []

        tbl = self.db.open_table(self.table_name)
        q_vec = self.embed_text(query)
        search_q = tbl.search(q_vec).metric("cosine").limit(max(limit * 4, 30))

        filters = []
        if min_dur > 0:
            filters.append(f"duration_sec >= {min_dur}")
        if video_path:
            safe_path = video_path.replace("'", "''")
            filters.append(f"video_path = '{safe_path}'")

        if filters:
            search_q = search_q.where(" AND ".join(filters))

        df = search_q.to_pandas()
        if df.empty:
            return []

        # Convert cosine distance to raw cosine similarity
        if "_distance" in df.columns:
            df["raw_similarity"] = (1.0 - df["_distance"]).round(4)
        else:
            df["raw_similarity"] = 1.0

        # Calculate calibrated hybrid relevance score (0-100%)
        df["relevance_score"] = df.apply(
            lambda r: calculate_relevance_score(float(r["raw_similarity"]), str(r["class_name"]), query),
            axis=1,
        )

        # Filter strictly by minimum relevance percentage (e.g. >= 50%)
        df = df[df["relevance_score"] >= min_relevance]
        if df.empty:
            return []

        df = df.sort_values(by="relevance_score", ascending=False).head(limit)
        return df.to_dict(orient="records")

    def ingest_gated_frames(self, video_path: str, active_frames: list, camera_id="CAM_01") -> int:
        tracklets = {}

        for item in active_frames:
            frame = item["raw_frame"]
            ts = item["timestamp_sec"]
            h, w, _ = frame.shape

            # 1. Run YOLO + ByteTrack on Apple Neural Engine
            results = self.detector.track(frame, persist=True, verbose=False, conf=0.30)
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

            video_stem = Path(video_path).stem
            crop_filename = f"{video_stem}_{camera_id}_track_{tid}_{int(t['start_ts']*10)}.jpg"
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
            if self.table_exists():
                tbl = self.db.open_table(self.table_name)
                tbl.add(records)
            else:
                self.db.create_table(self.table_name, data=records)

        return len(records)

    def ingest_video_direct(self, video_path: str, camera_id="CAM_01", sample_fps: int = 5) -> tuple[int, dict]:
        """Fast direct ingestion: samples frames at sample_fps directly from the video.
        Bypasses slow per-pixel MOG2 re-encoding, indexing in 1-2 seconds."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / max(1.0, video_fps)

        step = max(1, int(round(video_fps / sample_fps)))
        tracklets = {}
        frame_idx = 0
        sampled_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                sampled_count += 1
                ts = round(frame_idx / video_fps, 2)
                results = self.detector.track(frame, persist=True, verbose=False, conf=0.30)
                if results and results[0].boxes is not None and results[0].boxes.id is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                    track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                    clss = results[0].boxes.cls.cpu().numpy().astype(int)

                    for box, tid, cls_id in zip(boxes, track_ids, clss):
                        x1, y1, x2, y2 = box
                        cls_name = self.detector.names[cls_id]
                        self._update_tracklet(
                            tracklets, int(tid), camera_id, cls_name, ts, frame, (x1, y1, x2, y2), video_path
                        )

            frame_idx += 1

        cap.release()

        # Persist unique Object Tubes into LanceDB
        records = []
        for tid, t in tracklets.items():
            crop_bgr = t["best_crop"]
            ch, cw = crop_bgr.shape[:2]
            scale = min(384 / max(1, cw), 384 / max(1, ch), 1.0)
            if scale < 1.0:
                crop_bgr = cv2.resize(crop_bgr, (int(cw * scale), int(ch * scale)))

            video_stem = Path(video_path).stem
            crop_filename = f"{video_stem}_{camera_id}_track_{tid}_{int(t['start_ts']*10)}.jpg"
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
            if self.table_exists():
                tbl = self.db.open_table(self.table_name)
                tbl.add(records)
            else:
                self.db.create_table(self.table_name, data=records)

        stats = {
            "total_frames": frame_idx,
            "sampled_frames": sampled_count,
            "duration_sec": round(duration_sec, 2),
            "num_tracklets": len(records),
            "video_path": video_path
        }
        return len(records), stats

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

