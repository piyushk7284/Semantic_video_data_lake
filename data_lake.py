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

    def embed_image(self, pil_img: Image.Image) -> list[float]:
        with torch.no_grad():
            tensor = self.preprocess(pil_img).unsqueeze(0)
            feat = self.clip_model.encode_image(tensor)
            feat /= feat.norm(dim=-1, keepdim=True)
            return feat.squeeze().cpu().numpy().astype(np.float32).tolist()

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

