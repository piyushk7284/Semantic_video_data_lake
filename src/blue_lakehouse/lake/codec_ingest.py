import os
import cv2
import av
import numpy as np
from pathlib import Path


class SemanticCodecM1:
    def __init__(self, input_source: str, output_dir: str = "./lake_videos"):
        self.input_source = input_source
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=25, detectShadows=False
        )
        self.persistent_bg = None
        # Smaller kernel: faster morphology with minimal quality loss
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def process_and_compress(self, output_filename="compressed_chunk.mp4", p_frame_gate_bytes=600):
        cap = cv2.VideoCapture(self.input_source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.input_source}")

        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_path = str(self.output_dir / output_filename)
        container = av.open(out_path, mode="w")

        # Try Apple Silicon Hardware HEVC first; fallback to libx264 if hardware encoder fails
        try:
            stream = container.add_stream("hevc_videotoolbox", rate=fps)
            stream.width = width
            stream.height = height
            stream.pix_fmt = "yuv420p"
            test_frame = av.VideoFrame.from_ndarray(np.zeros((height, width, 3), dtype=np.uint8), format="bgr24")
            list(stream.encode(test_frame))
        except Exception:
            container.close()
            container = av.open(out_path, mode="w")
            stream = container.add_stream("libx264", rate=fps)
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

            # 1. Foreground activity mask (single dilation pass for speed)
            fg_mask = self.bg_subtractor.apply(frame)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel)
            fg_mask = cv2.dilate(fg_mask, self.kernel, iterations=1)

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
        # Uncompressed size = what a raw BGR byte stream would occupy
        uncompressed_bytes = total_frames * width * height * 3
        stats = {
            "total_frames": total_frames,
            "gated_active_frames": len(active_frames_metadata),
            "orig_mb": round(orig_bytes / (1024 * 1024), 2),
            "comp_mb": round(comp_bytes / (1024 * 1024), 2),
            "uncompressed_mb": round(uncompressed_bytes / (1024 * 1024), 2),
            # reduction vs raw uncompressed frames — always positive
            "reduction_pct": round((1.0 - (comp_bytes / max(1, uncompressed_bytes))) * 100, 1),
            # size delta vs the input file (can be negative if input was already compressed)
            "vs_input_pct": round((1.0 - (comp_bytes / max(1, orig_bytes))) * 100, 1),
            "output_path": out_path
        }
        return stats, active_frames_metadata


# Alias for backward compatibility
BlueSemanticCodecM1 = SemanticCodecM1

