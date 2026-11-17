"""
video_snippet_generator.py
High-Performance Surveillance-Grade Video Snippet & Thumbnail Generator for conntour.

Features:
1. Surveillance-grade bounding box rendering (clean emerald #10b981 or crisp alert red #ef4444)
   with high-tech corner brackets and label badges (e.g. "[95% match]").
2. Deterministic MD5 caching: instant returns for already-generated clips and frames.
3. Ultra-compatible web MP4 encoding (libx264, yuv420p, +faststart) for seamless HTML5 / Streamlit playback.
4. Piped streaming to FFmpeg for high-speed, zero-intermediate-disk rendering.
5. High-resolution 16:9 thumbnail generation with letterbox/pillarbox preservation.
6. Robust fallbacks (cv2.VideoWriter + transcode) if FFmpeg direct pipe is unavailable.
"""

import os
import sys
import time
import json
import uuid
import shutil
import hashlib
import logging
import subprocess
from pathlib import Path
from typing import Union, Tuple, List, Optional, Any, Dict

import cv2
import numpy as np

logger = logging.getLogger("conntour.snippet_generator")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [SnippetGen] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# ── COLOR PALETTE (Surveillance HUD Aesthetic) ─────────────────────────────────
# Emerald #10b981 (BGR: 129, 185, 16)
COLOR_EMERALD_BGR = (129, 185, 16)
# Alert Red #ef4444 (BGR: 68, 68, 239)
COLOR_ALERT_RED_BGR = (68, 68, 239)
# Warning Amber #f59e0b (BGR: 11, 158, 245)
COLOR_WARNING_AMBER_BGR = (11, 158, 245)
# Slate Canvas Dark #0f172a (BGR: 42, 23, 15)
COLOR_CANVAS_DARK_BGR = (42, 23, 15)

ALERT_KEYWORDS = {
    "threat", "gun", "gunshot", "weapon", "knife", "pistol", "rifle",
    "hazard", "fire", "smoke", "flame", "burn",
    "intrusion", "trespassing", "breach", "perimeter",
    "robbery", "theft", "stealing", "burglar", "assault", "fight", "violence",
    "danger", "alarm", "emergency"
}

WARNING_KEYWORDS = {
    "suspicious", "loitering", "unauthorized", "warning", "caution", "anomaly"
}


def hex_to_bgr(hex_code: str) -> Tuple[int, int, int]:
    """Converts a hex color code (#rrggbb or rrggbb) to BGR tuple."""
    clean = hex_code.lstrip("#")
    if len(clean) == 3:
        clean = "".join([c * 2 for c in clean])
    rgb = tuple(int(clean[i : i + 2], 16) for i in (0, 2, 4))
    return (rgb[2], rgb[1], rgb[0])


def resolve_box_color(box_color: Union[str, Tuple[int, int, int], None], label: str = "") -> Tuple[int, int, int]:
    """Resolves bounding box BGR color based on explicit parameter or label context."""
    if box_color is not None:
        if isinstance(box_color, (tuple, list)) and len(box_color) == 3:
            return (int(box_color[0]), int(box_color[1]), int(box_color[2]))
        if isinstance(box_color, str):
            s = box_color.strip().lower()
            if s in ("emerald", "green"):
                return COLOR_EMERALD_BGR
            if s in ("red", "alert", "crimson"):
                return COLOR_ALERT_RED_BGR
            if s in ("amber", "yellow", "warning"):
                return COLOR_WARNING_AMBER_BGR
            if s.startswith("#"):
                try:
                    return hex_to_bgr(s)
                except Exception:
                    pass

    # Contextual auto-detection from label
    lbl = (label or "").lower()
    for kw in ALERT_KEYWORDS:
        if kw in lbl:
            return COLOR_ALERT_RED_BGR
    for kw in WARNING_KEYWORDS:
        if kw in lbl:
            return COLOR_WARNING_AMBER_BGR

    # Default: Clean surveillance emerald
    return COLOR_EMERALD_BGR


def find_ffmpeg() -> Optional[str]:
    """Finds the ffmpeg executable in PATH or standard system locations."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    for candidate in [
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
    ]:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def get_video_metadata(video_path: str) -> dict:
    """Extracts width, height, fps, total frames, and duration from video."""
    meta = {
        "width": 640,
        "height": 480,
        "fps": 30.0,
        "total_frames": 0,
        "duration": 0.0,
        "valid": False,
    }
    if not video_path or not os.path.exists(video_path):
        return meta

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return meta

    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0 or fps > 240:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total_frames / fps if (fps > 0 and total_frames > 0) else 0.0

        meta.update({
            "width": w,
            "height": h,
            "fps": fps,
            "total_frames": total_frames,
            "duration": duration,
            "valid": True,
        })
    finally:
        cap.release()

    return meta


def draw_surveillance_box(
    frame: np.ndarray,
    bbox: Union[list, tuple, np.ndarray, None],
    label: str = "",
    match_pct: Optional[int] = 95,
    box_color: Union[str, Tuple[int, int, int], None] = None,
) -> np.ndarray:
    """Draws a surveillance-grade bounding box with HUD corner brackets and label badge."""
    if frame is None or bbox is None:
        return frame

    # Normalize bbox coordinates
    try:
        # Check if list of bboxes was passed
        if isinstance(bbox, (list, tuple)) and len(bbox) > 0 and isinstance(bbox[0], (list, tuple)):
            for b in bbox:
                frame = draw_surveillance_box(frame, b, label, match_pct, box_color)
            return frame

        coords = [float(c) for c in bbox]
        if len(coords) < 4:
            return frame
    except (TypeError, ValueError):
        return frame

    h, w = frame.shape[:2]

    # Handle normalized [0, 1] coordinates
    if all(0.0 <= c <= 1.0 for c in coords) and any(c > 0 for c in coords):
        x1 = int(round(coords[0] * w))
        y1 = int(round(coords[1] * h))
        x2 = int(round(coords[2] * w))
        y2 = int(round(coords[3] * h))
    else:
        x1 = int(round(coords[0]))
        y1 = int(round(coords[1]))
        x2 = int(round(coords[2]))
        y2 = int(round(coords[3]))

    # Ensure x1 < x2 and y1 < y2
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)

    # Clamp to frame boundary
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w - 1, x2))
    y2 = max(0, min(h - 1, y2))

    box_w = x2 - x1
    box_h = y2 - y1
    if box_w < 3 or box_h < 3:
        return frame

    color = resolve_box_color(box_color, label)
    stroke_thickness = 2 if w < 1200 else 3
    corner_thickness = stroke_thickness + 1

    # 1. Primary bounding stroke
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, stroke_thickness, cv2.LINE_AA)

    # 2. Modern surveillance HUD corner brackets
    corner_len = max(6, min(24, int(min(box_w, box_h) * 0.25)))
    # Top-Left
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, corner_thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, corner_thickness, cv2.LINE_AA)
    # Top-Right
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, corner_thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, corner_thickness, cv2.LINE_AA)
    # Bottom-Left
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, corner_thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, corner_thickness, cv2.LINE_AA)
    # Bottom-Right
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, corner_thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, corner_thickness, cv2.LINE_AA)

    # 3. Label badge
    badge_text = ""
    clean_label = (label or "").strip()
    if match_pct is not None:
        pct_val = int(round(float(match_pct)))
        if clean_label:
            if "%" in clean_label or "match" in clean_label.lower():
                badge_text = clean_label
            else:
                badge_text = f"{clean_label} [{pct_val}% match]"
        else:
            badge_text = f"[{pct_val}% match]"
    elif clean_label:
        badge_text = clean_label

    if badge_text:
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = max(0.35, min(0.65, w / 720.0 * 0.45))
        text_thick = 1 if w < 1200 else 2
        (tw, th), baseline = cv2.getTextSize(badge_text, font, font_scale, text_thick)

        pad_x = 6
        pad_y = 4
        badge_w = tw + 2 * pad_x
        badge_h = th + 2 * pad_y

        # Badge position: default just above y1
        bx1 = x1
        by2 = y1 - 2
        by1 = by2 - badge_h
        bx2 = bx1 + badge_w

        # If too close to the top frame edge, flip badge inside top of box
        if by1 < 0:
            by1 = y1 + 2
            by2 = by1 + badge_h

        # Prevent horizontal overflow
        if bx2 >= w:
            bx1 = max(0, w - badge_w - 2)
            bx2 = min(w - 1, bx1 + badge_w)

        # Draw solid badge background with white text
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, cv2.FILLED)
        text_origin = (bx1 + pad_x, by2 - pad_y - baseline // 2)
        cv2.putText(
            frame,
            badge_text,
            text_origin,
            font,
            font_scale,
            (255, 255, 255),
            text_thick,
            cv2.LINE_AA,
        )

    return frame


class OpticalFlowBoxTracker:
    """
    Dynamic Optical Flow Tracker using Lucas-Kanade pyramid tracking.
    Extracts Shi-Tomasi feature points inside the target bounding box and tracks
    frame-to-frame displacement using median filtering and velocity clamping.
    Guarantees the bounding box smoothly glides and tracks moving objects across all frames.
    """
    def __init__(self, out_w: int, out_h: int):
        self.out_w = out_w
        self.out_h = out_h
        self.curr_box: Optional[List[float]] = None
        self.prev_gray: Optional[np.ndarray] = None
        self.pts: Optional[np.ndarray] = None

    def reset(self, initial_box: Union[List[float], Tuple[float, ...]], gray_frame: np.ndarray):
        """Initializes or re-seeds tracking on a new bounding box."""
        c = [float(v) for v in initial_box[:4]]
        if max(c) <= 1.0:
            x1 = c[0] * self.out_w
            y1 = c[1] * self.out_h
            x2 = c[2] * self.out_w
            y2 = c[3] * self.out_h
        else:
            x1, y1, x2, y2 = c[0], c[1], c[2], c[3]

        x1 = max(0.0, min(float(self.out_w - 10), x1))
        y1 = max(0.0, min(float(self.out_h - 10), y1))
        x2 = max(x1 + 10.0, min(float(self.out_w), x2))
        y2 = max(y1 + 10.0, min(float(self.out_h), y2))

        self.curr_box = [x1, y1, x2, y2]
        self.prev_gray = gray_frame.copy()
        self.pts = self._extract_features(gray_frame, self.curr_box)

    def _extract_features(self, gray_img: np.ndarray, box: List[float]) -> np.ndarray:
        """Extracts Shi-Tomasi corner features inside bounding box with reliable fallback grid."""
        bx1 = max(0, min(self.out_w - 6, int(round(box[0]))))
        by1 = max(0, min(self.out_h - 6, int(round(box[1]))))
        bx2 = max(bx1 + 6, min(self.out_w, int(round(box[2]))))
        by2 = max(by1 + 6, min(self.out_h, int(round(box[3]))))

        mask = np.zeros_like(gray_img, dtype=np.uint8)
        mask[by1:by2, bx1:bx2] = 255
        pts = cv2.goodFeaturesToTrack(
            gray_img,
            mask=mask,
            maxCorners=45,
            qualityLevel=0.03,
            minDistance=5,
        )
        if pts is None or len(pts) < 4:
            pts = cv2.goodFeaturesToTrack(
                gray_img,
                mask=mask,
                maxCorners=45,
                qualityLevel=0.01,
                minDistance=3,
            )
        if pts is None or len(pts) < 4:
            gx = np.linspace(bx1 + 3, bx2 - 3, 4)
            gy = np.linspace(by1 + 3, by2 - 3, 4)
            pts = np.array([[[float(x), float(y)]] for x in gx for y in gy], dtype=np.float32)
        return pts

    def update(self, curr_gray: np.ndarray) -> List[float]:
        """Calculates frame-to-frame displacement via Lucas-Kanade and glides bounding box."""
        if self.curr_box is None:
            self.curr_box = [0.2 * self.out_w, 0.2 * self.out_h, 0.8 * self.out_w, 0.8 * self.out_h]
            self.prev_gray = curr_gray.copy()
            self.pts = self._extract_features(curr_gray, self.curr_box)
            return self.curr_box

        if self.prev_gray is not None and self.pts is not None and len(self.pts) >= 4:
            curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray,
                curr_gray,
                self.pts,
                None,
                winSize=(15, 15),
                maxLevel=2,
            )
            if curr_pts is not None and status is not None:
                good_prev = self.pts[status == 1]
                good_curr = curr_pts[status == 1]
                if len(good_curr) >= 4:
                    displacements = good_curr - good_prev
                    dx = float(np.median(displacements[:, 0]))
                    dy = float(np.median(displacements[:, 1]))
                    # Clamp median displacement to [-12, 12] px/frame to prevent erratic jumps
                    dx = max(-12.0, min(12.0, dy))
                    dy = max(-12.0, min(12.0, dy))

                    box_w = self.curr_box[2] - self.curr_box[0]
                    box_h = self.curr_box[3] - self.curr_box[1]
                    nx1 = max(0.0, min(float(self.out_w - box_w), self.curr_box[0] + dx))
                    ny1 = max(0.0, min(float(self.out_h - box_h), self.curr_box[1] + dy))
                    nx2 = nx1 + box_w
                    ny2 = ny1 + box_h
                    self.curr_box = [nx1, ny1, nx2, ny2]

                    # Filter points that remain inside the updated box
                    in_box = (
                        (good_curr[:, 0] >= nx1) & (good_curr[:, 0] <= nx2) &
                        (good_curr[:, 1] >= ny1) & (good_curr[:, 1] <= ny2)
                    )
                    tracked = good_curr[in_box].reshape(-1, 1, 2)
                    if len(tracked) >= 4:
                        self.pts = tracked
                    else:
                        self.pts = self._extract_features(curr_gray, self.curr_box)
                else:
                    self.pts = self._extract_features(curr_gray, self.curr_box)
            else:
                self.pts = self._extract_features(curr_gray, self.curr_box)
        else:
            self.pts = self._extract_features(curr_gray, self.curr_box)

        self.prev_gray = curr_gray.copy()
        return self.curr_box


def generate_bounded_video_clip(
    video_path: str,
    start_ts: float,
    end_ts: float,
    bbox: Union[list, tuple, None] = None,
    label: str = "",
    match_pct: int = 95,
    output_dir: str = "./thumbnails",
    pad_sec: float = 0.5,
    box_color: Union[str, Tuple[int, int, int], None] = None,
    bbox_timeline: Optional[List[Dict[str, Any]]] = None,
    max_duration: Optional[float] = None,
) -> str:
    """Extracts a subclip between start_ts and end_ts, draws surveillance bounding box

    and badge if provided, encodes into web-compatible MP4 with permanent deterministic caching.
    Supports temporal merging: if `bbox_timeline` is provided, bounding boxes are only drawn
    during active intervals, leaving gaps between merged events clean without bounding boxes.

    Returns:
        Path to cached MP4 file on disk, or empty string on failure.
    """
    if not video_path:
        return ""
    if not os.path.exists(video_path):
        vname = Path(video_path).name
        for alt_dir in ["sample_videos_demo", "demo_videos_hq", "uploaded_videos"]:
            alt_p = os.path.join(alt_dir, vname)
            if os.path.exists(alt_p):
                video_path = alt_p
                break
    if not os.path.exists(video_path):
        logger.warning(f"Video file not found: {video_path}")
        return ""

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = get_video_metadata(video_path)
    if not meta["valid"]:
        logger.warning(f"Invalid video metadata for {video_path}")
        return ""

    src_w = meta["width"]
    src_h = meta["height"]
    src_fps = meta["fps"]
    video_dur = meta["duration"] if meta["duration"] > 0 else 99999.0

    # Timing calculations with optional ±pad_sec, clamped to video duration and max_duration if specified
    clip_start = max(0.0, float(start_ts) - float(pad_sec))
    clip_end = min(video_dur, float(end_ts) + float(pad_sec))
    if clip_end <= clip_start:
        clip_end = min(video_dur, clip_start + 1.0)
    if max_duration is not None and (clip_end - clip_start) > float(max_duration):
        clip_end = min(video_dur, clip_start + float(max_duration))
    duration = max(0.2, clip_end - clip_start)

    # Deterministic MD5 cache key
    has_bbox = bbox is not None and len(bbox) >= 4 and any(float(v) > 0 for v in bbox[:4])
    norm_bbox = tuple(round(float(c), 3) for c in bbox[:4]) if has_bbox else None
    has_timeline = bool(bbox_timeline and len(bbox_timeline) > 0)
    tl_str = json.dumps(bbox_timeline, sort_keys=True) if has_timeline else "notimeline"
    md_str = f"maxdur_{max_duration:.2f}" if max_duration is not None else "fullwin"
    cache_string = (
        f"{os.path.abspath(video_path)}:"
        f"{clip_start:.2f}:{clip_end:.2f}:"
        f"{norm_bbox}:{label.strip()}:{match_pct}:{box_color}:{tl_str}:{md_str}:fullwin_v3"
    )
    cache_hash = hashlib.md5(cache_string.encode("utf-8")).hexdigest()[:16]
    out_path = out_dir / f"clip_{cache_hash}.mp4"

    # Permanent cache check: return immediately without re-rendering if on disk
    if out_path.exists() and out_path.stat().st_size > 1024:
        return str(out_path)

    temp_id = f"{os.getpid()}_{uuid.uuid4().hex[:6]}"
    temp_out_path = out_dir / f"tmp_clip_{cache_hash}_{temp_id}.mp4"
    ffmpeg_bin = find_ffmpeg()
    should_draw = has_bbox or has_timeline

    # ─────────────────────────────────────────────────────────────────────────
    # CASE 1: No bounding box -> High-speed direct trim with faststart
    # ─────────────────────────────────────────────────────────────────────────
    if not should_draw and ffmpeg_bin:
        try:
            cmd = [
                ffmpeg_bin, "-y",
                "-ss", f"{clip_start:.3f}",
                "-t", f"{duration:.3f}",
                "-i", video_path,
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "22",
                "-pix_fmt", "yuv420p",
                "-map", "0:v:0",
                "-map", "0:a?",
                "-c:a", "aac",
                "-b:a", "128k",
                "-movflags", "+faststart",
                str(temp_out_path),
            ]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=max(60, int(duration * 2)))
            if res.returncode == 0 and temp_out_path.exists() and temp_out_path.stat().st_size > 0:
                os.replace(temp_out_path, out_path)
                return str(out_path)
        except Exception as e:
            logger.warning(f"Fast ffmpeg trim failed: {e}. Falling back to frame reader.")

    # ─────────────────────────────────────────────────────────────────────────
    # CASE 2: Bounded clip rendering (streaming raw frames to FFmpeg)
    # ─────────────────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return ""

    try:
        # Ensure even width and height for yuv420p
        out_w = src_w if src_w % 2 == 0 else src_w + 1
        out_h = src_h if src_h % 2 == 0 else src_h + 1

        start_frame = max(0, int(clip_start * src_fps))
        end_frame = max(start_frame + 1, int(clip_end * src_fps))
        total_frames_to_write = end_frame - start_frame + 1

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        rendered_successfully = False

        if ffmpeg_bin:
            # Primary: Pipe raw frames directly to ffmpeg with source audio mapping
            cmd_pipe = [
                ffmpeg_bin, "-y",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-s", f"{out_w}x{out_h}",
                "-pix_fmt", "bgr24",
                "-r", f"{src_fps:.3f}",
                "-i", "-",
                "-ss", f"{clip_start:.3f}",
                "-t", f"{duration:.3f}",
                "-i", video_path,
                "-map", "0:v:0",
                "-map", "1:a?",
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "22",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "128k",
                "-movflags", "+faststart",
                str(temp_out_path),
            ]

            proc = None
            tracker = OpticalFlowBoxTracker(out_w, out_h)
            active_interval_id = -1
            try:
                proc = subprocess.Popen(
                    cmd_pipe,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                for frame_idx in range(total_frames_to_write):
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    if frame.shape[1] != out_w or frame.shape[0] != out_h:
                        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                    curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    frame_ts = clip_start + (frame_idx / max(1.0, src_fps))

                    if has_timeline:
                        matched_interval = None
                        matched_idx = -1
                        for idx, interval in enumerate(bbox_timeline):
                            i_start = float(interval.get("start_ts", 0.0))
                            i_end = float(interval.get("end_ts", 0.0))
                            if i_start <= frame_ts <= i_end:
                                matched_interval = interval
                                matched_idx = idx
                                break

                        if matched_interval is not None:
                            if active_interval_id != matched_idx:
                                active_interval_id = matched_idx
                                int_box = matched_interval.get("bbox") or bbox or [0.2, 0.2, 0.8, 0.8]
                                tracker.reset(int_box, curr_gray)
                                box_to_draw = tracker.curr_box
                            else:
                                box_to_draw = tracker.update(curr_gray)

                            int_label = matched_interval.get("label", label)
                            int_match = matched_interval.get("match_pct", match_pct)
                            int_color = matched_interval.get("box_color") or matched_interval.get("color") or box_color
                            frame = draw_surveillance_box(
                                frame, box_to_draw, label=int_label, match_pct=int_match, box_color=int_color
                            )
                        else:
                            active_interval_id = -1
                            tracker.curr_box = None
                    elif has_bbox:
                        if frame_idx == 0 or tracker.curr_box is None:
                            tracker.reset(bbox, curr_gray)
                            box_to_draw = tracker.curr_box
                        else:
                            box_to_draw = tracker.update(curr_gray)

                        frame = draw_surveillance_box(
                            frame, box_to_draw, label=label, match_pct=match_pct, box_color=box_color
                        )

                    proc.stdin.write(frame.tobytes())

                proc.stdin.close()
                proc.wait(timeout=max(60, int(duration * 2)))
                if proc.returncode == 0 and temp_out_path.exists() and temp_out_path.stat().st_size > 0:
                    rendered_successfully = True
            except Exception as pe:
                logger.warning(f"FFmpeg audio-mapped pipe error: {pe}. Trying video-only pipe...")
                if proc:
                    try:
                        proc.kill()
                    except Exception:
                        pass

            # Fallback 1: Pipe video-only without audio mapping
            if not rendered_successfully:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                tracker = OpticalFlowBoxTracker(out_w, out_h)
                active_interval_id = -1
                cmd_pipe_video = [
                    ffmpeg_bin, "-y",
                    "-f", "rawvideo",
                    "-vcodec", "rawvideo",
                    "-s", f"{out_w}x{out_h}",
                    "-pix_fmt", "bgr24",
                    "-r", f"{src_fps:.3f}",
                    "-i", "-",
                    "-c:v", "libx264",
                    "-preset", "fast",
                    "-crf", "22",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(temp_out_path),
                ]
                try:
                    proc2 = subprocess.Popen(
                        cmd_pipe_video,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                    )
                    for frame_idx in range(total_frames_to_write):
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            break
                        if frame.shape[1] != out_w or frame.shape[0] != out_h:
                            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        frame_ts = clip_start + (frame_idx / max(1.0, src_fps))

                        if has_timeline:
                            matched_interval = None
                            matched_idx = -1
                            for idx, interval in enumerate(bbox_timeline):
                                i_start = float(interval.get("start_ts", 0.0))
                                i_end = float(interval.get("end_ts", 0.0))
                                if i_start <= frame_ts <= i_end:
                                    matched_interval = interval
                                    matched_idx = idx
                                    break

                            if matched_interval is not None:
                                if active_interval_id != matched_idx:
                                    active_interval_id = matched_idx
                                    int_box = matched_interval.get("bbox") or bbox or [0.2, 0.2, 0.8, 0.8]
                                    tracker.reset(int_box, curr_gray)
                                    box_to_draw = tracker.curr_box
                                else:
                                    box_to_draw = tracker.update(curr_gray)

                                int_label = matched_interval.get("label", label)
                                int_match = matched_interval.get("match_pct", match_pct)
                                int_color = matched_interval.get("box_color") or matched_interval.get("color") or box_color
                                frame = draw_surveillance_box(
                                    frame, box_to_draw, label=int_label, match_pct=int_match, box_color=int_color
                                )
                            else:
                                active_interval_id = -1
                                tracker.curr_box = None
                        elif has_bbox:
                            if frame_idx == 0 or tracker.curr_box is None:
                                tracker.reset(bbox, curr_gray)
                                box_to_draw = tracker.curr_box
                            else:
                                box_to_draw = tracker.update(curr_gray)

                            frame = draw_surveillance_box(
                                frame, box_to_draw, label=label, match_pct=match_pct, box_color=box_color
                            )

                        proc2.stdin.write(frame.tobytes())
                    proc2.stdin.close()
                    proc2.wait(timeout=max(60, int(duration * 2)))
                    if proc2.returncode == 0 and temp_out_path.exists() and temp_out_path.stat().st_size > 0:
                        rendered_successfully = True
                except Exception as pe2:
                    logger.warning(f"Video-only pipe error: {pe2}")

        # Fallback 2: cv2.VideoWriter + optional transcode
        if not rendered_successfully:
            logger.info("Using cv2.VideoWriter fallback for clip encoding...")
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            tracker = OpticalFlowBoxTracker(out_w, out_h)
            active_interval_id = -1
            raw_tmp = out_dir / f"raw_tmp_{temp_id}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(raw_tmp), fourcc, src_fps, (out_w, out_h))
            try:
                for frame_idx in range(total_frames_to_write):
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    if frame.shape[1] != out_w or frame.shape[0] != out_h:
                        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                    curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    frame_ts = clip_start + (frame_idx / max(1.0, src_fps))

                    if has_timeline:
                        matched_interval = None
                        matched_idx = -1
                        for idx, interval in enumerate(bbox_timeline):
                            i_start = float(interval.get("start_ts", 0.0))
                            i_end = float(interval.get("end_ts", 0.0))
                            if i_start <= frame_ts <= i_end:
                                matched_interval = interval
                                matched_idx = idx
                                break

                        if matched_interval is not None:
                            if active_interval_id != matched_idx:
                                active_interval_id = matched_idx
                                int_box = matched_interval.get("bbox") or bbox or [0.2, 0.2, 0.8, 0.8]
                                tracker.reset(int_box, curr_gray)
                                box_to_draw = tracker.curr_box
                            else:
                                box_to_draw = tracker.update(curr_gray)

                            int_label = matched_interval.get("label", label)
                            int_match = matched_interval.get("match_pct", match_pct)
                            int_color = matched_interval.get("box_color") or matched_interval.get("color") or box_color
                            frame = draw_surveillance_box(
                                frame, box_to_draw, label=int_label, match_pct=int_match, box_color=int_color
                            )
                        else:
                            active_interval_id = -1
                            tracker.curr_box = None
                    elif has_bbox:
                        if frame_idx == 0 or tracker.curr_box is None:
                            tracker.reset(bbox, curr_gray)
                            box_to_draw = tracker.curr_box
                        else:
                            box_to_draw = tracker.update(curr_gray)

                        frame = draw_surveillance_box(
                            frame, box_to_draw, label=label, match_pct=match_pct, box_color=box_color
                        )

                    writer.write(frame)
            finally:
                writer.release()

            if raw_tmp.exists() and raw_tmp.stat().st_size > 0:
                if ffmpeg_bin:
                    # Transcode to web MP4 (h264 + yuv420p + faststart)
                    trans_cmd = [
                        ffmpeg_bin, "-y",
                        "-i", str(raw_tmp),
                        "-c:v", "libx264",
                        "-preset", "fast",
                        "-crf", "22",
                        "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart",
                        str(temp_out_path),
                    ]
                    subprocess.run(trans_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    try:
                        raw_tmp.unlink()
                    except Exception:
                        pass
                    if temp_out_path.exists() and temp_out_path.stat().st_size > 0:
                        rendered_successfully = True
                else:
                    os.replace(raw_tmp, temp_out_path)
                    rendered_successfully = True

        if rendered_successfully and temp_out_path.exists() and temp_out_path.stat().st_size > 0:
            os.replace(temp_out_path, out_path)
            return str(out_path)

    finally:
        cap.release()
        if temp_out_path.exists():
            try:
                temp_out_path.unlink()
            except Exception:
                pass

    return ""


def generate_bounded_frame(
    video_path: str,
    timestamp: float,
    bbox: Union[list, tuple, None] = None,
    label: str = "",
    match_pct: int = 95,
    output_dir: str = "./thumbnails",
    box_color: Union[str, Tuple[int, int, int], None] = None,
    target_width: int = 1280,
    target_height: int = 720,
) -> str:
    """Generates a high-resolution 16:9 thumbnail at the specified timestamp with

    the surveillance bounding box and label badge drawn cleanly.

    Returns:
        Path to cached JPEG image file on disk, or empty string on failure.
    """
    if not video_path:
        return ""
    if not os.path.exists(video_path):
        vname = Path(video_path).name
        for alt_dir in ["sample_videos_demo", "demo_videos_hq", "uploaded_videos"]:
            alt_p = os.path.join(alt_dir, vname)
            if os.path.exists(alt_p):
                video_path = alt_p
                break
    if not os.path.exists(video_path):
        logger.warning(f"Video file not found: {video_path}")
        return ""

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    has_bbox = bbox is not None and len(bbox) >= 4 and any(float(v) > 0 for v in bbox[:4])
    norm_bbox = tuple(round(float(c), 3) for c in bbox[:4]) if has_bbox else None
    cache_string = (
        f"{os.path.abspath(video_path)}:"
        f"{float(timestamp):.2f}:"
        f"{norm_bbox}:{label.strip()}:{match_pct}:{box_color}:{target_width}x{target_height}"
    )
    cache_hash = hashlib.md5(cache_string.encode("utf-8")).hexdigest()[:16]
    out_path = out_dir / f"frame_{cache_hash}.jpg"

    # Permanent cache check
    if out_path.exists() and out_path.stat().st_size > 512:
        return str(out_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return ""

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_frame = max(0, min(total_frames - 1, int(round(float(timestamp) * fps))))

        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        if not ret or frame is None:
            # Fallback to frame 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()

        if not ret or frame is None:
            return ""

        # 1. Draw bounding box on native frame
        if has_bbox:
            frame = draw_surveillance_box(
                frame, bbox, label=label, match_pct=match_pct, box_color=box_color
            )

        # 2. Scale & fit into target 16:9 canvas preserving original aspect ratio
        h, w = frame.shape[:2]
        canvas = np.full((target_height, target_width, 3), COLOR_CANVAS_DARK_BGR, dtype=np.uint8)

        scale = min(target_width / w, target_height / h)
        nw = int(round(w * scale))
        nh = int(round(h * scale))

        interp = cv2.INTER_CUBIC if nw > w else cv2.INTER_AREA
        resized = cv2.resize(frame, (nw, nh), interpolation=interp)

        ox = (target_width - nw) // 2
        oy = (target_height - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized

        temp_id = f"{os.getpid()}_{uuid.uuid4().hex[:6]}"
        temp_img_path = out_dir / f"tmp_frame_{cache_hash}_{temp_id}.jpg"
        cv2.imwrite(str(temp_img_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 93])

        if temp_img_path.exists() and temp_img_path.stat().st_size > 0:
            os.replace(temp_img_path, out_path)
            return str(out_path)

    finally:
        cap.release()

    return ""


def batch_generate_bounded_clips(
    items: List[dict],
    max_workers: int = 4,
    output_dir: str = "./thumbnails",
    max_duration: Optional[float] = None,
) -> List[str]:
    """Generates bounded video clips in parallel using ThreadPoolExecutor for high throughput."""
    from concurrent.futures import ThreadPoolExecutor

    def _worker(item):
        return generate_bounded_video_clip(
            video_path=item["video_path"],
            start_ts=item["start_ts"],
            end_ts=item["end_ts"],
            bbox=item.get("bbox"),
            label=item.get("label", ""),
            match_pct=item.get("match_pct", 95),
            output_dir=output_dir,
            pad_sec=item.get("pad_sec", 0.5),
            box_color=item.get("box_color"),
            bbox_timeline=item.get("bbox_timeline"),
            max_duration=item.get("max_duration", max_duration),
        )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(_worker, items))

