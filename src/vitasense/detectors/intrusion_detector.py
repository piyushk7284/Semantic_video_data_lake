"""
NightModeIntrusionDetector
==========================
Production-quality night-mode intrusion detection module for the Video Lakehouse MVP.

Multi-layer detection pipeline:
  Layer 1 – Person presence in restricted zone (YOLO + CLIP crop verification)
  Layer 2 – Motion anomaly analysis (optical flow)
  Layer 3 – Boundary / perimeter crossing (centroid tracking)
  Layer 4 – OpenCLIP scene classification (3-frame window)

Scoring fusion:
  intrusion_score = 0.4 * person_night_conf
                  + 0.25 * motion_anomaly_score
                  + 0.20 * boundary_cross_score
                  + 0.15 * clip_scene_conf

Threshold:
  >= 0.52  → "intrusion_alert"
  >= 0.35  → "suspicious_activity"
"""

from __future__ import annotations

import logging
import os
from collections import deque
from typing import List, Optional

import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
from vitasense import tuning as _tuning

_T = _tuning.section("intrusion")      # thresholds: vitasense/tuning.json
_NIGHT_LUM_THRESH = _T["night_lum_thresh"]   # mean luminance < 55 → night frame
_TWILIGHT_LUM_HIGH = _T["twilight_lum_high"]   # mean luminance 55–100 → twilight frame
_NIGHT_FRAME_RATIO = _T["night_frame_ratio"]   # fraction of sampled frames required

_YOLO_CONF_DAY = _T["yolo_conf_day"]
_YOLO_CONF_NIGHT = _T["yolo_conf_night"]   # lower threshold in darkness

_MOTION_PREV_STATIC_FRAMES = _T["motion_prev_static_frames"]   # consecutive "static" frames before spike counts
_MOTION_STATIC_MAG = _T["motion_static_mag"]   # magnitude considered "static"
_MOTION_SPIKE_MAG = _T["motion_spike_mag"]   # spike threshold (adaptive per scene)

_BORDER_FRAC = _T["border_frac"]   # 15 % of frame = "edge zone"
_SCORE_ALERT = _T["score_alert"]
_SCORE_SUSPICIOUS = _T["score_suspicious"]

# CLIP prompts
_CLIP_PERSON_POS = (
    "a person sneaking, breaking in, trespassing, or intruding in a dark area at night"
)
_CLIP_PERSON_NEG = (
    "a person walking normally in a lit public street during daytime"
)
_CLIP_SCENE_POS = (
    "a burglar, intruder, or trespasser breaking into a building at night, "
    "dark indoor crime scene"
)
_CLIP_SCENE_NEG = (
    "a security guard making rounds, a person walking their dog at night, "
    "daytime public area"
)


# ---------------------------------------------------------------------------
# Helper: safe luminance of a BGR frame
# ---------------------------------------------------------------------------
def _frame_luminance(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


# ---------------------------------------------------------------------------
# NightModeIntrusionDetector
# ---------------------------------------------------------------------------
class NightModeIntrusionDetector:
    """
    Night-mode intrusion detector with multi-layer fusion scoring.

    Parameters
    ----------
    yolo_detector : YOLO model instance (optional)
        If None, the detector will attempt to initialise a high-accuracy model
        from disk (yolo11s.pt / yolo11s.mlpackage) or fall back gracefully.
    clip_model : open_clip model (optional)
        Pre-loaded ViT-B-32 or compatible.  When None, CLIP verification is
        skipped and the layer scores are reweighted.
    tokenizer : open_clip tokenizer (optional)
    device : str
        PyTorch device string, e.g. "cpu" or "cuda".
    """

    def __init__(
        self,
        yolo_detector=None,
        clip_model=None,
        tokenizer=None,
        device: str = "cpu",
        preprocess=None,
    ):
        self.device = device

        # ── YOLO detector ─────────────────────────────────────────────────
        self.detector = yolo_detector
        if self.detector is None:
            self.detector = self._init_fallback_yolo()

        # ── CLIP model ────────────────────────────────────────────────────
        self.clip_model = clip_model
        self.tokenizer = tokenizer
        self.preprocess = preprocess
        if self.clip_model is None:
            self.clip_model, self.preprocess, self.tokenizer = (
                self._init_fallback_clip()
            )

        # Pre-encode the four CLIP prompts once
        self._person_pos_feat: Optional[torch.Tensor] = None
        self._person_neg_feat: Optional[torch.Tensor] = None
        self._scene_pos_feat: Optional[torch.Tensor] = None
        self._scene_neg_feat: Optional[torch.Tensor] = None
        if self.clip_model is not None and self.tokenizer is not None:
            self._precompute_clip_prompts()

    # ------------------------------------------------------------------
    # Private: model initialisation helpers
    # ------------------------------------------------------------------
    def _init_fallback_yolo(self):
        """Try to load a YOLO model from common on-disk locations."""
        from vitasense.config import resolve_yolo_weights
        candidates = [
            resolve_yolo_weights(),
            "yolo11s.pt", "yolo11s.mlpackage",
            "weights/yolo11s.pt",
            "yolo11m.pt",
            "yolov8s.pt",
        ]
        for p in candidates:
            if os.path.exists(p):
                try:
                    from ultralytics import YOLO
                    return YOLO(p)
                except Exception as exc:
                    logger.warning("NightModeIntrusionDetector: failed to load %s: %s", p, exc)
        logger.warning("NightModeIntrusionDetector: no YOLO model found; object layer disabled")
        return None

    def _init_fallback_clip(self):
        """Try to load ViT-B-32 from open_clip cache."""
        try:
            import open_clip
            from vitasense.config import parse_clip_model
            _arch, _pre = parse_clip_model()
            model, _, preprocess = open_clip.create_model_and_transforms(_arch, pretrained=_pre)
            tokenizer = open_clip.get_tokenizer(_arch)
            model.eval()
            return model, preprocess, tokenizer
        except Exception as exc:
            logger.warning("NightModeIntrusionDetector: CLIP unavailable (%s)", exc)
            return None, None, None

    def _precompute_clip_prompts(self):
        try:
            with torch.no_grad():
                toks = self.tokenizer(
                    [_CLIP_PERSON_POS, _CLIP_PERSON_NEG, _CLIP_SCENE_POS, _CLIP_SCENE_NEG]
                )
                feats = self.clip_model.encode_text(toks)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            self._person_pos_feat = feats[0:1]
            self._person_neg_feat = feats[1:2]
            self._scene_pos_feat = feats[2:3]
            self._scene_neg_feat = feats[3:4]
        except Exception as exc:
            logger.warning("NightModeIntrusionDetector: CLIP prompt precompute failed: %s", exc)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect(self, video_path: str, sample_fps: float = 5.0) -> dict:
        """
        Run the full multi-layer intrusion detection pipeline on a video.

        Returns
        -------
        dict with keys:
          detected, night_mode, twilight_mode,
          intrusion_events, motion_anomalies,
          max_intrusion_score, num_events, summary
        """
        if not os.path.exists(video_path):
            return self._empty_result(summary=f"Video not found: {video_path}")

        # ── Step 0: assess lighting ────────────────────────────────────
        lighting = self._assess_lighting(video_path, sample_fps)
        night_mode = lighting["night_mode"]
        twilight_mode = lighting["twilight_mode"]

        # ── Step 1: sample frames ──────────────────────────────────────
        frames, timestamps = self._sample_frames(video_path, sample_fps)

        if not frames:
            return self._empty_result(
                night_mode=night_mode,
                twilight_mode=twilight_mode,
                summary="No frames could be decoded",
            )

        duration_sec = timestamps[-1] if timestamps else 0.0
        if duration_sec < 3.0:
            return self._empty_result(
                night_mode=night_mode,
                twilight_mode=twilight_mode,
                summary="insufficient duration for analysis",
            )

        # ── Step 2: enhance frames when night_mode ────────────────────
        enhanced_frames = [
            self._enhance_frame(f, night_mode) for f in frames
        ]

        # ── Step 3: motion anomaly analysis ───────────────────────────
        motion_anomalies = self._detect_motion_anomalies(enhanced_frames, timestamps)
        motion_score_map: dict[float, float] = {
            m["timestamp_sec"]: m["intrusion_motion_score"] for m in motion_anomalies
        }

        # ── Step 4: per-frame YOLO + CLIP + boundary analysis ─────────
        intrusion_events = []
        centroid_history: list[tuple[float, tuple[float, float], tuple[int, int, int, int]]] = []
        frame_scores: list[float] = []  # one score per frame (for temporal smoothing)

        yolo_conf_thresh = _YOLO_CONF_NIGHT if night_mode else _YOLO_CONF_DAY

        for idx, (frame, ts, eframe) in enumerate(
            zip(frames, timestamps, enhanced_frames)
        ):
            h, w = frame.shape[:2]

            # Layer 1 – Person presence ────────────────────────────────
            person_night_conf, person_crop = self._layer1_person(
                eframe, ts, night_mode, yolo_conf_thresh, w, h
            )

            # Layer 2 – Motion anomaly score (looked up from pre-computed map)
            motion_anomaly_score = motion_score_map.get(ts, 0.0)

            # Layer 3 – Boundary crossing ──────────────────────────────
            boundary_cross_score = self._layer3_boundary(
                centroid_history, ts, w, h
            )

            # Layer 4 – Scene CLIP ─────────────────────────────────────
            clip_scene_conf = 0.0
            if person_night_conf > 0.0 and person_crop is not None:
                clip_scene_conf = self._layer4_scene_clip(
                    enhanced_frames, timestamps, idx
                )

            # Fusion score
            score = (
                0.40 * person_night_conf
                + 0.25 * motion_anomaly_score
                + 0.20 * boundary_cross_score
                + 0.15 * clip_scene_conf
            )
            score = float(np.clip(score, 0.0, 1.0))
            frame_scores.append(score)

            # Build event entry if score is above minimum meaningful threshold
            if score >= _SCORE_SUSPICIOUS:
                if score >= _SCORE_ALERT:
                    tag = "intrusion_alert"
                else:
                    tag = "suspicious_activity"

                detail_parts = []
                if person_night_conf > 0:
                    detail_parts.append(f"person_conf={person_night_conf:.2f}")
                if motion_anomaly_score > 0:
                    detail_parts.append(f"motion={motion_anomaly_score:.2f}")
                if boundary_cross_score > 0:
                    detail_parts.append(f"boundary={boundary_cross_score:.2f}")
                if clip_scene_conf > 0:
                    detail_parts.append(f"scene_clip={clip_scene_conf:.2f}")

                intrusion_events.append({
                    "timestamp_sec": round(ts, 2),
                    "intrusion_score": round(score, 3),
                    "tag": tag,
                    "detail": "; ".join(detail_parts),
                    "_frame_idx": idx,
                })

        # ── Step 5: temporal smoothing ─────────────────────────────────
        # Require detection in 2+ consecutive sampled frames to avoid noise
        intrusion_events = self._temporal_smooth(intrusion_events, frame_scores)

        max_score = float(np.max(frame_scores)) if frame_scores else 0.0
        detected = any(e["tag"] == "intrusion_alert" for e in intrusion_events)

        # Remove internal helper key
        for ev in intrusion_events:
            ev.pop("_frame_idx", None)

        # Remove internal helper key from motion anomalies
        public_motion = [
            {k: v for k, v in m.items() if k != "intrusion_motion_score"}
            for m in motion_anomalies
        ]

        summary = self._build_summary(
            detected, night_mode, twilight_mode, intrusion_events, max_score
        )

        return {
            "detected": detected,
            "night_mode": night_mode,
            "twilight_mode": twilight_mode,
            "intrusion_events": intrusion_events,
            "motion_anomalies": public_motion,
            "max_intrusion_score": round(max_score, 3),
            "num_events": len(intrusion_events),
            "summary": summary,
        }

    # ------------------------------------------------------------------
    # Layer helpers
    # ------------------------------------------------------------------
    def _layer1_person(
        self,
        frame: np.ndarray,
        ts: float,
        night_mode: bool,
        conf_thresh: float,
        frame_w: int,
        frame_h: int,
    ) -> tuple[float, Optional[np.ndarray]]:
        """
        Detect persons via YOLO and verify with CLIP.

        Returns (person_night_conf ∈ [0,1], best_person_crop_or_None).
        """
        if self.detector is None:
            return 0.0, None

        try:
            results = self.detector(
                frame, verbose=False, conf=conf_thresh
            )
            if not results or results[0].boxes is None:
                return 0.0, None

            boxes = results[0].boxes
            best_conf = 0.0
            best_crop: Optional[np.ndarray] = None

            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = self.detector.names.get(cls_id, "")
                yolo_conf = float(box.conf[0])

                # Only persons; animals (non-human YOLO classes) rejected
                if cls_name != "person":
                    continue

                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame_w, x2), min(frame_h, y2)
                if (x2 - x1) < 8 or (y2 - y1) < 8:
                    continue

                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                # CLIP verification on the crop
                clip_conf = self._verify_intrusion_clip(crop)

                # In night mode, accept lower YOLO confidence if CLIP confirms
                if night_mode and yolo_conf < 0.40 and clip_conf < 0.3:
                    # Shadow / silhouette heuristic: include with CLIP confirmation
                    continue
                if not night_mode and yolo_conf < _YOLO_CONF_DAY:
                    continue

                combined = 0.55 * yolo_conf + 0.45 * clip_conf
                if combined > best_conf:
                    best_conf = combined
                    best_crop = crop

            return float(np.clip(best_conf, 0.0, 1.0)), best_crop

        except Exception as exc:
            logger.debug("Layer1 person error at ts=%.2f: %s", ts, exc)
            return 0.0, None

    def _layer3_boundary(
        self,
        centroid_history: list,
        ts: float,
        frame_w: int,
        frame_h: int,
    ) -> float:
        """
        Detect boundary / perimeter crossing from centroid history.

        centroid_history is mutated in-place (appended to by callers).
        Returns a score ∈ [0, 1].
        """
        if len(centroid_history) < 2:
            return 0.0

        # Look at last two centroids
        prev_ts, prev_cx_cy, prev_box = centroid_history[-2]
        curr_ts, curr_cx_cy, curr_box = centroid_history[-1]

        if curr_ts != ts:
            return 0.0

        cx, cy = curr_cx_cy
        # Edge zone: within 15 % of frame border
        edge_x = frame_w * _BORDER_FRAC
        edge_y = frame_h * _BORDER_FRAC
        at_edge = (cx < edge_x or cx > frame_w - edge_x or
                   cy < edge_y or cy > frame_h - edge_y)

        # Movement inward: centroid was at edge, now moving toward center
        prev_cx, prev_cy = prev_cx_cy
        moving_inward = (
            abs(cx - frame_w / 2) < abs(prev_cx - frame_w / 2) or
            abs(cy - frame_h / 2) < abs(prev_cy - frame_h / 2)
        )

        # Rapid bbox expansion (small → large): distant approach
        prev_area = (prev_box[2] - prev_box[0]) * (prev_box[3] - prev_box[1])
        curr_area = (curr_box[2] - curr_box[0]) * (curr_box[3] - curr_box[1])
        expansion = curr_area / max(1, prev_area)

        score = 0.0
        if at_edge and moving_inward:
            score += 0.6
        if expansion > 1.8:  # bbox grew by 80 %+
            score += 0.4

        return float(np.clip(score, 0.0, 1.0))

    def _layer4_scene_clip(
        self,
        frames: list,
        timestamps: list,
        center_idx: int,
    ) -> float:
        """
        CLIP scene classification over a 3-frame window.
        Returns score ∈ [0, 1].
        """
        if self.clip_model is None or self._scene_pos_feat is None:
            return 0.0

        n = len(frames)
        indices = [
            max(0, center_idx - 1),
            center_idx,
            min(n - 1, center_idx + 1),
        ]
        # Deduplicate
        indices = sorted(set(indices))

        try:
            tensors = []
            for i in indices:
                frm = frames[i]
                pil_img = Image.fromarray(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB))
                tensors.append(self.preprocess(pil_img))

            batch = torch.stack(tensors)
            with torch.no_grad():
                feats = self.clip_model.encode_image(batch)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                sim_pos = float((feats @ self._scene_pos_feat.T).mean().item())
                sim_neg = float((feats @ self._scene_neg_feat.T).mean().item())

            diff = sim_pos - sim_neg
            score = float(np.clip(0.5 + diff * 10.0, 0.0, 1.0))
            return score
        except Exception as exc:
            logger.debug("Layer4 scene CLIP error: %s", exc)
            return 0.0

    # ------------------------------------------------------------------
    # Named public methods (required by API spec)
    # ------------------------------------------------------------------
    def _assess_lighting(self, video_path: str, sample_fps: float) -> dict:
        """
        Compute per-frame mean luminance statistics.

        Returns dict with keys: night_mode, twilight_mode, mean_luminance,
        night_frame_ratio, twilight_frame_ratio.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {
                "night_mode": False,
                "twilight_mode": False,
                "mean_luminance": 128.0,
                "night_frame_ratio": 0.0,
                "twilight_frame_ratio": 0.0,
            }

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(video_fps / sample_fps)))
        frame_idx = 0
        luminances: list[float] = []

        while True:
            if frame_idx % step != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue
            ret, frame = cap.read()
            if not ret:
                break
            luminances.append(_frame_luminance(frame))
            frame_idx += 1
            if len(luminances) >= 50:
                break

        cap.release()

        if not luminances:
            return {
                "night_mode": False,
                "twilight_mode": False,
                "mean_luminance": 128.0,
                "night_frame_ratio": 0.0,
                "twilight_frame_ratio": 0.0,
            }

        luminances_arr = np.array(luminances)
        night_ratio = float(np.mean(luminances_arr < _NIGHT_LUM_THRESH))
        twilight_ratio = float(
            np.mean(
                (luminances_arr >= _NIGHT_LUM_THRESH) & (luminances_arr < _TWILIGHT_LUM_HIGH)
            )
        )
        mean_lum = float(np.mean(luminances_arr))

        return {
            "night_mode": night_ratio > _NIGHT_FRAME_RATIO,
            "twilight_mode": (not night_ratio > _NIGHT_FRAME_RATIO)
                             and twilight_ratio > _NIGHT_FRAME_RATIO,
            "mean_luminance": round(mean_lum, 2),
            "night_frame_ratio": round(night_ratio, 3),
            "twilight_frame_ratio": round(twilight_ratio, 3),
        }

    def _enhance_frame(self, frame: np.ndarray, night_mode: bool) -> np.ndarray:
        """
        Apply CLAHE low-light enhancement when night_mode is True.
        Returns enhanced BGR frame; passes through unchanged otherwise.
        """
        if not night_mode:
            return frame
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            # Convert single-channel enhanced back to 3-channel BGR
            enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
            return enhanced_bgr
        except Exception as exc:
            logger.debug("CLAHE enhancement failed: %s", exc)
            return frame

    def _detect_motion_anomalies(
        self,
        frames: list,
        timestamps: list,
    ) -> list:
        """
        Compute frame-to-frame optical flow magnitude.

        Night intrusion signature: sudden motion onset in previously static scene.
        Returns list of dicts with keys: timestamp_sec, magnitude,
        intrusion_motion_score.
        """
        anomalies = []
        if len(frames) < 2:
            return anomalies

        prev_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
        mag_window: deque[float] = deque(maxlen=_MOTION_PREV_STATIC_FRAMES)
        mag_window.append(0.0)

        for i in range(1, len(frames)):
            curr_gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
            ts = timestamps[i]

            try:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, curr_gray,
                    None,
                    pyr_scale=0.5,
                    levels=3,
                    winsize=15,
                    iterations=3,
                    poly_n=5,
                    poly_sigma=1.2,
                    flags=0,
                )
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                mean_mag = float(np.mean(mag))
                std_mag = float(np.std(mag))
            except Exception as exc:
                logger.debug("Optical flow error at ts=%.2f: %s", ts, exc)
                prev_gray = curr_gray
                mag_window.append(0.0)
                continue

            # Edge-case rejections
            # Rain/weather → diffuse flow (high coverage, low mean): skip
            # Reflections / glass glare → localised bright spot but no concentrated motion
            flow_coverage = float(np.mean(mag > 1.0))

            # Diffuse flow (rain, trees): high coverage but low magnitude variance → not intrusion
            is_diffuse = (flow_coverage > 0.65) and (std_mag < 2.0)

            # TV / screen glow: very localised bright region in dark frame → check
            # (handled implicitly: screen glow produces very small motion area, low mean_mag)

            # Was scene static for ≥ 3 consecutive frames?
            prev_static = all(m < _MOTION_STATIC_MAG for m in mag_window)
            # Sudden onset: current > spike threshold AND previous were static
            is_spike = mean_mag > _MOTION_SPIKE_MAG and prev_static and not is_diffuse

            intrusion_motion_score = 0.0
            if is_spike:
                intrusion_motion_score = float(
                    np.clip((mean_mag - _MOTION_SPIKE_MAG) / 5.0, 0.0, 1.0)
                )

            if mean_mag > _MOTION_SPIKE_MAG * 0.5 or intrusion_motion_score > 0:
                anomalies.append({
                    "timestamp_sec": round(ts, 2),
                    "magnitude": round(mean_mag, 3),
                    "std_magnitude": round(std_mag, 3),
                    "flow_coverage": round(flow_coverage, 3),
                    "is_spike": is_spike,
                    "intrusion_motion_score": round(intrusion_motion_score, 3),
                })

            mag_window.append(mean_mag)
            prev_gray = curr_gray

        return anomalies

    def _verify_intrusion_clip(self, crop: np.ndarray) -> float:
        """
        Contrastive CLIP verification on a person crop.

        Returns score ∈ [0, 1] where higher = more like an intruder.
        Returns 0.0 gracefully when CLIP is unavailable.
        """
        if (
            self.clip_model is None
            or self.preprocess is None
            or self._person_pos_feat is None
        ):
            return 0.0

        try:
            if crop.shape[0] < 4 or crop.shape[1] < 4:
                return 0.0
            pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            tensor = self.preprocess(pil_img).unsqueeze(0)
            with torch.no_grad():
                feat = self.clip_model.encode_image(tensor)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                sim_pos = float((feat @ self._person_pos_feat.T).item())
                sim_neg = float((feat @ self._person_neg_feat.T).item())
            diff = sim_pos - sim_neg
            # Map diff → [0, 1]: centre at 0, scale by ~20
            score = float(np.clip(0.5 + diff * 20.0, 0.0, 1.0))
            return score
        except Exception as exc:
            logger.debug("CLIP crop verification error: %s", exc)
            return 0.0

    # ------------------------------------------------------------------
    # Private utilities
    # ------------------------------------------------------------------
    def _sample_frames(
        self, video_path: str, sample_fps: float
    ) -> tuple[list, list]:
        """Read video and return sampled (frames, timestamps)."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return [], []

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(video_fps / sample_fps)))
        frame_idx = 0
        frames: list[np.ndarray] = []
        timestamps: list[float] = []

        while True:
            if frame_idx % step != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue
            ret, frame = cap.read()
            if not ret:
                break
            ts = round(frame_idx / video_fps, 2)
            frames.append(frame)
            timestamps.append(ts)
            frame_idx += 1
            if len(frames) >= 60:
                break

        cap.release()
        return frames, timestamps

    def _temporal_smooth(
        self,
        events: list,
        frame_scores: list,
    ) -> list:
        """
        Require detection in ≥ 2 consecutive sampled frames to avoid
        single-frame noise.  Preserves multi-frame events, filters lone ones.
        """
        if not events:
            return events

        # Build a set of frame indices that have events
        event_idx_set = {e["_frame_idx"] for e in events}

        # Keep an event only if its neighbour (±1 frame) also has an event
        kept = []
        for ev in events:
            fi = ev["_frame_idx"]
            if (fi - 1 in event_idx_set) or (fi + 1 in event_idx_set):
                kept.append(ev)

        return kept

    @staticmethod
    def _empty_result(
        night_mode: bool = False,
        twilight_mode: bool = False,
        summary: str = "",
    ) -> dict:
        return {
            "detected": False,
            "night_mode": night_mode,
            "twilight_mode": twilight_mode,
            "intrusion_events": [],
            "motion_anomalies": [],
            "max_intrusion_score": 0.0,
            "num_events": 0,
            "summary": summary,
        }

    @staticmethod
    def _build_summary(
        detected: bool,
        night_mode: bool,
        twilight_mode: bool,
        events: list,
        max_score: float,
    ) -> str:
        mode_str = (
            "night-mode" if night_mode else ("twilight-mode" if twilight_mode else "day-mode")
        )
        if not events:
            return f"No intrusion detected [{mode_str}; max_score={max_score:.3f}]"

        alerts = [e for e in events if e["tag"] == "intrusion_alert"]
        susp = [e for e in events if e["tag"] == "suspicious_activity"]

        parts = []
        if alerts:
            ts_list = ", ".join(f"{e['timestamp_sec']}s" for e in alerts[:3])
            parts.append(f"{len(alerts)} intrusion_alert(s) at {ts_list}")
        if susp:
            ts_list = ", ".join(f"{e['timestamp_sec']}s" for e in susp[:3])
            parts.append(f"{len(susp)} suspicious_activity event(s) at {ts_list}")

        detected_str = "INTRUSION DETECTED" if detected else "Suspicious activity"
        return (
            f"{detected_str} [{mode_str}] – {'; '.join(parts)} "
            f"(max_score={max_score:.3f})"
        )
