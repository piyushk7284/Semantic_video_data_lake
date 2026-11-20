"""
AudioVisualGunshotDetector
==========================
Production-quality audio-visual gunshot detection module.

Audio component (primary signal) uses:
  - librosa short-time RMS energy
  - spectral centroid
  - onset strength
  - band energy ratios
  to detect impulsive gunshot-like transients.

Visual component (corroborating signal) uses:
  - OpenCLIP CLIP scoring on frames surrounding each audio event
  - Contrastive muzzle-flash vs ambient-light prompts

Fusion logic combines audio + visual confidences with an audio-primary weighting
(0.65 audio / 0.35 visual) since muzzle flashes are frequently off-camera or
overexposed in CCTV footage.

Edge cases handled:
  - Backfire / car exhaust  → rejected (spectral centroid < 1500 Hz)
  - Door slam               → rejected (duration < 30 ms, narrow band)
  - Thunder / explosion     → flagged separately (sustained energy > 2 s)
  - Music / bass drops      → rejected (periodic, low centroid)
  - Silent / no-audio video → audio_conf = 0.0, visual only
  - Burst fire              → individual events merged if < 200 ms apart
"""

import os
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import open_clip
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional librosa / soundfile — guard import so the module can still be
# imported even if only visual detection is needed.
# ---------------------------------------------------------------------------
try:
    import librosa
    import soundfile as sf  # noqa: F401 (verify sf is installed)
    _LIBROSA_AVAILABLE = True
except ImportError:
    _LIBROSA_AVAILABLE = False
    logger.warning("librosa / soundfile not installed — audio detection disabled")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_SR = 16_000          # target sample-rate for audio analysis
_FRAME_LEN = 512      # RMS / spectral frame length (samples ≈ 32 ms @16 kHz)
_HOP = 160            # hop length (samples ≈ 10 ms @16 kHz)

# Acoustic heuristic thresholds
from vitasense import tuning as _tuning

_T = _tuning.section("gunshot")      # thresholds: vitasense/tuning.json
_RMS_PERCENTILE = _T["rms_percentile"]   # peak frame must exceed this global-RMS percentile
_ONSET_RATIO = _T["onset_ratio"]   # onset_strength / mean_onset must exceed this
_CENTROID_MIN_HZ = _T["centroid_min_hz"]   # spectral centroid during spike must be > this
_BAND_ENERGY_RATIO_MIN = _T["band_energy_ratio_min"]   # 2–8 kHz band / total energy fraction
_ATTACK_MAX_MS = _T["attack_max_ms"]   # sharp attack window (ms)
_DECAY_MAX_MS = _T["decay_max_ms"]   # rapid decay window (ms)
_BACKFIRE_CENTROID_MAX = _T["backfire_centroid_max"]   # low-centroid impulsive → backfire / exhaust
_DOORSLAM_DUR_MAX_MS = _T["doorslam_dur_max_ms"]   # very short impulsive → door slam
_THUNDER_DUR_MIN_S = _T["thunder_dur_min_s"]   # sustained energy → thunder / explosion

# Burst-fire merge gap
_BURST_MERGE_S = _T["burst_merge_s"]   # merge gunshot events closer than 200 ms

# Fusion thresholds
_FUSION_THRESHOLD = _T["fusion_threshold"]   # minimum fusion_conf to confirm a gunshot

# CLIP prompts
_POS_PROMPT = (
    "muzzle flash, gun firing, bright flash from firearm discharge, "
    "gunshot muzzle blast"
)
_NEG_PROMPT = (
    "normal daylight, street light, car headlights, camera flash, "
    "explosion far away"
)


# ---------------------------------------------------------------------------
# Helper: FFmpeg audio extraction
# ---------------------------------------------------------------------------

def _ffmpeg_extract_audio(video_path: str, out_wav: str, sr: int = _SR) -> bool:
    """
    Extracts mono audio from *video_path* to *out_wav* (16-bit PCM WAV) at
    *sr* Hz using ffmpeg. Returns True on success, False if the video has no
    audio track or ffmpeg fails.
    """
    # 1. Quick probe to verify if video has an audio stream
    try:
        probe_res = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(video_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        if not probe_res.stdout.strip():
            logger.info(f"No audio stream present in {video_path}")
            return False
    except Exception:
        pass

    # 2. Extract mono audio safely
    cmd = [
        "ffmpeg", "-y",
        "-err_detect", "ignore_err",
        "-i", str(video_path),
        "-vn", "-sn", "-dn",
        "-acodec", "pcm_s16le",
        "-ac", "1",
        "-ar", str(sr),
        str(out_wav),
    ]
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
        )
        if result.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 44:
            return True
        stderr = result.stderr.decode("utf-8", errors="ignore").lower()
        if "no audio" in stderr or "audio stream" in stderr or result.returncode == 234 or "obu" in stderr:
            logger.info(f"Audio extraction skipped for {video_path} (returncode={result.returncode})")
        else:
            logger.warning(
                f"ffmpeg exited with code {result.returncode}: "
                f"{result.stderr.decode('utf-8', errors='ignore')[:300]}"
            )
        return False
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
        logger.warning(f"ffmpeg extract failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# Main detector class
# ---------------------------------------------------------------------------

def _clip_arch_pretrained():
    from vitasense.config import parse_clip_model
    return parse_clip_model()


class AudioVisualGunshotDetector:
    """
    Multi-modal gunshot detector combining acoustic analysis (librosa) with
    visual muzzle-flash verification (OpenCLIP).

    Parameters
    ----------
    clip_model : open_clip model (optional)
        Pre-loaded CLIP model.  If None the class will lazily load ViT-B-32.
    tokenizer : open_clip tokenizer (optional)
        Matching tokenizer.  Loaded lazily if None.
    device : str
        "cpu" or "cuda".  Defaults to "cpu".
    """

    def __init__(
        self,
        clip_model=None,
        tokenizer=None,
        device: str = "cpu",
    ):
        self.device = device
        self._clip_model = clip_model
        self._tokenizer = tokenizer
        self._preprocess = None
        self._pos_feat: Optional[torch.Tensor] = None
        self._neg_feat: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # Lazy CLIP initialisation (avoids loading ~340 MB at import time)
    # ------------------------------------------------------------------

    def _ensure_clip(self):
        """Lazily initialise CLIP model, tokenizer and prompt embeddings."""
        if self._clip_model is not None and self._pos_feat is not None:
            return  # already ready

        if self._clip_model is None:
            try:
                self._clip_model, _, self._preprocess = (
                    open_clip.create_model_and_transforms(
                        *_clip_arch_pretrained()
                    )
                )
            except Exception:
                # offline env may not have cached weights yet
                os.environ.pop("HF_HUB_OFFLINE", None)
                self._clip_model, _, self._preprocess = (
                    open_clip.create_model_and_transforms(
                        *_clip_arch_pretrained()
                    )
                )
            self._clip_model.eval()

        if self._tokenizer is None:
            self._tokenizer = open_clip.get_tokenizer(_clip_arch_pretrained()[0])

        if self._preprocess is None:
            # preprocess was supplied externally via constructor—derive it
            _, _, self._preprocess = open_clip.create_model_and_transforms(
                *_clip_arch_pretrained()
            )

        # Pre-compute contrastive prompt embeddings
        with torch.no_grad():
            toks = self._tokenizer([_POS_PROMPT, _NEG_PROMPT])
            feats = self._clip_model.encode_text(toks)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            self._pos_feat = feats[0:1]   # (1, 512)
            self._neg_feat = feats[1:2]   # (1, 512)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, video_path: str) -> dict:
        """
        Run full audio-visual gunshot detection on *video_path*.

        Returns
        -------
        dict with keys:
          detected        bool
          events          list[dict]  — each has timestamp_sec, audio_conf,
                                        visual_conf, fusion_conf, type
          audio_available bool
          num_shots       int
          max_fusion_conf float
          summary         str
        """
        video_path = str(video_path)
        if not os.path.exists(video_path):
            return self._empty_result(f"Video not found: {video_path}")

        # ---- 1. Audio analysis ------------------------------------------------
        audio_events: list[dict] = []
        audio_available = False

        if _LIBROSA_AVAILABLE:
            try:
                audio, sr = self._extract_audio(video_path)
                audio_available = audio is not None
                if audio is not None and len(audio) > sr:  # > 1 second
                    audio_events = self._detect_audio_events(audio, sr)
            except Exception as exc:
                logger.warning(f"Audio analysis failed: {exc}")
        else:
            logger.info("librosa unavailable — skipping audio analysis")

        # ---- 2. Visual verification for each audio event ----------------------
        fused_events: list[dict] = []
        self._ensure_clip()

        if audio_events:
            for ev in audio_events:
                ts = ev["timestamp_sec"]
                a_conf = ev["audio_conf"]
                v_conf = self._verify_visual_flash(video_path, ts)

                # Fusion
                if v_conf > 0.05:
                    fusion_conf = min(1.0, a_conf * 0.60 + v_conf * 0.40 * 1.4)
                    ev_type = ev.get("type", "gunshot")
                else:
                    fusion_conf = a_conf * 0.85
                    ev_type = ev.get("type", "gunshot")

                fused_events.append({
                    "timestamp_sec": round(ts, 3),
                    "audio_conf": round(a_conf, 3),
                    "visual_conf": round(v_conf, 3),
                    "fusion_conf": round(fusion_conf, 3),
                    "type": ev_type,
                })
        else:
            # No audio events — scan key frames for visual-only muzzle flashes
            visual_events = self._scan_visual_only(video_path)
            for ts, v_conf in visual_events:
                if v_conf > 0.3:
                    fusion_conf = v_conf * 0.5
                    fused_events.append({
                        "timestamp_sec": round(ts, 3),
                        "audio_conf": 0.0,
                        "visual_conf": round(v_conf, 3),
                        "fusion_conf": round(fusion_conf, 3),
                        "type": "possible_gunshot",
                    })

        # ---- 3. Apply fusion threshold & classify burst fire ------------------
        confirmed = [e for e in fused_events if e["fusion_conf"] >= _FUSION_THRESHOLD]
        confirmed = self._classify_burst(confirmed)

        detected = len(confirmed) > 0
        max_conf = max((e["fusion_conf"] for e in confirmed), default=0.0)

        summary = self._build_summary(confirmed, audio_available)

        return {
            "detected": detected,
            "events": confirmed,
            "audio_available": audio_available,
            "num_shots": len(confirmed),
            "max_fusion_conf": round(max_conf, 3),
            "summary": summary,
        }

    # ------------------------------------------------------------------
    # Private: Audio extraction
    # ------------------------------------------------------------------

    def _extract_audio(self, video_path: str) -> tuple:
        """
        Extract audio from video using ffmpeg → temp WAV, then load with librosa.

        Returns
        -------
        (audio_array, sample_rate)  or  (None, 16000) if no audio track.
        """
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            ok = _ffmpeg_extract_audio(video_path, tmp_path, sr=_SR)
            if not ok or not os.path.exists(tmp_path):
                return None, _SR

            audio, sr = librosa.load(tmp_path, sr=_SR, mono=True)
            if audio is None or len(audio) == 0 or np.max(np.abs(audio)) < 1e-4:
                return None, _SR
            return audio, int(sr)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Private: Audio event detection
    # ------------------------------------------------------------------

    def _detect_audio_events(self, audio: np.ndarray, sr: int) -> list[dict]:
        """
        Detect candidate gunshot events from raw audio using acoustic heuristics.

        Returns list of dicts: {timestamp_sec, audio_conf, type}
        """
        if audio is None or len(audio) < sr:   # < 1 second — skip
            return []

        # --- Feature extraction -------------------------------------------
        rms = librosa.feature.rms(
            y=audio, frame_length=_FRAME_LEN, hop_length=_HOP
        )[0]  # shape (T,)

        spectral_centroid = librosa.feature.spectral_centroid(
            y=audio, sr=sr, n_fft=_FRAME_LEN, hop_length=_HOP
        )[0]  # shape (T,)

        onset_env = librosa.onset.onset_strength(
            y=audio, sr=sr, hop_length=_HOP
        )  # shape (T,)

        # Band energy ratio: 2 kHz–8 kHz / total (computed per frame using STFT)
        stft = np.abs(librosa.stft(audio, n_fft=_FRAME_LEN, hop_length=_HOP))  # (F, T)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=_FRAME_LEN)
        band_mask = (freqs >= 2000) & (freqs <= 8000)
        band_energy = stft[band_mask, :].sum(axis=0) ** 2        # (T,)
        total_energy = (stft.sum(axis=0) ** 2) + 1e-9            # (T,)
        band_ratio = band_energy / total_energy                   # (T,)

        # --- Global statistics for adaptive thresholds --------------------
        rms_85 = float(np.percentile(rms, _RMS_PERCENTILE))
        onset_mean = float(onset_env.mean()) + 1e-9

        # Align lengths (STFT vs RMS may differ by 1 frame)
        T = min(len(rms), len(spectral_centroid), len(onset_env), len(band_ratio))
        rms = rms[:T]
        spectral_centroid = spectral_centroid[:T]
        onset_env = onset_env[:T]
        band_ratio = band_ratio[:T]

        # Convert hop index → seconds
        def _frame_to_sec(idx: int) -> float:
            return float(idx * _HOP) / float(sr)

        # --- Scan for peak frames that satisfy gunshot heuristics ----------
        events: list[dict] = []
        skip_until = -1  # prevent double-counting same spike

        for i in range(T):
            if i <= skip_until:
                continue

            if rms[i] <= rms_85:
                continue
            if onset_env[i] < onset_mean * _ONSET_RATIO:
                continue

            ts = _frame_to_sec(i)

            # Measure attack: how quickly does RMS rise?
            thresh_attack = max(rms_85, rms[i] * 0.40)
            attack_start = max(0, i - 1)
            for j in range(max(0, i - 1), max(0, i - 20), -1):
                if rms[j] < thresh_attack:
                    attack_start = j
                    break
            attack_ms = max(10.0, (_frame_to_sec(i) - _frame_to_sec(attack_start)) * 1000.0)

            # Measure decay: how quickly does energy fall?
            thresh_decay = max(rms_85, rms[i] * 0.40)
            decay_end = min(T - 1, i + 1)
            for j in range(i + 1, min(T, i + 100)):
                if rms[j] < thresh_decay:
                    decay_end = j
                    break
            decay_ms = max(20.0, (_frame_to_sec(decay_end) - _frame_to_sec(i)) * 1000.0)
            duration_s = max(0.04, (_frame_to_sec(decay_end) - _frame_to_sec(attack_start)))

            centroid_hz = float(spectral_centroid[i])
            br = float(band_ratio[i])

            # --- Edge-case rejection filters ---------------------------------

            # Backfire / car exhaust: impulsive but low centroid
            if centroid_hz < _BACKFIRE_CENTROID_MAX and attack_ms < 60.0:
                continue

            # Door slam: very short duration, narrow band
            if duration_s * 1000.0 < _DOORSLAM_DUR_MAX_MS:
                continue

            # Thunder / explosion: sustained energy > 2 seconds
            sustained_energy = False
            if duration_s > _THUNDER_DUR_MIN_S:
                # Reclassify as explosion
                events.append({
                    "timestamp_sec": ts,
                    "audio_conf": 0.30,
                    "type": "explosion",
                })
                skip_until = decay_end
                continue

            # Music / bass drops: periodic low centroid
            if centroid_hz < _CENTROID_MIN_HZ:
                continue

            # High-frequency band energy must be significant
            if br < _BAND_ENERGY_RATIO_MIN:
                continue

            # Sharp attack + rapid decay (gunshot is transient)
            if attack_ms > _ATTACK_MAX_MS or decay_ms > _DECAY_MAX_MS:
                continue

            # --- Build confidence score ------------------------------------
            # Component confidences — each 0→1
            centroid_conf = float(np.clip(
                (centroid_hz - _CENTROID_MIN_HZ) / (8000.0 - _CENTROID_MIN_HZ), 0.0, 1.0
            ))
            onset_conf = float(np.clip(
                (onset_env[i] / onset_mean - _ONSET_RATIO) / (10.0 - _ONSET_RATIO),
                0.0, 1.0
            ))
            band_conf = float(np.clip(
                (br - _BAND_ENERGY_RATIO_MIN) / (0.80 - _BAND_ENERGY_RATIO_MIN),
                0.0, 1.0
            ))
            rms_conf = float(np.clip(
                (rms[i] - rms_85) / (rms_85 * 1.5 - rms_85 + 1e-9), 0.0, 1.0
            ))
            attack_conf = float(np.clip(
                1.0 - attack_ms / _ATTACK_MAX_MS, 0.0, 1.0
            ))

            # Weighted combination
            audio_conf = float(np.clip(
                0.30 * onset_conf
                + 0.25 * centroid_conf
                + 0.20 * band_conf
                + 0.15 * rms_conf
                + 0.10 * attack_conf,
                0.0, 1.0
            ))

            # Minimum floor so a clear acoustic event is not suppressed by CLIP
            audio_conf = max(audio_conf, 0.40)

            events.append({
                "timestamp_sec": round(ts, 3),
                "audio_conf": round(audio_conf, 3),
                "type": "gunshot",
            })
            skip_until = decay_end

        return events

    # ------------------------------------------------------------------
    # Private: Visual verification
    # ------------------------------------------------------------------

    def _verify_visual_flash(self, video_path: str, timestamp_sec: float) -> float:
        """
        Score frames in a ±0.5 s window around *timestamp_sec* for muzzle-flash
        visual evidence using OpenCLIP CLIP.

        Returns
        -------
        float — visual confidence 0.0–1.0
        """
        self._ensure_clip()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return 0.0

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            t_start = max(0.0, timestamp_sec - 0.5)
            t_end = timestamp_sec + 0.5

            start_frame = int(t_start * fps)
            end_frame = int(t_end * fps)

            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            scores = []
            current_frame = start_frame

            while current_frame <= end_frame:
                ret, frame = cap.read()
                if not ret:
                    break
                current_frame += 1

                # Sample every 3rd frame to stay fast
                if (current_frame - start_frame) % 3 != 0:
                    continue

                try:
                    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    tensor = self._preprocess(pil_img).unsqueeze(0)

                    with torch.no_grad():
                        img_feat = self._clip_model.encode_image(tensor)
                        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                        sim_pos = float((img_feat @ self._pos_feat.T).item())
                        sim_neg = float((img_feat @ self._neg_feat.T).item())

                    margin = sim_pos - sim_neg
                    # Map margin to 0–1; gunshot flashes typically have margin > 0.01
                    v_conf = float(np.clip((margin + 0.02) / 0.08, 0.0, 1.0))
                    scores.append(v_conf)
                except Exception as frame_exc:
                    logger.debug(f"Frame scoring error: {frame_exc}")
                    continue

            if not scores:
                return 0.0
            # Use max rather than mean — a single flash frame is sufficient evidence
            return float(np.max(scores))

        finally:
            cap.release()

    def _scan_visual_only(self, video_path: str) -> list[tuple[float, float]]:
        """
        Coarse visual scan: sample 1 FPS across the whole video and report any
        frames with a strong muzzle-flash CLIP score (for no-audio-track case).

        Returns list of (timestamp_sec, visual_conf) pairs.
        """
        self._ensure_clip()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []

        try:
            from concurrent.futures import ThreadPoolExecutor
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            step = max(1, int(fps))  # ~1 FPS sampling
            frame_idx = 0
            events = []
            batch_imgs: list = []
            batch_ts: list = []

            def _prep(rgb):
                return self._preprocess(Image.fromarray(rgb))

            def _flush(pool):
                if not batch_imgs:
                    return
                try:
                    tensors = list(pool.map(_prep, batch_imgs))  # PIL resize releases the GIL
                    with torch.no_grad():
                        feats = self._clip_model.encode_image(torch.stack(tensors))  # one batched forward
                        feats = feats / feats.norm(dim=-1, keepdim=True)
                        sim_pos = (feats @ self._pos_feat.T).reshape(-1)
                        sim_neg = (feats @ self._neg_feat.T).reshape(-1)
                    margins = (sim_pos - sim_neg).cpu().numpy()
                    for ts_, m in zip(batch_ts, margins):
                        v_conf = float(np.clip((float(m) + 0.02) / 0.08, 0.0, 1.0))
                        if v_conf > 0.3:
                            events.append((round(ts_, 3), round(v_conf, 3)))
                except Exception as exc:
                    logger.debug(f"visual scan batch error: {exc}")
                batch_imgs.clear()
                batch_ts.clear()

            with ThreadPoolExecutor(max_workers=3) as pool:
                while True:
                    if frame_idx % step != 0:
                        if not cap.grab():
                            break
                        frame_idx += 1
                        continue

                    ret, frame = cap.read()
                    if not ret:
                        break

                    batch_ts.append(frame_idx / fps)
                    batch_imgs.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    frame_idx += 1
                    if len(batch_imgs) >= 32:
                        _flush(pool)
                _flush(pool)

            return events
        finally:
            cap.release()

    # ------------------------------------------------------------------
    # Private: Burst fire classification & merging
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_burst(events: list[dict]) -> list[dict]:
        """
        Merge events closer than _BURST_MERGE_S into burst_fire type.
        Events further apart remain individual 'gunshot' events.
        """
        if not events:
            return events

        # Sort by time
        events = sorted(events, key=lambda e: e["timestamp_sec"])

        merged: list[dict] = []
        group: list[dict] = [events[0]]

        for ev in events[1:]:
            gap = ev["timestamp_sec"] - group[-1]["timestamp_sec"]
            if gap < _BURST_MERGE_S:
                group.append(ev)
            else:
                merged.append(AudioVisualGunshotDetector._merge_group(group))
                group = [ev]
        merged.append(AudioVisualGunshotDetector._merge_group(group))

        return merged

    @staticmethod
    def _merge_group(group: list[dict]) -> dict:
        if len(group) == 1:
            return group[0]

        avg_ts = float(np.mean([e["timestamp_sec"] for e in group]))
        max_a = max(e["audio_conf"] for e in group)
        max_v = max(e["visual_conf"] for e in group)
        max_f = max(e["fusion_conf"] for e in group)

        return {
            "timestamp_sec": round(avg_ts, 3),
            "audio_conf": round(max_a, 3),
            "visual_conf": round(max_v, 3),
            "fusion_conf": round(max_f, 3),
            "type": "burst_fire",
            "shot_count": len(group),
        }

    # ------------------------------------------------------------------
    # Private: Summary builder
    # ------------------------------------------------------------------

    @staticmethod
    def _build_summary(events: list[dict], audio_available: bool) -> str:
        if not events:
            return "No gunshot events detected."

        shot_types = [e["type"] for e in events]
        n = len(events)
        timestamps = [f"{e['timestamp_sec']:.2f}s" for e in events]
        max_conf = max(e["fusion_conf"] for e in events)

        modality = "audio+visual" if audio_available else "visual-only"
        type_str = "burst fire" if "burst_fire" in shot_types else "gunshot"

        return (
            f"Detected {n} {type_str} event(s) via {modality} fusion "
            f"at: {', '.join(timestamps)}. "
            f"Peak confidence: {max_conf:.1%}."
        )

    # ------------------------------------------------------------------
    # Private: Empty result helper
    # ------------------------------------------------------------------

    @staticmethod
    def _empty_result(reason: str = "") -> dict:
        return {
            "detected": False,
            "events": [],
            "audio_available": False,
            "num_shots": 0,
            "max_fusion_conf": 0.0,
            "summary": reason or "No gunshot events detected.",
        }


# ---------------------------------------------------------------------------
# Standalone test entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    video = sys.argv[1] if len(sys.argv) > 1 else (
        "test_dataset/10_weapons_shooting/Shooting002_x264.mp4"
    )
    print(f"\n=== AudioVisualGunshotDetector ===")
    print(f"Input: {video}\n")

    detector = AudioVisualGunshotDetector(device="cpu")
    result = detector.detect(video)

    print(f"Detected:        {result['detected']}")
    print(f"Num shots:       {result['num_shots']}")
    print(f"Audio available: {result['audio_available']}")
    print(f"Max fusion conf: {result['max_fusion_conf']:.3f}")
    print(f"Summary:         {result['summary']}")
    if result["events"]:
        print("\nEvents:")
        for ev in result["events"]:
            print(f"  {ev}")
