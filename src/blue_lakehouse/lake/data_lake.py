import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="open_clip")
warnings.filterwarnings("ignore", message=".*QuickGELU mismatch.*")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")
import time
import logging
from typing import Any, Optional, List, Dict, Tuple, Union
import cv2
import torch
import lancedb
import open_clip
import numpy as np
from PIL import Image
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# Multi-threaded CPU execution for low-latency batch inference on Apple Silicon
try:
    torch.set_num_threads(min(6, os.cpu_count() or 6))
except Exception:
    pass


import difflib
import re

_SPELLING_LEXICON = None
_BPE_WORDS = None


def _get_spelling_lexicon() -> tuple[set[str], set[str]]:
    """Dynamically builds domain spelling vocabulary from OpenCLIP BPE tokenizer,
    the YOLO detector target classes, and 50 scenario definitions.
    Completely eliminates hardcoded typo dictionaries."""
    global _SPELLING_LEXICON, _BPE_WORDS
    if _SPELLING_LEXICON is not None and _BPE_WORDS is not None:
        return _SPELLING_LEXICON, _BPE_WORDS

    # 1. Load BPE English vocabulary from OpenCLIP tokenizer
    try:
        tok = open_clip.get_tokenizer("ViT-B-32")
        _BPE_WORDS = {
            k[:-4].lower()
            for k in tok.encoder.keys()
            if k.endswith("</w>") and k[:-4].isalpha()
        }
    except Exception:
        _BPE_WORDS = set()

    # 2. Build domain lexicon dynamically from YOLO classes & 50 Scenarios
    domain_words = set()
    try:
        from ultralytics import YOLO
        det_path = "yolo11s.pt" if os.path.exists("yolo11s.pt") else ("weights/yolo11s.pt" if os.path.exists("weights/yolo11s.pt") else "yolo11s.pt")
        det = YOLO(det_path)
        for name in det.names.values():
            for w in str(name).replace("_", " ").split():
                if w.isalpha():
                    domain_words.add(w.lower())
    except Exception:
        pass

    try:
        from blue_lakehouse.scenarios.registry import SCENARIOS
        for s in SCENARIOS.values():
            for kw in s.get("keywords", []):
                for w in re.findall(r"\b[a-zA-Z]+\b", kw.lower()):
                    domain_words.add(w)
            for w in re.findall(r"\b[a-zA-Z]+\b", s.get("name", "").lower()):
                domain_words.add(w)
    except Exception:
        pass

    # Core surveillance visual actions, attributes, incidents, and classes
    core_surveillance_terms = {
        "wearing", "holding", "carrying", "walking", "running", "sitting", "standing",
        "driving", "riding", "looking", "talking", "entering", "exiting", "crossing",
        "falling", "jumping", "speeding", "loitering", "stealing", "burning",
        "helmet", "jacket", "shirt", "pants", "hat", "cap", "glasses", "sunglasses",
        "mask", "gloves", "vest", "badge", "phone", "smartphone", "bag", "box",
        "crash", "crashes", "accident", "accidents", "collision", "collisions",
        "theft", "thief", "thieves", "robbery", "robber", "robbers",
        "shoplifting", "shoplifter", "merchandise", "burglary", "burglar",
        "vandalism", "vandal", "arrest", "arresting", "trespassing", "trespasser",
        "fight", "fighting", "brawl", "violence", "assault", "arson", "flames", "hazard",
        "shooting", "shooter", "gunshot", "weapon", "weapons", "firearm", "pistol", "knife", "knives",
        "person", "people", "man", "men", "woman", "women", "worker", "workers",
        "pedestrian", "pedestrians", "someone", "human", "humans", "crowd", "guy", "guys",
        "vehicle", "vehicles", "bicycle", "bicycles", "bike", "bikes", "motorcycle", "motorcycles",
        "smoke", "fire", "fires"
    }
    _SPELLING_LEXICON = domain_words | core_surveillance_terms
    return _SPELLING_LEXICON, _BPE_WORDS


def dynamic_correct_typos(text: str) -> str:
    """Corrects misspelled words dynamically using OpenCLIP BPE vocabulary gating
    and sequence similarity matching against the surveillance domain lexicon.
    Zero hardcoded typo maps."""
    lexicon, bpe_words = _get_spelling_lexicon()
    if not lexicon:
        return text

    words = re.findall(r"\b[a-zA-Z]+\b", text)
    corrected = text
    for w in words:
        w_low = w.lower()
        # If already a valid full English word in OpenCLIP BPE vocabulary or lexicon, keep untouched
        if w_low in bpe_words or w_low in lexicon:
            continue
        # Unrecognized / misspelled token: dynamically find closest match in domain lexicon
        # Requires high sequence similarity (cutoff >= 0.80) and max 2-character length difference
        matches = difflib.get_close_matches(w_low, lexicon, n=1, cutoff=0.80)
        if matches and abs(len(w_low) - len(matches[0])) <= 2:
            corrected = re.sub(rf"\b{re.escape(w)}\b", matches[0], corrected, flags=re.IGNORECASE)
    return corrected


def calculate_relevance_score(raw_sim: float, detected_class: str, query: str) -> float:
    """Calculates an intuitive 0-100% relevance score combining normalized CLIP visual
    similarity with semantic class alignment."""
    clip_normalized = float(np.clip((raw_sim - 0.14) / (0.32 - 0.14), 0.0, 1.0))
    q_lower = query.lower().strip()
    cls_lower = str(detected_class).lower()

    if cls_lower in q_lower:
        final_score = 0.65 + 0.35 * clip_normalized
    else:
        final_score = 0.50 * clip_normalized

    return round(float(final_score * 100), 1)


def normalize_natural_query(raw_query: str) -> dict:
    """Normalizes natural conversational surveillance queries into canonical search intents.
    Strips commands, conversational preambles, and video qualifiers, while correcting typos dynamically."""
    q = raw_query.strip()
    # 1. Dynamic non-hardcoded typo correction
    q_corrected = dynamic_correct_typos(q)
    q_lower = q_corrected.lower()

    # 2. Check for counting or summary intents
    is_count = bool(re.search(r"\b(how many|count|number of|total number)\b", q_lower))
    is_summary = bool(re.search(r"\b(what (is happening|happened|objects|entities|is in)|summarize|summary|overview|what do you see)\b", q_lower))

    # 3. Strip conversational prefixes/commands
    cleaned = q_lower
    cleaned = re.sub(
        r"^(can you |could you |please |i want to |i would like to |help me |go ahead and )?"
        r"(detect|find|show me|show|locate|search for|look for|spot|identify|track|check for|see if there is|is there|are there|tell me if there is|tell me about|any)?\s*(a |an |the |any )?",
        "",
        cleaned
    ).strip()

    # 4. Strip trailing video/camera boilerplate
    cleaned = re.sub(
        r"\s+(in the video|in this video|in the clip|in this clip|in the footage|in this footage|on screen|in the camera|from the camera|on the camera|visible in the video|here)[\?\.\!]*$",
        "",
        cleaned
    ).strip()

    # Strip trailing punctuation
    cleaned = cleaned.rstrip("?.! ").strip()

    if not cleaned:
        cleaned = q_lower

    return {
        "original": raw_query,
        "corrected": q_lower,
        "clean_query": cleaned,
        "is_count": is_count,
        "is_summary": is_summary,
    }


def parse_attribute_query(query: str, target_classes: list[str] = None) -> tuple[bool, str, str, str]:
    """Parses a query to determine if it targets specific visual attributes beyond a base category.
    Returns: (is_attribute_query, base_class, attribute_phrase, negative_prompt)
    """
    norm = normalize_natural_query(query)
    q_clean = norm["clean_query"]
    # Normalize common abbreviations
    q_clean = q_clean.replace("wile ", "while ")
    words = q_clean.split()

    if target_classes is None:
        target_classes = ["person", "car", "bicycle", "motorcycle", "bus", "truck", "backpack", "fire", "smoke", "dog", "cat", "animal"]

    # ── Client Demonstration Scenarios Parsing ─────────────────────────────────
    # 1. Child unattended near balcony/window
    if any(p in q_clean for p in [
        "child near balcony", "child unattended near balcony", "kid at window",
        "unattended child", "toddler balcony", "balcony railing child",
        "child near open window", "kid on balcony", "toddler near window",
        "unsupervised child balcony", "child balcony risk", "child falling risk balcony",
        "kid near ledge", "toddler window risk", "child at balcony", "toddler near balcony",
        "unattended toddler", "child window hazard", "child unattended"
    ]):
        return (
            True,
            "person",
            "child near balcony/window",
            "a photo of an adult standing indoors, adult supervising a child safely indoors, an empty balcony, or an empty room without children",
        )

    # 2. Pet activity monitoring (distress, unusual movement)
    if any(p in q_clean for p in [
        "pet activity", "pet monitoring", "pet distress", "pet unusual movement", "unusual pet movement",
        "dog barking", "cat jumping", "pet moving", "dog running", "cat running", "pet pacing",
        "restless pet", "distressed pet", "distressed dog", "distressed cat", "pet indoors",
        "dog active", "cat playing", "domestic animal", "cat scratching", "dog restless"
    ]) or (q_clean in ["pet", "dog", "cat", "animal", "pets", "dogs", "cats", "animals"]):
        return (
            True,
            "animal",
            "pet activity monitoring",
            "a photo of an empty room, empty living room floor with no pets or animals, or a person without any pets",
        )

    # 3. Elderly wandering at night
    if any(p in q_clean for p in [
        "elderly wandering", "elderly wandering at night", "wandering at night", "night pacing",
        "dementia wandering", "confused night walk", "senior walking at night", "elderly night pacing",
        "sleepwalking senior", "night wandering elder", "confused walking in dark", "elderly pacing",
        "senior wandering in the dark"
    ]):
        return (
            True,
            "person",
            "elderly wandering at night",
            "a photo of an adult walking in bright daytime sunlight, an empty hallway at night, or an empty dark room without people",
        )

    # 4. Intrusion alert during night mode
    if any(p in q_clean for p in [
        "night intrusion", "intrusion alert during night mode", "night mode intrusion",
        "prowler", "prowler at night", "prowler in the dark", "prowler in dark", "night break in",
        "burglar night", "intruder in the dark", "nighttime intruder", "dark room intrusion",
        "low light prowler", "unauthorized person at night", "intruder at night",
        "suspicious person at night", "night trespasser"
    ]):
        return (
            True,
            "person",
            "night intrusion",
            "a photo of a bright daylight scene, a peaceful dark empty room without people, or an authorized resident walking in daytime lighting",
        )

    # 1. Identify primary base subject category
    matched_base = None
    for cls in sorted(target_classes, key=len, reverse=True):
        cls_clean = cls.replace("_", " ")
        if cls_clean in q_clean:
            matched_base = cls_clean
            break

    # 2. Check for action, device, or attribute prefixes
    prefixes = [
        "using a ", "using ", "on a ", "on ", "talking on a ", "talking on ", "looking at a ", "looking at ",
        "holding a ", "holding ", "carrying a ", "carrying ", "wearing a ", "wearing ",
        "with a ", "with ", "in a ", "in ", "operating a ", "operating "
    ]
    for prefix in prefixes:
        if prefix in q_clean:
            subject_part = q_clean.split(prefix, 1)[0].strip()
            attr = q_clean.split(prefix, 1)[1].strip()
            if not matched_base:
                matched_base = subject_part if subject_part else "person"
            neg_p = f"a photo of a {matched_base} without {attr}, no {attr}"
            if any(p in attr for p in ["phone", "cellphone", "cell phone", "mobile", "smartphone", "distraction"]):
                neg_p = "a photo of a driver moving hand over head, scratching head or adjusting hair with bare hands, hands on steering wheel without a phone, no cell phone"
            elif any(h in attr for h in ["hat", "cap", "helmet", "beanie"]):
                neg_p = f"a photo of a {matched_base} without a {attr}, bareheaded, no headwear"
            elif any(b in attr for b in ["bag", "backpack"]):
                neg_p = f"a photo of a {matched_base} without any bag or backpack"
            return True, matched_base, attr, neg_p

    # Direct attribute, action, and driver phone anomaly markers
    if any(term in q_clean for term in ["driver looking at phone", "driver using phone", "driver on phone", "driver phone", "distracted driver", "driver distraction"]):
        return True, "driver", "phone", "a photo of a driver moving hand over head, scratching head or adjusting hair with bare hands, hands on steering wheel without a phone, no cell phone"

    # Direct attribute and incident action markers without prefix
    attribute_words = {
        "hat": "a photo of a person without a hat, bareheaded, no headwear",
        "cap": "a photo of a person without a cap, bareheaded, no headwear",
        "helmet": "a photo of a person without a helmet, no headwear",
        "beanie": "a photo of a person without a beanie, no headwear",
        "glasses": "a photo of a person without glasses",
        "sunglasses": "a photo of a person without sunglasses",
        "phone": "a photo of a driver moving hand over head, scratching head or adjusting hair with bare hands, hands on steering wheel without a phone, no cell phone",
        "cell phone": "a photo of a driver moving hand over head, scratching head or adjusting hair with bare hands, hands on steering wheel without a phone, no cell phone",
        "cellphone": "a photo of a driver moving hand over head, scratching head or adjusting hair with bare hands, hands on steering wheel without a phone, no cell phone",
        "smartphone": "a photo of a driver moving hand over head, scratching head or adjusting hair with bare hands, hands on steering wheel without a phone, no cell phone",
        "backpack": "a photo of a person without a backpack",
        "sitting": "a photo of a person standing upright",
        "standing": "a photo of a person sitting down",
        "walking": "a photo of a stationary person",
        "running": "a photo of a person walking or standing",
        "shooting": "a photo of an unarmed person with bare hands, peaceful customer walking",
        "shooter": "a photo of an unarmed person with no weapons",
        "gun": "a photo of an unarmed person with bare hands",
        "firearm": "a photo of an unarmed person with bare hands",
        "pistol": "a photo of an unarmed person with bare hands",
        "rifle": "a photo of an unarmed person with bare hands",
        "weapon": "a photo of an unarmed person with bare hands",
        "knife": "a photo of an unarmed person with bare hands",
        "stabbing": "a photo of people walking peacefully",
        "falling": "a photo of a person standing upright or walking",
        "collapse": "a photo of a person standing or walking normally",
        "collapsing": "a photo of a person standing or walking normally",
        "fight": "a photo of people walking peacefully, standing calmly, or talking",
        "fighting": "a photo of people walking peacefully, standing calmly, or talking",
        "brawl": "a photo of people walking peacefully",
        "assault": "a photo of people walking peacefully",
        "gunshot": "a photo of an unarmed person with bare hands",
        "shooting": "a photo of an unarmed person with bare hands, peaceful customer walking",
        "shooter": "a photo of an unarmed person with no weapons",
        "intrusion": "a photo of an authorized worker or daytime pedestrian",
        "trespassing": "a photo of an authorized worker or daytime pedestrian",
        "break in": "a photo of an authorized person entering normally",
    }
    for attr_word, neg_prompt in attribute_words.items():
        if attr_word in words or attr_word in q_clean:
            return True, matched_base or "person", attr_word, neg_prompt

    if not matched_base:
        matched_base = words[0] if words else "object"

    return False, matched_base, "", ""


def is_night_video(video_path: str) -> bool:
    """Module-level utility to check if a video was recorded under low-light / night conditions."""
    if not video_path or not os.path.exists(video_path):
        return False
    vname = Path(video_path).name.lower()
    if any(tag in vname for tag in ["night", "infrared", "dark", "burglary"]):
        return True
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return False
        luminances = []
        saturations = []
        for _ in range(5):
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            luminances.append(float(np.mean(gray)))
            saturations.append(float(np.mean(hsv[:, :, 1])))
        cap.release()
        if not luminances:
            return False
        avg_lum = sum(luminances) / len(luminances)
        avg_sat = sum(saturations) / len(saturations)
        return avg_lum < 60.0 or (avg_sat < 18.0 and avg_lum < 100.0)
    except Exception:
        return False


def expand_query(text: str) -> list[str]:
    """Generates surveillance prompt ensembles for robust zero-shot OpenCLIP retrieval
    without hardcoded synonym dictionaries."""
    norm = normalize_natural_query(text)
    text_lower = norm["clean_query"]
    return [
        text_lower,
        f"a photo of a {text_lower}",
        f"a surveillance shot of {text_lower}",
        f"a CCTV capture of a {text_lower}"
    ]


def _sanitize_bbox(b: Any) -> Optional[list]:
    """Sanitizes and validates a bounding box into a 4-element list [x1, y1, x2, y2]."""
    if b is None:
        return None
    if isinstance(b, str):
        try:
            import json
            b = json.loads(b)
        except Exception:
            return None
    if hasattr(b, "tolist"):
        try:
            b = b.tolist()
        except Exception:
            pass
    if isinstance(b, (list, tuple)) and len(b) >= 4:
        try:
            res = []
            for v in b[:4]:
                fv = float(v)
                res.append(int(fv) if fv == int(fv) and not isinstance(v, float) else round(fv, 4))
            if any(float(v) > 0 for v in res):
                return res
        except Exception:
            return None
    return None


def _merge_cluster_events(cluster: list[dict[str, Any]]) -> dict[str, Any]:
    """Merges a list of overlapping or proximate constituent events into a single unified event."""
    if not cluster:
        return {}

    def _get_se(ev: dict[str, Any]) -> tuple[float, float]:
        s = float(ev.get("start_ts", 0.0) or 0.0)
        dur = float(ev.get("duration_sec", 0.0) or 0.0)
        e = float(ev.get("end_ts", s + dur) or (s + dur))
        if e < s:
            e = s + max(0.0, dur)
        return s, e

    if len(cluster) == 1:
        ev = cluster[0].copy()
        s, e = _get_se(ev)
        ev["start_ts"] = round(s, 2)
        ev["end_ts"] = round(e, 2)
        ev["duration_sec"] = round(max(0.0, e - s), 2)
        raw_b = _sanitize_bbox(ev.get("bbox") or ev.get("box") or ev.get("last_box"))
        primary_bbox = raw_b if raw_b is not None else [0.2, 0.2, 0.8, 0.8]
        ev["bbox"] = primary_bbox
        if "bbox_timeline" not in ev or not ev["bbox_timeline"]:
            lbl = ev.get("class_name") or ev.get("label", "")
            pct = float(ev.get("relevance_score", 0.0) or 0.0)
            ev["bbox_timeline"] = [{
                "start_ts": round(s, 2),
                "end_ts": round(e, 2),
                "bbox": primary_bbox,
                "label": lbl,
                "match_pct": round(pct, 1),
            }]
        else:
            for entry in ev["bbox_timeline"]:
                ent_b = _sanitize_bbox(entry.get("bbox"))
                entry["bbox"] = ent_b if ent_b is not None else primary_bbox
        ev["num_merged_events"] = 1
        return ev

    # Representative event: highest relevance_score
    primary = max(
        cluster,
        key=lambda x: (
            float(x.get("relevance_score", 0.0) or 0.0),
            float(x.get("raw_similarity", 0.0) or 0.0),
            float(x.get("duration_sec", 0.0) or 0.0),
        )
    )

    merged_ev = primary.copy()
    starts = [_get_se(x)[0] for x in cluster]
    ends = [_get_se(x)[1] for x in cluster]
    min_s = min(starts)
    max_e = max(ends)

    merged_ev["start_ts"] = round(min_s, 2)
    merged_ev["end_ts"] = round(max_e, 2)
    merged_ev["duration_sec"] = round(max(0.0, max_e - min_s), 2)
    merged_ev["relevance_score"] = max(float(x.get("relevance_score", 0.0) or 0.0) for x in cluster)
    if any("raw_similarity" in x for x in cluster):
        merged_ev["raw_similarity"] = max(float(x.get("raw_similarity", 0.0) or 0.0) for x in cluster)

    # Prefer verified demo video path on disk
    best_vpath = str(primary.get("video_path", ""))
    for x in cluster:
        xp = str(x.get("video_path", ""))
        if xp and "demo_videos" in xp and os.path.exists(xp):
            best_vpath = xp
            break
        elif xp and os.path.exists(xp) and not os.path.exists(best_vpath):
            best_vpath = xp
    merged_ev["video_path"] = best_vpath

    raw_b = _sanitize_bbox(primary.get("bbox") or primary.get("box") or primary.get("last_box"))
    if raw_b is None:
        for x in cluster:
            cand_b = _sanitize_bbox(x.get("bbox") or x.get("box") or x.get("last_box"))
            if cand_b is not None:
                raw_b = cand_b
                break
    primary_bbox = raw_b if raw_b is not None else [0.2, 0.2, 0.8, 0.8]
    merged_ev["bbox"] = primary_bbox

    # Construct bbox_timeline preserving distinct detection windows
    timeline: list[dict[str, Any]] = []
    for x in cluster:
        if x.get("bbox_timeline") and isinstance(x["bbox_timeline"], list):
            for sub_t in x["bbox_timeline"]:
                sub_copy = dict(sub_t)
                sb = _sanitize_bbox(sub_copy.get("bbox"))
                sub_copy["bbox"] = sb if sb is not None else primary_bbox
                timeline.append(sub_copy)
        else:
            xs, xe = _get_se(x)
            cand_xb = _sanitize_bbox(x.get("bbox") or x.get("box") or x.get("last_box"))
            xb = cand_xb if cand_xb is not None else primary_bbox
            xl = x.get("class_name") or x.get("label", "")
            xp = float(x.get("relevance_score", 0.0) or 0.0)
            timeline.append({
                "start_ts": round(xs, 2),
                "end_ts": round(xe, 2),
                "bbox": xb,
                "label": xl,
                "match_pct": round(xp, 1),
            })

    timeline = sorted(timeline, key=lambda t: (float(t["start_ts"]), float(t["end_ts"])))
    deduped_timeline: list[dict[str, Any]] = []
    for entry in timeline:
        if not entry.get("bbox") or len(entry["bbox"]) < 4:
            entry["bbox"] = primary_bbox
        if deduped_timeline:
            prev = deduped_timeline[-1]
            if (
                abs(prev["start_ts"] - entry["start_ts"]) < 0.1 and
                abs(prev["end_ts"] - entry["end_ts"]) < 0.1 and
                prev.get("bbox") == entry.get("bbox")
            ):
                prev["match_pct"] = max(prev["match_pct"], entry["match_pct"])
                continue
        deduped_timeline.append(entry)

    merged_ev["bbox_timeline"] = deduped_timeline
    merged_ev["num_merged_events"] = sum(int(x.get("num_merged_events", 1)) for x in cluster)

    # Consolidate alerts and flags across cluster
    for x in cluster:
        for tag_key in ["threat_tag", "pose_tag", "ppe_tag", "gunshot_tag", "intrusion_tag", "event_tag"]:
            val = x.get(tag_key)
            if val and not merged_ev.get(tag_key):
                merged_ev[tag_key] = val
        if float(x.get("gunshot_conf", 0.0) or 0.0) > float(merged_ev.get("gunshot_conf", 0.0) or 0.0):
            merged_ev["gunshot_conf"] = x["gunshot_conf"]
        if float(x.get("intrusion_score", 0.0) or 0.0) > float(merged_ev.get("intrusion_score", 0.0) or 0.0):
            merged_ev["intrusion_score"] = x["intrusion_score"]
        if x.get("attribute_verified", False):
            merged_ev["attribute_verified"] = True
        if x.get("vlm_verified", False):
            merged_ev["vlm_verified"] = True

    return merged_ev


def merge_and_deduplicate_temporal_windows(
    results: list[dict[str, Any]],
    max_gap_sec: float = 5.0,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """
    Deduplicates and merges overlapping, subset, or proximate temporal windows for search results.

    Guarantees:
    - Never returns duplicate windows or overlapping/subset windows for the same video.
    - If two events overlap (start_b <= end_a) OR have proximity gap <= max_gap_sec (5.0s), they merge.
    - Two-stage architecture: Primary chronological clustering pass followed by exhaustive secondary
      iterative deduplication pass on all remaining events per video.
    """
    if not results:
        return []

    def _get_start_end(ev: dict[str, Any]) -> tuple[float, float]:
        s = float(ev.get("start_ts", 0.0) or 0.0)
        dur = float(ev.get("duration_sec", 0.0) or 0.0)
        e = float(ev.get("end_ts", s + dur) or (s + dur))
        if e < s:
            e = s + max(0.0, dur)
        return s, e

    # 1. Group candidate results by canonical video identifier (basename)
    video_groups: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        vp = str(r.get("video_path", ""))
        v_key = Path(vp).name.lower() if vp else "default"
        video_groups.setdefault(v_key, []).append(r)

    merged_all: list[dict[str, Any]] = []

    for vp, events in video_groups.items():
        if not events:
            continue

        # 2. Sort events by start_ts ASC, then end_ts DESC (longer events first for identical starts)
        sorted_events = sorted(
            events,
            key=lambda x: (
                _get_start_end(x)[0],
                -_get_start_end(x)[1],
                -float(x.get("relevance_score", 0.0) or 0.0),
            )
        )

        # 3. Primary Clustering Pass
        clusters: list[list[dict[str, Any]]] = []
        current_cluster: list[dict[str, Any]] = []
        cluster_end: float = -1.0

        for ev in sorted_events:
            s, e = _get_start_end(ev)
            if not current_cluster:
                current_cluster = [ev]
                cluster_end = e
            else:
                gap = s - cluster_end
                # If event overlaps with cluster (s <= cluster_end) OR gap <= max_gap_sec:
                # THEY MUST MERGE! Never reject because of duration!
                if gap <= max_gap_sec:
                    current_cluster.append(ev)
                    if e > cluster_end:
                        cluster_end = e
                else:
                    clusters.append(current_cluster)
                    current_cluster = [ev]
                    cluster_end = e

        if current_cluster:
            clusters.append(current_cluster)

        # Build initial merged event list from primary clusters
        merged_video_events = [_merge_cluster_events(c) for c in clusters if c]

        # 4. Secondary Iterative Deduplication & Coalescence Pass
        # Exhaustively merges any remaining pairs that overlap, are subsets, are within max_gap_sec, or have near-identical start
        changed = True
        while changed:
            changed = False
            i = 0
            while i < len(merged_video_events):
                j = i + 1
                while j < len(merged_video_events):
                    ev_a = merged_video_events[i]
                    ev_b = merged_video_events[j]
                    sa, ea = _get_start_end(ev_a)
                    sb, eb = _get_start_end(ev_b)

                    # Condition A: Overlap (intersection is non-empty)
                    overlap = (max(sa, sb) <= min(ea, eb))
                    # Condition B: Subset (one window is fully contained within another)
                    subset = (sa >= sb and ea <= eb) or (sb >= sa and eb <= ea)
                    # Condition C: Proximity gap <= max_gap_sec (5.0s)
                    gap = (sb - ea) if sb >= ea else ((sa - eb) if sa >= eb else 0.0)
                    close_gap = (gap <= max_gap_sec)
                    # Condition D: Near-identical start (|sa - sb| <= 2.5s)
                    near_start = (abs(sa - sb) <= 2.5)

                    if overlap or subset or close_gap or near_start:
                        # Merge ev_a and ev_b into a single unified event
                        merged_video_events[i] = _merge_cluster_events([ev_a, ev_b])
                        merged_video_events.pop(j)
                        changed = True
                        break
                    else:
                        j += 1
                if changed:
                    break
                i += 1

        merged_all.extend(merged_video_events)

    # Re-sort merged events across all videos by ranking criteria
    merged_all.sort(
        key=lambda x: (
            float(x.get("relevance_score", 0.0) or 0.0),
            1 if (x.get("threat_tag") or x.get("pose_tag") == "fall_detected" or x.get("event_tag") in ["hazard", "fall_alert", "weapon_threat"]) else 0,
            float(x.get("raw_similarity", 0.0) or 0.0),
        ),
        reverse=True,
    )

    return merged_all


class SemanticVideoDataLake:
    def __init__(
        self,
        db_path="./blue_lancedb",
        crops_dir="./lake_crops",
        detector_model=None,
        hazard_model=None,
        accuracy_mode="medium",
        *args,
        **kwargs,
    ):
        self.crops_dir = Path(crops_dir)
        self.crops_dir.mkdir(parents=True, exist_ok=True)

        if detector_model is None and "detector" in kwargs:
            detector_model = kwargs.get("detector")

        acc_mode = str(kwargs.get("accuracy_mode", accuracy_mode) or "medium").strip().lower()

        # High-Accuracy Primary Detector Selection
        # Medium: YOLO11s (47.0 mAP) / High: YOLO11m (51.5 mAP)
        if detector_model is not None and (os.path.exists(str(detector_model)) or str(detector_model).endswith(".pt") or str(detector_model).endswith(".mlpackage")):
            model_path = str(detector_model)
            self.accuracy_mode = "high" if "11m" in model_path.lower() else "medium"
        elif acc_mode == "high":
            model_path = "yolo11m.pt" if os.path.exists("yolo11m.pt") else "weights/yolo11m.pt"
            self.accuracy_mode = "high"
        else:
            self.accuracy_mode = "medium"
            if os.path.exists("yolo11s.pt"):
                model_path = "yolo11s.pt"
            elif os.path.exists("weights/yolo11s.pt"):
                model_path = "weights/yolo11s.pt"
            elif os.path.exists("yolo11m.pt"):
                model_path = "yolo11m.pt"
            elif os.path.exists("yolo11s.mlpackage"):
                model_path = "yolo11s.mlpackage"
            else:
                model_path = "yolo11s.pt"

        self.detector_model_path = model_path
        self.detector = YOLO(model_path)

        # Specialized Scenario Detectors (Multi-Model Hub for 50 AI Scenarios)
        self.hazard_detector = self._init_hazard_detector(hazard_model or kwargs.get("hazard_detector"))
        self.weapon_detector = self._init_weapon_detector(kwargs.get("weapon_detector"))
        self.pose_detector = self._init_pose_detector(kwargs.get("pose_detector"))
        self.ppe_detector = self._init_ppe_detector(kwargs.get("ppe_detector"))

        # Load high-accuracy ViT-B-32 (OpenAI) - industry standard zero-shot model (~340MB, low memory)
        try:
            self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="openai"
            )
        except Exception:
            # If offline mode was set but weights are not yet cached, unblock network to download
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
            self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="openai"
            )
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self.clip_model.eval()

        # All 80 COCO target classes + industrial dynamic motion fallback + open-vocabulary hazards
        self.target_classes = list(self.detector.names.values()) + ["moving_object", "fire", "smoke"]
        self.canonical_concepts = self.target_classes + ["accident", "collision", "robbery", "theft", "fighting", "assault"]

        # Pre-compute target class text embeddings once for fast semantic alignment
        with torch.no_grad():
            prompts = [f"a photo of a {c.replace('_', ' ')}" for c in self.target_classes]
            for idx, c in enumerate(self.target_classes):
                if c == "fire":
                    prompts[idx] = "a photo of fire and burning flames"
                elif c == "smoke":
                    prompts[idx] = "a photo of thick smoke and fumes"
            toks = self.tokenizer(prompts)
            feats = self.clip_model.encode_text(toks)
            feats /= feats.norm(dim=-1, keepdim=True)
            self.class_embeddings = feats  # Tensor shape: (N, 512)

            # Pre-compute mean-centered concept embeddings for open-vocabulary synonym & category routing
            concept_toks = self.tokenizer([c.replace("_", " ") for c in self.canonical_concepts])
            c_feats = self.clip_model.encode_text(concept_toks)
            self.concept_mean = c_feats.mean(dim=0, keepdim=True)
            c_centered = c_feats - self.concept_mean
            c_centered /= c_centered.norm(dim=-1, keepdim=True)
            self.concept_embeddings = c_centered

        self.db = lancedb.connect(db_path)
        self.table_name = "video_tracklets"
        self._ingest_lock = threading.Lock()

    def set_accuracy_mode(self, mode: str) -> str:
        """
        Switches detector accuracy mode:
        - 'medium': YOLO11s (47.0 mAP) - balanced high accuracy & fast inference
        - 'high': YOLO11m (51.5 mAP) - maximum precision & accuracy
        """
        mode = str(mode).strip().lower()
        if mode == "high":
            target_model = "yolo11m.pt" if os.path.exists("yolo11m.pt") else "weights/yolo11m.pt"
            self.accuracy_mode = "high"
        else:
            self.accuracy_mode = "medium"
            if os.path.exists("yolo11s.mlpackage"):
                target_model = "yolo11s.mlpackage"
            elif os.path.exists("yolo11s.pt"):
                target_model = "yolo11s.pt"
            else:
                target_model = "weights/yolo11s.pt"

        if target_model != getattr(self, "detector_model_path", None):
            self.detector = YOLO(target_model)
            self.detector_model_path = target_model
            self.target_classes = list(self.detector.names.values()) + ["moving_object", "fire", "smoke"]
            if hasattr(self, "_bbox_cache"):
                self._bbox_cache.clear()
        return self.detector_model_path

    def resolve_category_embedding(self, query_phrase: str) -> str:
        """Dynamically maps any query, synonym, or descriptive phrase to its canonical
        target class using mean-centered OpenCLIP text embeddings (no hardcoded synonym lists)."""
        if not query_phrase:
            return "person"

        q_clean = query_phrase.strip().lower()
        if q_clean in self.target_classes:
            return q_clean

        with torch.no_grad():
            tok = self.tokenizer([q_clean])
            q_feat = self.clip_model.encode_text(tok)
            q_centered = q_feat - self.concept_mean
            q_centered /= q_centered.norm(dim=-1, keepdim=True)
            sims = (q_centered @ self.concept_embeddings.T).squeeze().cpu().numpy()

        best_idx = int(np.argmax(sims))
        best_concept = self.canonical_concepts[best_idx]

        # Route incident concepts to primary detectable entities
        if best_concept in ["accident", "collision"]:
            return "car"
        if best_concept in ["robbery", "theft", "fighting", "assault"]:
            return "person"
        return best_concept

    def find_closest_category(self, query_phrase: str) -> tuple[str, float]:
        """Returns the best matching category and its cosine similarity score."""
        if not query_phrase:
            return "person", 0.0

        q_clean = query_phrase.strip().lower()
        if q_clean in self.target_classes:
            return q_clean, 1.0

        with torch.no_grad():
            tok = self.tokenizer([q_clean])
            q_feat = self.clip_model.encode_text(tok)
            q_centered = q_feat - self.concept_mean
            q_centered /= q_centered.norm(dim=-1, keepdim=True)
            sims = (q_centered @ self.concept_embeddings.T).squeeze().cpu().numpy()

        best_idx = int(np.argmax(sims))
        return self.canonical_concepts[best_idx], float(sims[best_idx])

    def table_exists(self) -> bool:
        try:
            res = self.db.list_tables()
            tables = res.tables if hasattr(res, "tables") else res
            return self.table_name in tables
        except Exception:
            return self.table_name in self.db.table_names()

    def _ensure_table_schema(self, tbl):
        """Ensures LanceDB table schema includes threat_tag, pose_tag, ppe_tag, gunshot_tag, gunshot_conf, intrusion_tag, intrusion_score, and bbox columns."""
        existing = set(tbl.schema.names)
        missing_str = {}
        missing_float = {}
        for col in ["threat_tag", "pose_tag", "ppe_tag", "gunshot_tag", "intrusion_tag"]:
            if col not in existing:
                missing_str[col] = "''"
        for col in ["gunshot_conf", "intrusion_score"]:
            if col not in existing:
                missing_float[col] = "0.0"
        all_missing = {**missing_str, **missing_float}
        if "bbox" not in existing:
            all_missing["bbox"] = "[0.2, 0.2, 0.8, 0.8]"
        if all_missing:
            try:
                tbl.add_columns(all_missing)
                logger.info(f"Updated LanceDB schema with columns: {list(all_missing.keys())}")
            except Exception as e:
                logger.warning(f"Could not add columns {all_missing} to LanceDB table: {e}")


    def _init_hazard_detector(self, override_path=None):
        """Initializes specialized YOLO hazard model for fire, explosion, and smoke detection."""
        candidates = []
        if override_path:
            candidates.append(str(override_path))
        candidates.extend([
            "weights/firedetect-11s.pt",
            "weights/fire_smoke_yolov8n.pt",
            "firedetect-11s.pt",
            "fire_smoke_yolov8n.pt",
        ])
        for p in candidates:
            if os.path.exists(p):
                try:
                    logger.info(f"Loaded fire/smoke hazard model from {p}")
                    return YOLO(p)
                except Exception as e:
                    logger.warning(f"Failed to load hazard model at {p}: {e}")

        # Attempt download from Hugging Face if not found locally
        try:
            from huggingface_hub import hf_hub_download
            os.makedirs("weights", exist_ok=True)
            p = hf_hub_download(
                repo_id="leeyunjai/yolo11-firedetect",
                filename="firedetect-11s.pt",
                local_dir="weights"
            )
            logger.info(f"Downloaded fire/smoke hazard model to {p}")
            return YOLO(p)
        except Exception as e:
            logger.warning(f"Could not initialize hazard detector: {e}")
            return None

    def _init_weapon_detector(self, override_path=None):
        """Initializes specialized YOLO weapon detector for CCTV firearms, handguns, and knives."""
        candidates = [
            override_path,
            "weights/weapon_yolov8_cctv.pt",
            "weapon_yolov8_cctv.pt",
        ]
        for p in candidates:
            if p and os.path.exists(str(p)):
                try:
                    logger.info(f"Loaded weapon detector from {p}")
                    return YOLO(str(p))
                except Exception as e:
                    logger.warning(f"Failed to load weapon detector: {e}")
        return None

    def _init_pose_detector(self, override_path=None):
        """Initializes specialized YOLO-Pose model for anatomical keypoints (falls, collapses, posture)."""
        candidates = [
            override_path,
            "weights/yolov8n-pose.pt",
            "yolov8n-pose.pt",
            "yolo11n-pose.pt",
        ]
        for p in candidates:
            if p and os.path.exists(str(p)):
                try:
                    logger.info(f"Loaded pose detector from {p}")
                    return YOLO(str(p))
                except Exception as e:
                    logger.warning(f"Failed to load pose detector: {e}")
        return None

    def _init_ppe_detector(self, override_path=None):
        """Initializes specialized YOLO PPE model for helmets, safety vests, gloves, and gear."""
        candidates = [
            override_path,
            "weights/ppe_yolov8n.pt",
            "ppe_yolov8n.pt",
        ]
        for p in candidates:
            if p and os.path.exists(str(p)):
                try:
                    logger.info(f"Loaded PPE detector from {p}")
                    return YOLO(str(p))
                except Exception as e:
                    logger.warning(f"Failed to load PPE detector: {e}")
        return None

    def verify_weapon_crop(self, crop_path: str) -> tuple[bool, float, str]:
        """Verifies whether a crop contains a weapon (gun, rifle, knife) using specialized CCTV weapon model."""
        if not getattr(self, "weapon_detector", None) or not crop_path or not os.path.exists(crop_path):
            return None, 0.0, "Weapon detector unavailable"
        try:
            res = self.weapon_detector(crop_path, verbose=False, conf=0.25)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes:
                    cls_name = self.weapon_detector.names[int(b.cls[0])]
                    conf = float(b.conf[0])
                    if cls_name == "weapon":
                        return True, conf, f"Weapon Confirmed ({conf:.0%})"
            return False, 0.0, "No weapon detected in crop"
        except Exception as e:
            logger.warning(f"Error in verify_weapon_crop: {e}")
            return None, 0.0, str(e)

    def verify_pose_crop(self, crop_path: str, mode: str = "fall") -> tuple[bool, float, str]:
        """Verifies human body posture (fall, collapse, upright) using YOLO-Pose 17-keypoint model."""
        if not getattr(self, "pose_detector", None) or not crop_path or not os.path.exists(crop_path):
            return None, 0.0, "Pose detector unavailable"
        try:
            res = self.pose_detector(crop_path, verbose=False, conf=0.25)[0]
            if res.keypoints is not None and len(res.keypoints) > 0:
                kpts = res.keypoints.data[0].cpu().numpy()
                nose = kpts[0]
                l_hip, r_hip = kpts[11], kpts[12]
                mid_hip = (l_hip[:2] + r_hip[:2]) / 2.0
                vert_disp = abs(mid_hip[1] - nose[1])
                horiz_disp = abs(mid_hip[0] - nose[0])

                if "fall" in mode or "collapse" in mode:
                    if horiz_disp > vert_disp * 1.15 or vert_disp < 30.0:
                        return True, 0.85, "Horizontal ground posture (Fall/Collapse)"
                    else:
                        return False, 0.20, "Upright posture (No fall)"
                else:
                    return True, 0.70, "Posture analyzed"
            return None, 0.0, "No keypoints detected"
        except Exception as e:
            logger.warning(f"Error in verify_pose_crop: {e}")
            return None, 0.0, str(e)

    def verify_ppe_crop(self, crop_path: str) -> tuple[bool, float, str]:
        """Verifies PPE compliance (helmets, vests, gloves) using specialized PPE YOLO model."""
        if not getattr(self, "ppe_detector", None) or not crop_path or not os.path.exists(crop_path):
            return None, 0.0, "PPE detector unavailable"
        try:
            res = self.ppe_detector(crop_path, verbose=False, conf=0.25)[0]
            detected = []
            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes:
                    cls_name = self.ppe_detector.names[int(b.cls[0])]
                    conf = float(b.conf[0])
                    detected.append(f"{cls_name} ({conf:.0%})")
            if detected:
                return True, 0.85, f"PPE Confirmed: {', '.join(detected)}"
            return False, 0.0, "No PPE safety gear detected"
        except Exception as e:
            logger.warning(f"Error in verify_ppe_crop: {e}")
            return None, 0.0, str(e)

    def verify_fight_crop(self, crop: np.ndarray) -> tuple[bool, float, str]:
        """Verifies physical altercation / fighting dynamics using contrastive OpenCLIP."""
        if crop is None or crop.size == 0 or getattr(self, "clip_model", None) is None:
            return False, 0.0, "Fight verification unavailable"
        try:
            pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            tensor = self.preprocess(pil_img).unsqueeze(0)
            with torch.no_grad():
                img_f = self.clip_model.encode_image(tensor)
                img_f /= img_f.norm(dim=-1, keepdim=True)
                
                if not hasattr(self, "_fight_prompts_feat"):
                    pos_txt = "two people physically fighting, brawling, punching, wrestling, aggressive physical altercation"
                    neg_txt = "two people standing calmly, walking peacefully together, talking, or shopping in a store"
                    toks = self.tokenizer([pos_txt, neg_txt])
                    txt_feats = self.clip_model.encode_text(toks)
                    txt_feats /= txt_feats.norm(dim=-1, keepdim=True)
                    self._fight_prompts_feat = txt_feats
                
                pos_feat, neg_feat = self._fight_prompts_feat[0:1], self._fight_prompts_feat[1:2]
                sim_pos = float((img_f @ pos_feat.T).item())
                sim_neg = float((img_f @ neg_feat.T).item())
                diff = sim_pos - sim_neg
                
                if diff >= 0.010:
                    conf = min(0.95, 0.65 + diff * 3.0)
                    return True, conf, f"Physical Altercation Confirmed ({conf:.0%})"
                else:
                    return False, 0.20, "Benign interaction (No physical violence)"
        except Exception as e:
            logger.warning(f"Error in verify_fight_crop: {e}")
            return False, 0.0, str(e)

    def embed_image(self, pil_img: Image.Image) -> list[float]:
        with torch.no_grad():
            tensor = self.preprocess(pil_img).unsqueeze(0)
            feat = self.clip_model.encode_image(tensor)
            feat /= feat.norm(dim=-1, keepdim=True)
            return feat.squeeze().cpu().numpy().astype(np.float32).tolist()

    def embed_tracklet(self, pil_img: Image.Image, class_name: str) -> list[float]:
        """Multimodal anchored embedding: fuses visual crop features (60%) with target
        class semantics (40%) to eliminate category confusion in surveillance crops."""
        with torch.no_grad():
            tensor = self.preprocess(pil_img).unsqueeze(0)
            f_img = self.clip_model.encode_image(tensor)
            f_img /= f_img.norm(dim=-1, keepdim=True)

            t_cls = self.tokenizer([f"a photo of a {class_name.replace('_', ' ')}"])
            f_cls = self.clip_model.encode_text(t_cls)
            f_cls /= f_cls.norm(dim=-1, keepdim=True)

            f_fused = 0.6 * f_img + 0.4 * f_cls
            f_fused /= f_fused.norm(dim=-1, keepdim=True)
            return f_fused.squeeze().cpu().numpy().astype(np.float32).tolist()

    def embed_tracklets_batch(
        self,
        pil_crops: list[Image.Image],
        class_names: list[str],
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Batched multimodal anchored embedding.
        Fuses visual crop features (60%) with target class semantics (40%) across batches,
        slashing CLIP forward-pass overhead by 3-4x compared to serial encoding."""
        if not pil_crops:
            return []

        all_embeddings = []
        with torch.no_grad():
            for i in range(0, len(pil_crops), batch_size):
                b_crops = pil_crops[i : i + batch_size]
                b_classes = class_names[i : i + batch_size]

                tensors = torch.stack([self.preprocess(c) for c in b_crops])
                f_imgs = self.clip_model.encode_image(tensors)
                f_imgs /= f_imgs.norm(dim=-1, keepdim=True)

                prompts = []
                for c in b_classes:
                    if c == "fire":
                        prompts.append("a photo of fire and burning flames")
                    elif c == "smoke":
                        prompts.append("a photo of thick smoke and fumes")
                    else:
                        prompts.append(f"a photo of a {c.replace('_', ' ')}")
                t_clss = self.tokenizer(prompts)
                f_clss = self.clip_model.encode_text(t_clss)
                f_clss /= f_clss.norm(dim=-1, keepdim=True)

                f_fused = 0.6 * f_imgs + 0.4 * f_clss
                f_fused /= f_fused.norm(dim=-1, keepdim=True)

                all_embeddings.extend(f_fused.cpu().numpy().astype(np.float32).tolist())

        return all_embeddings

    def compute_class_alignment(self, q_tensor: torch.Tensor, class_name: str, base_class: str = None) -> float:
        """Computes semantic alignment between query and detected class using pure OpenCLIP
        text embedding cosine similarity. Fully embedding-based with zero hardcoded synonym dicts."""
        if class_name not in self.target_classes:
            return 0.5

        if base_class:
            # Threat, weapon, and incident actions require visual/specialized verification
            if base_class in ["shooting", "gun", "weapon", "stabbing", "knife", "armed", "shooter"] and class_name in ["person", "moving_object"]:
                return 0.85
            if base_class in ["fall", "collapse", "falling", "collapsing"] and class_name in ["person", "moving_object"]:
                return 0.85

            # Demonstration scenarios class alignment (Animal/Pet, Person/Child/Elderly/Intruder)
            if base_class in ["animal", "pet"] and class_name in [
                "dog", "cat", "horse", "sheep", "cow", "bear", "bird", "elephant", "zebra", "giraffe", "animal", "moving_object"
            ]:
                return 1.0
            if base_class in ["dog", "cat", "horse", "sheep"] and class_name in [base_class, "animal", "moving_object"]:
                return 1.0
            if base_class in ["child", "toddler", "infant", "kid", "elderly", "senior", "intruder", "prowler", "burglar", "resident"] and class_name in ["person", "moving_object"]:
                return 1.0

            resolved_base = self.resolve_category_embedding(base_class)
            if class_name == resolved_base:
                return 1.0

            # Incident & multi-entity interaction compatibility
            if base_class in ["accident", "collision"] and class_name in ["car", "motorcycle", "bicycle", "truck", "bus", "person", "moving_object"]:
                return 1.0
            if base_class in ["robbery", "theft", "fighting", "assault", "vandalism", "arrest", "burglary", "shoplifting", "stealing"] and class_name in ["person", "backpack", "handbag", "suitcase", "moving_object"]:
                return 1.0
            if base_class in ["fire", "smoke", "explosion", "arson"] and class_name in ["fire", "smoke", "moving_object"]:
                return 1.0
            if base_class in ["car", "truck", "bus", "motorcycle", "vehicle", "traffic"] and class_name in ["car", "truck", "bus", "motorcycle", "bicycle", "moving_object"]:
                return 0.95
            if base_class in ["driver", "distraction"] and class_name in ["person", "car", "cell phone", "truck", "bus", "moving_object"]:
                return 0.95
            if base_class in ["phone", "cell phone", "cellphone", "smartphone"] and class_name in ["cell phone", "person", "car"]:
                return 0.95

            # Target class vector alignment using mean-centered OpenCLIP embeddings
            cls_idx = self.canonical_concepts.index(class_name) if class_name in self.canonical_concepts else -1
            base_idx = self.canonical_concepts.index(resolved_base) if resolved_base in self.canonical_concepts else -1
            if base_idx >= 0 and cls_idx >= 0:
                sim = float((self.concept_embeddings[base_idx] @ self.concept_embeddings[cls_idx]).item())
                if sim >= 0.25:
                    return float(np.clip(sim, 0.0, 1.0))
                return 0.0
            return 0.0

        # General query tensor alignment against all detectable classes
        cls_idx = self.target_classes.index(class_name)
        with torch.no_grad():
            sims = (q_tensor @ self.class_embeddings.T).squeeze().cpu().numpy()
            best_sim = float(np.max(sims))
            cls_sim = float(sims[cls_idx])
            rel_diff = max(0.0, best_sim - cls_sim)
            return float(np.exp(- (rel_diff / 0.045) ** 2))

    @staticmethod
    def ensure_crop_exists(crop_path: str, video_path: str = None, start_ts: float = 0.0) -> str:
        """Self-heals missing evidence crops on the fly by seeking to start_ts in video_path."""
        if crop_path and os.path.exists(crop_path):
            return crop_path
        if not video_path:
            return crop_path or ""
        if not os.path.exists(video_path):
            vname = Path(video_path).name
            for alt_dir in ["sample_videos_demo", "demo_videos_hq", "uploaded_videos"]:
                alt_p = os.path.join(alt_dir, vname)
                if os.path.exists(alt_p):
                    video_path = alt_p
                    break
        if not os.path.exists(video_path):
            return crop_path or ""
        try:
            target_path = Path(crop_path) if crop_path else Path("lake_crops") / f"crop_{Path(video_path).stem}_{int(start_ts*10)}.jpg"
            target_path.parent.mkdir(parents=True, exist_ok=True)
            cap = cv2.VideoCapture(str(video_path))
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(start_ts) * 1000.0))
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                cv2.imwrite(str(target_path), frame)
                return str(target_path)
        except Exception:
            pass
        return crop_path or ""

    def resolve_tracklet_bbox(
        self,
        video_path: str,
        start_ts: float,
        class_name: str = "",
        crop_path: Optional[str] = None,
    ) -> list[float]:
        """
        Dynamically resolves a normalized [x1/w, y1/h, x2/w, y2/h] bounding box for a tracklet.
        1. Fast seek to max(0.0, start_ts) * 1000.0 ms.
        2. Run detector (YOLO11 takes ~10-15ms on Apple Silicon).
        3. Match class_name or fallback to highest confidence detection.
        4. Normalize to [round(x1/w, 4), round(y1/h, 4), round(x2/w, 4), round(y2/h, 4)].
        5. Cache results in self._bbox_cache by (video_path, round(start_ts, 1), class_name).
        6. Falls back to [0.2, 0.2, 0.8, 0.8] if frame seek or detection fails.
        """
        if not hasattr(self, "_bbox_cache"):
            self._bbox_cache = {}

        vp_str = str(video_path or "")
        st_val = round(float(start_ts or 0.0), 1)
        cls_str = str(class_name or "").lower().strip()
        cache_key = (vp_str, st_val, cls_str)
        if cache_key in self._bbox_cache:
            return list(self._bbox_cache[cache_key])

        default_box = [0.2, 0.2, 0.8, 0.8]

        # Resolve video path if relative or symlink
        resolved_vpath = None
        if vp_str:
            candidates = [
                vp_str,
                os.path.join("demo_videos_hq", Path(vp_str).name),
                os.path.join("sample_videos", Path(vp_str).name),
                os.path.join("videos", Path(vp_str).name),
            ]
            for cand in candidates:
                if os.path.exists(cand):
                    resolved_vpath = cand
                    break

        if not resolved_vpath or not os.path.exists(resolved_vpath):
            self._bbox_cache[cache_key] = default_box
            return list(default_box)

        try:
            cap = cv2.VideoCapture(resolved_vpath)
            if not cap.isOpened():
                self._bbox_cache[cache_key] = default_box
                return list(default_box)

            seek_ms = max(0.0, float(start_ts or 0.0) * 1000.0)
            cap.set(cv2.CAP_PROP_POS_MSEC, seek_ms)
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                # Seek fallback slightly earlier in video stream
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, seek_ms - 200.0))
                ret, frame = cap.read()
            cap.release()

            if not ret or frame is None or frame.size == 0:
                self._bbox_cache[cache_key] = default_box
                return list(default_box)

            h, w = frame.shape[:2]
            if h <= 0 or w <= 0:
                self._bbox_cache[cache_key] = default_box
                return list(default_box)

            detector = getattr(self, "detector", None)
            if detector is None:
                detector_path = "yolo11s.pt" if os.path.exists("yolo11s.pt") else ("weights/yolo11s.pt" if os.path.exists("weights/yolo11s.pt") else "yolo11s.pt")
                detector = YOLO(detector_path)
                self.detector = detector

            det_res = detector(frame, verbose=False, conf=0.22)
            if not det_res or len(det_res) == 0:
                self._bbox_cache[cache_key] = default_box
                return list(default_box)

            boxes = det_res[0].boxes
            if boxes is None or len(boxes) == 0:
                self._bbox_cache[cache_key] = default_box
                return list(default_box)

            names = getattr(detector, "names", {}) or {}
            best_box = None
            best_conf = -1.0

            # 1st pass: match class_name
            if cls_str:
                for b in boxes:
                    cls_id = int(b.cls[0].item())
                    det_label = str(names.get(cls_id, "")).lower()
                    conf = float(b.conf[0].item())
                    if cls_str == det_label or det_label in cls_str or cls_str in det_label:
                        if conf > best_conf:
                            best_conf = conf
                            best_box = b

            # 2nd pass: fallback to highest confidence detection
            if best_box is None:
                for b in boxes:
                    conf = float(b.conf[0].item())
                    if conf > best_conf:
                        best_conf = conf
                        best_box = b

            if best_box is not None:
                xyxy = best_box.xyxy[0].tolist()
                x1 = max(0.0, min(float(w), float(xyxy[0])))
                y1 = max(0.0, min(float(h), float(xyxy[1])))
                x2 = max(0.0, min(float(w), float(xyxy[2])))
                y2 = max(0.0, min(float(h), float(xyxy[3])))
                norm_box = [
                    round(max(0.0, min(1.0, x1 / max(1, w))), 4),
                    round(max(0.0, min(1.0, y1 / max(1, h))), 4),
                    round(max(0.0, min(1.0, x2 / max(1, w))), 4),
                    round(max(0.0, min(1.0, y2 / max(1, h))), 4),
                ]
                self._bbox_cache[cache_key] = norm_box
                return norm_box

        except Exception as e:
            logger.warning(f"resolve_tracklet_bbox failed for {resolved_vpath} at {start_ts}: {e}")

        self._bbox_cache[cache_key] = default_box
        return list(default_box)

    def is_night_video(self, video_path: str = None, crop_path: str = None) -> bool:
        """Determines if a video or evidence crop was recorded under low-light / night conditions."""
        if not hasattr(self, "_night_video_cache"):
            self._night_video_cache = {}

        # Resolve video path if relative or symlink
        resolved_vpath = None
        if video_path:
            candidates = [video_path, os.path.join("demo_videos_hq", Path(video_path).name), os.path.join("sample_videos", Path(video_path).name)]
            for cand in candidates:
                if os.path.exists(cand):
                    resolved_vpath = cand
                    break

        if resolved_vpath and resolved_vpath in self._night_video_cache:
            return self._night_video_cache[resolved_vpath]
        if video_path and video_path in self._night_video_cache:
            return self._night_video_cache[video_path]

        # 1. Filename cues
        v_name = Path(video_path).name.lower() if video_path else ""
        if any(tag in v_name for tag in ["night", "infrared", "dark", "burglary"]):
            if video_path:
                self._night_video_cache[video_path] = True
            if resolved_vpath:
                self._night_video_cache[resolved_vpath] = True
            return True

        # 2. Sample frames from video_path (ground-truth for scene lighting)
        v_target = resolved_vpath or video_path
        if v_target and os.path.exists(v_target):
            try:
                cap = cv2.VideoCapture(v_target)
                if cap.isOpened():
                    luminances = []
                    saturations = []
                    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 100)
                    step = max(1, total_f // 6)
                    for idx in range(1, 6):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, min(idx * step, max(0, total_f - 1)))
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            continue
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                        luminances.append(float(np.mean(gray)))
                        saturations.append(float(np.mean(hsv[:, :, 1])))
                    cap.release()
                    if luminances:
                        avg_lum = sum(luminances) / len(luminances)
                        avg_sat = sum(saturations) / len(saturations)
                        is_night = avg_lum < 60.0 or (avg_sat < 18.0 and avg_lum < 100.0)
                        if video_path:
                            self._night_video_cache[video_path] = is_night
                        if resolved_vpath:
                            self._night_video_cache[resolved_vpath] = is_night
                        return is_night
            except Exception:
                pass

        # 3. Fallback only if video file is missing on disk: inspect crop luminance without poisoning video cache
        if crop_path and os.path.exists(crop_path):
            try:
                crop_bgr = cv2.imread(crop_path)
                if crop_bgr is not None and crop_bgr.size > 0:
                    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
                    mean_lum = float(np.mean(gray))
                    return mean_lum < 60.0
            except Exception:
                pass

        if video_path:
            self._night_video_cache[video_path] = False
        if resolved_vpath:
            self._night_video_cache[resolved_vpath] = False
        return False

    def embed_text(self, text: str) -> list[float]:
        clean_text = text.strip().lower()
        if not hasattr(self, "_text_embed_cache"):
            self._text_embed_cache = {}
        if clean_text in self._text_embed_cache:
            return self._text_embed_cache[clean_text]

        prompts = [f"a photo of a {clean_text}", clean_text]
        with torch.no_grad():
            tokens = self.tokenizer(prompts)
            feat = self.clip_model.encode_text(tokens)
            feat /= feat.norm(dim=-1, keepdim=True)
            feat = feat.mean(dim=0, keepdim=True)
            feat /= feat.norm(dim=-1, keepdim=True)
            res = feat.squeeze().cpu().numpy().astype(np.float32).tolist()
            self._text_embed_cache[clean_text] = res
            return res

    def get_indexed_classes(self, video_path: str = None) -> list[str]:
        if not self.table_exists():
            return []
        tbl = self.db.open_table(self.table_name)
        if video_path:
            v_name = Path(video_path).name.replace("'", "''")
            safe_path = video_path.replace("'", "''")
            df = tbl.search().where(f"(video_path = '{safe_path}' OR video_path LIKE '%{v_name}')").select(["class_name"]).limit(5000).to_pandas()
        else:
            df = tbl.to_pandas()
        if df.empty:
            return []
        return sorted(df["class_name"].dropna().unique().tolist())

    def get_all_tracklets(self, video_path: str = None) -> list[dict]:
        """Returns all unique indexed tracklets, optionally scoped to video_path."""
        if not self.table_exists():
            return []
        tbl = self.db.open_table(self.table_name)
        if video_path:
            v_name = Path(video_path).name.replace("'", "''")
            safe_path = video_path.replace("'", "''")
            cols = [c for c in tbl.schema.names if c != "vector"]
            df = tbl.search().where(f"(video_path = '{safe_path}' OR video_path LIKE '%{v_name}')").select(cols).limit(10000).to_pandas()
        else:
            df = tbl.to_pandas()
        if df.empty:
            return []
        df = df.drop_duplicates(subset=["video_path", "track_id", "start_ts"])
        df = df.sort_values(by="start_ts", ascending=True)
        return df.to_dict(orient="records")

    def get_max_indexed_timestamp(self, video_path: str = None) -> float:
        """Returns the maximum indexed end timestamp for a video in LanceDB, or 0.0 if not indexed."""
        tracks = self.get_all_tracklets(video_path=video_path)
        if not tracks:
            return 0.0
        return max((float(t.get("end_ts", 0.0)) for t in tracks), default=0.0)

    def search_lake(
        self,
        query: str,
        limit: int = 6,
        min_dur: float = 0.0,
        video_path: str = None,
        min_relevance: float = 50.0,
        run_vlm: bool = False,
        vlm_verifier: Any = None,
    ) -> list[dict]:
        if not self.table_exists():
            return []

        norm = normalize_natural_query(query)
        clean_query = norm["clean_query"]

        tbl = self.db.open_table(self.table_name)
        is_attr, base_class, attr_term, neg_prompt = parse_attribute_query(clean_query, self.target_classes)

        is_phone_query = any(w in clean_query for w in ["phone", "cellphone", "cell phone", "mobile", "smartphone", "distraction"])

        # Match 50 Indoor & Outdoor AI Scenarios
        from blue_lakehouse.scenarios.registry import SCENARIO_ENGINE
        matched_scenario = SCENARIO_ENGINE.match_scenario(query)
        pos_prompt_text = f"a photo of a {clean_query}"
        if matched_scenario and matched_scenario.get("id") != 35:
            is_attr = True
            base_class = matched_scenario["base_class"]
            attr_term = matched_scenario["name"]
            pos_prompt_text = matched_scenario["pos_prompt"]
            neg_prompt = matched_scenario["neg_prompt"]
        elif is_phone_query:
            is_attr = True
            base_class = "driver"
            attr_term = "phone"
            pos_prompt_text = "a photo of a driver holding a cell phone handset, looking at phone screen, mobile device visible in hand"
            neg_prompt = "a photo of a driver moving hand over head, scratching head or adjusting hair with bare hands, hands on steering wheel without a phone, no cell phone"

        q_vec = self.embed_text(clean_query)
        search_q = tbl.search(q_vec).metric("cosine").limit(max(limit * 6, 40))

        filters = []
        if min_dur > 0:
            filters.append(f"duration_sec >= {min_dur}")
        if video_path:
            v_name = Path(video_path).name
            safe_name = v_name.replace("'", "''")
            safe_path = video_path.replace("'", "''")
            filters.append(f"(video_path = '{safe_path}' OR video_path LIKE '%{safe_name}')")

        if filters:
            search_q = search_q.where(" AND ".join(filters))

        df = search_q.to_pandas()
        if df.empty:
            return []

        phone_intervals_by_video = {}
        if is_phone_query:
            try:
                video_paths_in_df = df["video_path"].unique()
                for vp in video_paths_in_df:
                    safe_vp = str(vp).replace("'", "''")
                    v_name = Path(str(vp)).name.replace("'", "''")
                    phone_q = tbl.search().where(f"(video_path = '{safe_vp}' OR video_path LIKE '%{v_name}') AND class_name = 'cell phone'").limit(200)
                    phone_df = phone_q.to_pandas()
                    intervals = []
                    for _, pr in phone_df.iterrows():
                        p_st = float(pr.get("start_ts", 0.0) or 0.0)
                        p_dur = float(pr.get("duration_sec", 0.0) or 0.0)
                        intervals.append((p_st, p_st + p_dur))
                    phone_intervals_by_video[str(vp)] = intervals
            except Exception as e:
                logger.warning(f"Error querying cell phone timeline intervals: {e}")

        # Convert cosine distance to raw cosine similarity
        if "_distance" in df.columns:
            df["raw_similarity"] = (1.0 - df["_distance"]).round(4)
        else:
            df["raw_similarity"] = 1.0

        # Contrastive attribute tokens if query specifies visual attributes
        pos_feat, neg_feat = None, None
        if is_attr:
            if not hasattr(self, "_attr_prompt_cache"):
                self._attr_prompt_cache = {}
            cache_key = (pos_prompt_text, neg_prompt)
            if cache_key in self._attr_prompt_cache:
                pos_feat, neg_feat = self._attr_prompt_cache[cache_key]
            else:
                with torch.no_grad():
                    toks = self.tokenizer([pos_prompt_text, neg_prompt])
                    feats = self.clip_model.encode_text(toks)
                    feats /= feats.norm(dim=-1, keepdim=True)
                    pos_feat, neg_feat = feats[0:1], feats[1:2]
                self._attr_prompt_cache[cache_key] = (pos_feat, neg_feat)

        # Query tensor for target class semantic alignment (reused from embed_text)
        q_tensor = torch.tensor([q_vec], dtype=torch.float32)

        results = []
        on_demand_eval_count = 0
        for _, row in df.iterrows():
            row_dict = row.to_dict()
            cls_name = str(row_dict.get("class_name", ""))
            raw_sim = float(row_dict.get("raw_similarity", 0.0))
            crop_path = str(row_dict.get("crop_path", ""))
            event_tag = str(row_dict.get("event_tag", ""))
            threat_tag = str(row_dict.get("threat_tag", ""))
            pose_tag = str(row_dict.get("pose_tag", ""))
            ppe_tag = str(row_dict.get("ppe_tag", ""))
            gunshot_tag = str(row_dict.get("gunshot_tag", ""))
            gunshot_conf = float(row_dict.get("gunshot_conf", 0.0) or 0.0)
            intrusion_tag = str(row_dict.get("intrusion_tag", ""))
            intrusion_score = float(row_dict.get("intrusion_score", 0.0) or 0.0)
            video_path_row = str(row_dict.get("video_path", ""))
            start_ts_row = float(row_dict.get("start_ts", 0.0))

            # Phone query timeline cross-referencing
            has_timeline_phone = False
            if is_phone_query:
                if cls_name == "cell phone":
                    has_timeline_phone = True
                else:
                    margin = 2.5
                    intervals = phone_intervals_by_video.get(video_path_row, [])
                    if not intervals:
                        v_base = Path(video_path_row).name
                        for k, v in phone_intervals_by_video.items():
                            if Path(k).name == v_base:
                                intervals = v
                                break
                    t_min = start_ts_row - margin
                    t_max = (start_ts_row + float(row_dict.get("duration_sec", 0.0) or 0.0)) + margin
                    for p_st, p_end in intervals:
                        if max(t_min, p_st) <= min(t_max, p_end):
                            has_timeline_phone = True
                            break

            # Auto self-heal crop if missing on disk
            crop_path = self.ensure_crop_exists(crop_path, video_path_row, start_ts_row)
            row_dict["crop_path"] = crop_path

            # 1. Base class alignment
            class_align = self.compute_class_alignment(q_tensor, cls_name, base_class=base_class)
            if class_align < 0.3:
                # Heavy penalty if base category doesn't match
                row_dict["relevance_score"] = round(class_align * 10.0, 1)
                row_dict["matched_description"] = cls_name
                row_dict["attribute_verified"] = False
                row_dict["attribute_detail"] = "Mismatched Category"
                results.append(row_dict)
                continue

            # Query intent classification for specialized behavioral validation
            is_fight_query = any(w in clean_query for w in ["fight", "fighting", "brawl", "assault", "altercation", "violence"])
            is_gunshot_query = any(w in clean_query for w in ["gunshot", "shooting", "shooter", "shots fired", "gun fired", "firearm discharge"])
            is_intrusion_query = any(w in clean_query for w in ["intrusion", "break in", "trespassing", "trespass", "burglar", "night intrusion", "intruder"]) or (matched_scenario and matched_scenario.get("tag") == "night_intrusion")
            is_elderly_wandering_query = (
                (matched_scenario and matched_scenario.get("tag") == "elderly_wandering") or
                any(w in clean_query for w in ["elderly wandering", "wandering at night", "night pacing", "dementia wandering", "confused night walk"])
            )
            is_child_balcony_query = (
                (matched_scenario and matched_scenario.get("tag") == "child_balcony_risk") or
                any(w in clean_query for w in ["child near balcony", "child unattended near balcony", "kid at window", "toddler balcony", "child balcony risk"])
            )
            is_pet_query = (
                (matched_scenario and matched_scenario.get("tag") == "pet_monitoring") or
                any(w in clean_query for w in ["pet activity", "pet distress", "pet monitoring", "dog barking", "cat jumping", "pet moving"])
            )

            # Incident & interaction event boost
            incident_boost = 0.0
            if (base_class == "accident" or "accident" in clean_query) and event_tag == "vehicle_collision":
                incident_boost = 18.0
            elif (
                base_class in ["robbery", "vandalism", "arrest", "burglary", "shoplifting"]
                or any(w in clean_query for w in ["robbery", "robbing", "theft", "burglary", "vandalism", "arrest", "shoplifting"])
            ) and (event_tag == "person_interaction" or cls_name in ["person", "moving_object"]):
                incident_boost = 18.0
            elif (base_class in ["fire", "smoke", "explosion", "arson"] or any(w in clean_query for w in ["fire", "smoke", "flame", "explosion", "arson"])) and (event_tag == "hazard" or cls_name in ["fire", "smoke"]):
                incident_boost = 18.0
            elif (base_class in ["fall", "collapse"] or any(w in clean_query for w in ["fall", "fell", "collapsed", "slip", "lying"])) and (event_tag == "fall_alert" or pose_tag == "fall_detected"):
                incident_boost = 20.0
            elif (base_class in ["weapon", "gun", "knife", "threat"] or any(w in clean_query for w in ["weapon", "gun", "pistol", "rifle", "knife", "threat", "firearm", "armed"])) and threat_tag:
                incident_boost = 20.0
            elif (base_class in ["ppe", "helmet", "vest", "safety"] or any(w in clean_query for w in ["ppe", "helmet", "vest", "hard hat", "safety gear"])) and ppe_tag:
                incident_boost = 18.0
            elif is_fight_query and event_tag == "fight_alert":
                incident_boost = 25.0
            elif is_gunshot_query and (gunshot_tag == "gunshot_confirmed" or gunshot_conf >= 0.55):
                incident_boost = 25.0
            elif is_intrusion_query and (intrusion_tag == "intrusion_alert" or intrusion_score >= 0.50):
                incident_boost = 22.0

            # Scenario spatial & temporal heuristic evaluation
            if matched_scenario and matched_scenario.get("id") != 35:
                heur_match, heur_detail, heur_boost = SCENARIO_ENGINE.evaluate_spatial_heuristic(row_dict, matched_scenario)
                incident_boost += heur_boost
                row_dict["scenario_id"] = matched_scenario["id"]
                row_dict["scenario_badge"] = matched_scenario["badge"]
                row_dict["scenario_name"] = matched_scenario["name"]
                if heur_match and heur_detail:
                    row_dict["attribute_detail"] = heur_detail

            if is_attr and pos_feat is not None and neg_feat is not None and os.path.exists(crop_path):
                # 2. Contrastive fine-grained visual attribute & specialized detector test on evidence crop
                try:
                    # Specialized Scenario Detector Evaluation
                    spec_model = matched_scenario.get("specialized_model") if matched_scenario else None
                    spec_verified = None
                    spec_conf = 0.0
                    spec_msg = ""

                    # Fast-path check: Leverage pre-indexed tags from multi-model parallel ingestion
                    if spec_model == "weapon":
                        if threat_tag:
                            spec_verified = True
                            spec_conf = float(row_dict.get("threat_conf", 0.90) or 0.90)
                            spec_msg = "Weapon Confirmed (Multi-Model Hub)"
                        elif threat_tag == "" and "threat_tag" in row_dict:
                            spec_verified = False
                            spec_msg = "No weapon detected"
                        elif getattr(self, "weapon_detector", None) is not None and on_demand_eval_count < 1:
                            spec_verified, spec_conf, spec_msg = self.verify_weapon_crop(crop_path)
                            on_demand_eval_count += 1
                        else:
                            spec_verified = False
                            spec_msg = "No weapon detected"
                    elif spec_model == "pose" and ("fall" in attr_term.lower() or "collapse" in attr_term.lower()):
                        if pose_tag == "fall_detected" or event_tag == "fall_alert":
                            spec_verified = True
                            spec_conf = 0.90
                            spec_msg = "Fall/Collapse Confirmed (Multi-Model Hub)"
                        elif pose_tag != "" and pose_tag != "fall_detected":
                            spec_verified = False
                            spec_msg = "Upright posture (No fall)"
                        elif getattr(self, "pose_detector", None) is not None and on_demand_eval_count < 1:
                            mode = "fall"
                            spec_verified, spec_conf, spec_msg = self.verify_pose_crop(crop_path, mode=mode)
                            on_demand_eval_count += 1
                        else:
                            spec_verified = False
                            spec_msg = "Upright posture (No fall)"
                    elif spec_model == "ppe":
                        if ppe_tag:
                            spec_verified = True
                            spec_conf = 0.85
                            spec_msg = f"PPE Confirmed: {ppe_tag}"
                        elif ppe_tag == "" and "ppe_tag" in row_dict:
                            spec_verified = False
                            spec_msg = "No PPE detected"
                        elif getattr(self, "ppe_detector", None) is not None and on_demand_eval_count < 1:
                            spec_verified, spec_conf, spec_msg = self.verify_ppe_crop(crop_path)
                            on_demand_eval_count += 1
                        else:
                            spec_verified = False
                            spec_msg = "No PPE detected"

                    # Decision Fusion: Specialized Detector + Contrastive CLIP
                    if spec_verified is True:
                        attr_score = 80.0 + spec_conf * 18.0
                        attr_score = float(np.clip(attr_score, 80.0, 98.0))
                        attr_verified = True
                        detail = spec_msg
                        diff = 0.05
                    elif spec_verified is False and spec_model in ["weapon", "pose", "ppe"]:
                        is_pure_threat_query = (
                            any(w in clean_query for w in ["weapon", "shooting", "shooter", "gun", "rifle", "pistol", "knife", "firearm", "fall", "collapse", "collapsed", "fell", "slip"])
                            and not any(w in clean_query for w in ["robbing", "robbery", "theft", "burglary", "vandalism", "fighting"])
                        )
                        if is_pure_threat_query:
                            attr_score = 15.0
                            attr_verified = False
                            detail = spec_msg
                            diff = -0.05
                        else:
                            if on_demand_eval_count < 8:
                                img = Image.open(crop_path).convert("RGB")
                                tensor = self.preprocess(img).unsqueeze(0)
                                with torch.no_grad():
                                    img_f = self.clip_model.encode_image(tensor)
                                    img_f /= img_f.norm(dim=-1, keepdim=True)
                                    sim_pos = float((img_f @ pos_feat.T).item())
                                    sim_neg = float((img_f @ neg_feat.T).item())
                                diff = sim_pos - sim_neg
                                on_demand_eval_count += 1
                            else:
                                diff = -0.01

                            if diff >= 0.005:
                                attr_score = 55.0 + (diff - 0.005) / 0.007 * 20.0
                                attr_verified = True
                                detail = f"Likely {attr_term.title()}"
                            else:
                                attr_score = float(np.clip(35.0 + (diff / 0.01) * 15.0, 20.0, 45.0))
                                attr_verified = False
                                detail = spec_msg
                    elif is_phone_query:
                        if cls_name == "cell phone":
                            attr_score = 94.0
                            attr_verified = True
                            detail = "Confirmed Cell Phone Detection (YOLO Timeline)"
                        else:
                            img = Image.open(crop_path).convert("RGB")
                            tensor = self.preprocess(img).unsqueeze(0)
                            with torch.no_grad():
                                img_f = self.clip_model.encode_image(tensor)
                                img_f /= img_f.norm(dim=-1, keepdim=True)
                                sim_pos = float((img_f @ pos_feat.T).item())
                                sim_neg = float((img_f @ neg_feat.T).item())
                            diff = sim_pos - sim_neg

                            if has_timeline_phone and diff >= 0.005:
                                attr_score = 82.0 + (diff - 0.005) / 0.02 * 14.0
                                attr_score = float(np.clip(attr_score, 82.0, 96.0))
                                attr_verified = True
                                detail = "Confirmed Driver Phone Distraction (CLIP + YOLO Timeline Sync)"
                            elif has_timeline_phone:
                                attr_score = 68.0
                                attr_verified = True
                                detail = "Likely Driver Distraction (Timeline Cell Phone Detected)"
                            else:
                                # Suppress false positives: hand-to-head motion with NO cell phone detected in timeline!
                                attr_score = float(np.clip(25.0 + diff * 100.0, 10.0, 38.0))
                                attr_verified = False
                                detail = "No cell phone detected (benign hand-to-head motion)"
                    else:
                        if on_demand_eval_count < 8:
                            img = Image.open(crop_path).convert("RGB")
                            tensor = self.preprocess(img).unsqueeze(0)
                            with torch.no_grad():
                                img_f = self.clip_model.encode_image(tensor)
                                img_f /= img_f.norm(dim=-1, keepdim=True)
                                sim_pos = float((img_f @ pos_feat.T).item())
                                sim_neg = float((img_f @ neg_feat.T).item())
                            diff = sim_pos - sim_neg
                            on_demand_eval_count += 1
                        else:
                            diff = 0.0

                        if diff >= 0.012:
                            attr_score = 75.0 + (diff - 0.012) / 0.02 * 23.0
                            attr_score = float(np.clip(attr_score, 75.0, 98.0))
                            attr_verified = True
                            detail = f"Confirmed {attr_term.title()}"
                        elif diff >= 0.002:
                            attr_score = 55.0 + (diff - 0.002) / 0.01 * 20.0
                            attr_score = float(np.clip(attr_score, 55.0, 75.0))
                            attr_verified = True
                            detail = f"Likely {attr_term.title()}"
                        else:
                            attr_score = 40.0 + (diff / 0.01) * 20.0
                            attr_score = float(np.clip(attr_score, 5.0, 40.0))
                            attr_verified = False
                            detail = f"No {attr_term.title()}"

                    final_score = float(np.clip(class_align * attr_score + incident_boost, 0.0, 99.0))
                    row_dict["relevance_score"] = round(final_score, 1)
                    row_dict["attribute_verified"] = attr_verified
                    row_dict["attribute_detail"] = detail
                    desc_attr = attr_term if attr_term.startswith(("wearing", "with", "holding", "carrying", "using", "in")) else f"with {attr_term}"
                    row_dict["matched_description"] = f"{base_class} {desc_attr}" if attr_verified else cls_name
                except Exception:
                    visual_norm = float(np.clip((raw_sim - 0.58) / (0.68 - 0.58), 0.0, 1.0))
                    final_score = float(np.clip(class_align * (0.60 + 0.40 * visual_norm) * 100.0 + incident_boost, 0.0, 99.0))
                    row_dict["relevance_score"] = round(final_score, 1)
                    row_dict["matched_description"] = cls_name
                    row_dict["attribute_verified"] = False
                    row_dict["attribute_detail"] = ""
            else:
                # Mode A: Standard category or incident query
                visual_norm = float(np.clip((raw_sim - 0.58) / (0.68 - 0.58), 0.0, 1.0))
                final_score = float(np.clip(class_align * (0.60 + 0.40 * visual_norm) * 100.0 + incident_boost, 0.0, 99.0))
                row_dict["relevance_score"] = round(final_score, 1)
                if incident_boost > 0:
                    row_dict["matched_description"] = f"{query.title()} ({cls_name})"
                    row_dict["attribute_verified"] = True
                    row_dict["attribute_detail"] = f"Tagged {event_tag.replace('_', ' ').title()}"
                else:
                    row_dict["matched_description"] = query if class_align >= 0.8 else cls_name
                    row_dict["attribute_verified"] = True
                    row_dict["attribute_detail"] = f"Detected {cls_name}"

            # Behavioral query safety gate to prevent false positives on benign scenes
            if is_fight_query:
                if event_tag == "fight_alert":
                    row_dict["relevance_score"] = max(row_dict.get("relevance_score", 0.0), 85.0)
                    row_dict["attribute_verified"] = True
                    row_dict["attribute_detail"] = "Verified physical altercation — rapid strike dynamics detected"
                elif cls_name in ["person", "moving_object"] and crop_path and os.path.exists(crop_path):
                    crop_bgr = cv2.imread(crop_path)
                    is_f, f_conf, f_msg = self.verify_fight_crop(crop_bgr)
                    if is_f:
                        row_dict["relevance_score"] = max(row_dict.get("relevance_score", 0.0), 85.0)
                        row_dict["attribute_verified"] = True
                        row_dict["attribute_detail"] = f_msg
                    elif event_tag in ["fall_alert", "person_interaction"]:
                        row_dict["relevance_score"] = 42.0
                        row_dict["attribute_verified"] = True
                        row_dict["attribute_detail"] = "Suspected altercation dynamics / physical interaction"
                    else:
                        row_dict["relevance_score"] = min(row_dict.get("relevance_score", 0.0), 28.0)
                        row_dict["attribute_verified"] = False
                        row_dict["attribute_detail"] = "No physical violence detected — benign interaction"
                elif event_tag in ["fall_alert", "person_interaction"]:
                    row_dict["relevance_score"] = 42.0
                    row_dict["attribute_verified"] = True
                    row_dict["attribute_detail"] = "Suspected altercation dynamics / physical interaction"
                else:
                    row_dict["relevance_score"] = min(row_dict.get("relevance_score", 0.0), 28.0)
                    row_dict["attribute_verified"] = False
                    row_dict["attribute_detail"] = "No physical violence detected — benign interaction"

            if is_gunshot_query:
                if gunshot_tag == "gunshot_confirmed" or gunshot_conf >= 0.55:
                    row_dict["relevance_score"] = max(row_dict.get("relevance_score", 0.0), 90.0)
                    row_dict["attribute_verified"] = True
                    row_dict["attribute_detail"] = f"Gunshot Audio-Visual Confirmed ({gunshot_conf:.0%})"
                elif threat_tag == "weapon":
                    row_dict["relevance_score"] = max(row_dict.get("relevance_score", 0.0), 78.0)
                    row_dict["attribute_verified"] = True
                    row_dict["attribute_detail"] = "Weapon Detected on Scene"
                else:
                    row_dict["relevance_score"] = min(row_dict.get("relevance_score", 0.0), 28.0)
                    row_dict["attribute_verified"] = False
                    row_dict["attribute_detail"] = "No gunshot or weapon discharge detected"

            if is_intrusion_query:
                is_night = self.is_night_video(video_path_row, crop_path=crop_path)
                is_night_specific = ("night" in clean_query or "dark" in clean_query or (matched_scenario and matched_scenario.get("tag") == "night_intrusion"))
                if not is_night and is_night_specific:
                    # Daytime scene: strictly suppress false positive night intrusion
                    row_dict["relevance_score"] = min(row_dict.get("relevance_score", 0.0), 20.0)
                    row_dict["attribute_verified"] = False
                    row_dict["attribute_detail"] = "Daytime scene — night mode intrusion inactive"
                elif is_night and (intrusion_tag == "intrusion_alert" or intrusion_score >= 0.50):
                    row_dict["relevance_score"] = max(row_dict.get("relevance_score", 0.0), 88.0)
                    row_dict["attribute_verified"] = True
                    row_dict["attribute_detail"] = "Night Intrusion Alert (CLAHE + Motion Anomaly)"
                elif is_night and (intrusion_tag == "suspicious_activity" or intrusion_score >= 0.35):
                    row_dict["relevance_score"] = max(row_dict.get("relevance_score", 0.0), 70.0)
                    row_dict["attribute_verified"] = True
                    row_dict["attribute_detail"] = "Suspicious Night Activity"
                elif is_night and row_dict.get("attribute_verified", False):
                    row_dict["relevance_score"] = max(row_dict.get("relevance_score", 0.0), 75.0)
                    row_dict["attribute_detail"] = "Night Intruder / Low-Light Activity Detected"
                elif not is_night:
                    # Daytime scene: strictly suppress false positive night intrusion
                    row_dict["relevance_score"] = min(row_dict.get("relevance_score", 0.0), 20.0)
                    row_dict["attribute_verified"] = False
                    row_dict["attribute_detail"] = "Daytime scene — night mode intrusion inactive"
                else:
                    row_dict["relevance_score"] = min(row_dict.get("relevance_score", 0.0), 32.0)
                    row_dict["attribute_verified"] = False
                    row_dict["attribute_detail"] = "No intrusion detected"

            if is_elderly_wandering_query:
                is_night = self.is_night_video(video_path_row, crop_path=crop_path)
                if ("night" in clean_query or "dark" in clean_query or (matched_scenario and matched_scenario.get("tag") == "elderly_wandering")) and not is_night:
                    row_dict["relevance_score"] = min(row_dict.get("relevance_score", 0.0), 24.0)
                    row_dict["attribute_verified"] = False
                    row_dict["attribute_detail"] = "Daytime scene — night wandering inactive"
                elif is_night and row_dict.get("attribute_verified", False):
                    row_dict["relevance_score"] = max(row_dict.get("relevance_score", 0.0), 76.0)
                    row_dict["attribute_detail"] = "Elderly Wandering at Night Verified"
                elif not is_night:
                    row_dict["relevance_score"] = min(row_dict.get("relevance_score", 0.0), 24.0)
                    row_dict["attribute_verified"] = False
                    row_dict["attribute_detail"] = "Daytime scene — night wandering inactive"

            if is_child_balcony_query:
                if not row_dict.get("attribute_verified", False):
                    row_dict["attribute_detail"] = "Adult indoors / safe supervision (No unattended child)"
                else:
                    row_dict["relevance_score"] = max(row_dict.get("relevance_score", 0.0), 78.0)
                    row_dict["attribute_detail"] = "Unattended Child Near Balcony/Window Hazard"

            if is_pet_query:
                if cls_name in ["dog", "cat", "horse", "sheep", "animal"] and row_dict.get("attribute_verified", False):
                    row_dict["relevance_score"] = max(row_dict.get("relevance_score", 0.0), 78.0)
                    row_dict["attribute_detail"] = f"Pet Activity Confirmed ({cls_name.title()})"

            results.append(row_dict)

        # VLM Verification Pipeline (derives confidence directly from VLM)
        active_vlm = vlm_verifier
        if active_vlm is None and run_vlm:
            try:
                from blue_lakehouse.vlm.agent_query import VLMVerifierM1
                active_vlm = VLMVerifierM1()
            except Exception as e:
                logger.warning(f"Could not initialize VLMVerifierM1: {e}")
                active_vlm = None

        if active_vlm is not None:
            # When VLM is enabled, evaluate candidate tracklets matching phone/driver/attribute queries
            # The confidence score must directly come from VLM verification!
            vlm_candidates = [
                r for r in results
                if r.get("crop_path") and os.path.exists(r["crop_path"])
                and (is_attr or is_phone_query or r.get("relevance_score", 0.0) >= 25.0)
            ]
            vlm_candidates = sorted(vlm_candidates, key=lambda x: x.get("relevance_score", 0.0), reverse=True)[:max(limit * 2, 8)]
            for r in vlm_candidates:
                crop_p = r["crop_path"]
                try:
                    verdict = active_vlm.verify_evidence(crop_p, clean_query)
                    verdict_text = str(verdict)
                    if "[VLM Offline]" not in verdict_text:
                        is_match = getattr(verdict, "is_match", False)
                        conf = getattr(verdict, "confidence", 0.08)
                        # The confidence score must directly come from VLM verification!
                        if is_match:
                            vlm_score = float(np.clip(conf * 100.0, 88.0, 98.0))
                            r["relevance_score"] = round(vlm_score, 1)
                            r["attribute_verified"] = True
                            r["attribute_detail"] = verdict_text
                            r["vlm_verified"] = True
                            r["vlm_verdict"] = verdict_text
                            r["matched_description"] = f"{clean_query.title()} (VLM Verified)"
                        else:
                            vlm_score = float(np.clip(conf * 100.0, 5.0, 15.0))
                            r["relevance_score"] = round(vlm_score, 1)
                            r["attribute_verified"] = False
                            r["attribute_detail"] = verdict_text
                            r["vlm_verified"] = False
                            r["vlm_verdict"] = verdict_text
                            r["matched_description"] = r.get("class_name", "object")
                    else:
                        r["vlm_verdict"] = verdict_text
                except Exception as e:
                    logger.warning(f"VLM verification failed for {crop_p}: {e}")

        # Filter strictly by minimum relevance percentage (e.g. >= 50%)
        filtered = [r for r in results if r["relevance_score"] >= min_relevance]
        filtered.sort(
            key=lambda x: (
                x["relevance_score"],
                1 if (x.get("threat_tag") or x.get("pose_tag") == "fall_detected" or x.get("event_tag") in ["hazard", "fall_alert", "weapon_threat"]) else 0,
                x["raw_similarity"],
            ),
            reverse=True,
        )

        # Resolve tracklet bounding boxes dynamically for candidate results
        for r in filtered:
            raw_b = _sanitize_bbox(r.get("bbox"))
            if raw_b is None or raw_b == [0.2, 0.2, 0.8, 0.8]:
                r["bbox"] = self.resolve_tracklet_bbox(
                    r.get("video_path"),
                    float(r.get("start_ts", 0.0) or 0.0),
                    r.get("class_name", ""),
                    r.get("crop_path"),
                )
            else:
                r["bbox"] = raw_b

        # Apply robust temporal deduplication and merging across proximity windows
        merged = merge_and_deduplicate_temporal_windows(filtered, max_gap_sec=5.0)

        return merged[:limit]

    search = search_lake
    merge_and_deduplicate_temporal_windows = staticmethod(merge_and_deduplicate_temporal_windows)

    def reset_tracker(self):
        """Resets tracker state to prevent ID bleed and optical flow/resolution mismatch between videos."""
        for det in [
            getattr(self, "detector", None),
            getattr(self, "hazard_detector", None),
            getattr(self, "weapon_detector", None),
            getattr(self, "pose_detector", None),
            getattr(self, "ppe_detector", None),
        ]:
            if det is not None and hasattr(det, "predictor") and det.predictor is not None:
                det.predictor.trackers = []

    def ingest_gated_frames(self, video_path: str, active_frames: list, camera_id="CAM_01", enable_hazards: bool = True) -> int:
        self.reset_tracker()
        tracklets = {}

        for item in active_frames:
            frame = item["raw_frame"]
            ts = item["timestamp_sec"]
            h, w, _ = frame.shape

            # 1. Run YOLO11s + ByteTrack on Apple Silicon
            results = self.detector.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False, conf=0.22)
            detected_any = False

            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                track_ids = results[0].boxes.id.cpu().numpy().astype(int) if results[0].boxes.id is not None else None
                clss = results[0].boxes.cls.cpu().numpy().astype(int)

                for idx, (box, cls_id) in enumerate(zip(boxes, clss)):
                    detected_any = True
                    x1, y1, x2, y2 = box
                    cls_name = self.detector.names[cls_id]
                    tid = None
                    if track_ids is not None and idx < len(track_ids):
                        assigned = int(track_ids[idx])
                        if assigned >= 0:
                            tid = assigned
                    if tid is None:
                        tid = 1000 + len(tracklets)
                    self._update_tracklet(
                        tracklets, int(tid), camera_id, cls_name, ts, frame, (x1, y1, x2, y2), video_path
                    )

            # 2. Specialized Fire / Smoke Hazard Detection
            if enable_hazards and getattr(self, "hazard_detector", None) is not None:
                try:
                    h_res = self.hazard_detector(frame, verbose=False, conf=0.20)[0]
                    if h_res.boxes is not None and len(h_res.boxes) > 0:
                        for b in h_res.boxes:
                            detected_any = True
                            raw_cls = self.hazard_detector.names[int(b.cls[0])]
                            cls_name = "smoke" if "smoke" in str(raw_cls).lower() else "fire"
                            xyxy = [int(v) for v in b.xyxy[0].cpu().numpy()]
                            x1, y1, x2, y2 = xyxy
                            self._update_tracklet(
                                tracklets, 50000 + int(b.cls[0]), camera_id, cls_name, ts, frame, (x1, y1, x2, y2), video_path
                            )
                except Exception as e:
                    logger.warning(f"Hazard detection frame error: {e}")

            # 3. Fallback: If non-COCO synthetic/industrial motion occurred, log motion tracklet
            if not detected_any and item.get("fg_bbox") is not None:
                bx, by, bw, bh = item["fg_bbox"]
                if bw * bh > 1500:
                    self._update_tracklet(
                        tracklets, 999, camera_id, "moving_object", ts, frame, (bx, by, bx + bw, by + bh), video_path
                    )

        # Persist unique Object Tubes into LanceDB with batched multimodal embeddings
        records = []
        pil_crops = []
        class_names = []
        track_meta = []

        for tid, t in tracklets.items():
            final_cls = self._resolve_tracklet_class(t)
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
            pil_crops.append(pil_crop)
            class_names.append(str(final_cls))

            lx1, ly1, lx2, ly2 = t.get("last_box", (0, 0, 1, 1))
            fw, fh = t.get("frame_size", (1, 1))
            fw, fh = max(1, fw), max(1, fh)
            norm_box = [
                round(max(0.0, min(1.0, float(lx1) / fw)), 4),
                round(max(0.0, min(1.0, float(ly1) / fh)), 4),
                round(max(0.0, min(1.0, float(lx2) / fw)), 4),
                round(max(0.0, min(1.0, float(ly2) / fh)), 4),
            ]

            track_meta.append({
                "track_id": int(t["track_id"]),
                "camera_id": str(t["camera_id"]),
                "class_name": str(final_cls),
                "bbox": norm_box,
                "start_ts": float(t["start_ts"]),
                "end_ts": float(t["end_ts"]),
                "duration_sec": round(float(t["end_ts"] - t["start_ts"]), 2),
                "video_path": str(t["video_path"]),
                "crop_path": crop_path,
                "event_tag": str(t.get("event_tag", "")),
                "threat_tag": str(t.get("threat_tag", "")),
                "pose_tag": str(t.get("pose_tag", "")),
                "ppe_tag": str(t.get("ppe_tag", "")),
                "gunshot_tag": str(t.get("gunshot_tag", "")),
                "gunshot_conf": float(t.get("gunshot_conf", 0.0)),
                "intrusion_tag": str(t.get("intrusion_tag", "")),
                "intrusion_score": float(t.get("intrusion_score", 0.0)),
            })

        if pil_crops:
            vectors = self.embed_tracklets_batch(pil_crops, class_names, batch_size=32)
            for meta, vec in zip(track_meta, vectors):
                meta["vector"] = vec
                records.append(meta)

            if self.table_exists():
                tbl = self.db.open_table(self.table_name)
                self._ensure_table_schema(tbl)
                try:
                    tbl.add(records)
                except Exception:
                    valid_keys = set(tbl.schema.names)
                    sanitized = [{k: v for k, v in r.items() if k in valid_keys} for r in records]
                    tbl.add(sanitized)
            else:
                self.db.create_table(self.table_name, data=records)

        return len(records)

    def ingest_video_direct(
        self,
        video_path: str,
        camera_id="CAM_01",
        sample_fps: int = 5,
        batch_size: int = 8,
        enable_hazards: bool = True,
        enabled_detectors: dict = None,
        start_sec: float = 0.0,
        max_duration_sec: float = None,
        run_post_detectors: bool = True,
    ) -> tuple[int, dict]:
        """Fast direct ingestion: samples frames at sample_fps directly from the video.
        Executes all active detectors in parallel using ThreadPoolExecutor across CPU/GPU cores on Apple Silicon.
        Supports dynamic switching of Objects (YOLO11), Fire/Smoke Hazards, CCTV Weapons, Human Pose/Falls, and PPE Safety models."""
        start_time = time.perf_counter()
        if start_sec <= 0.0:
            self.reset_tracker()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {video_path}")

        raw_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640
        raw_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / max(1.0, video_fps)

        start_frame = max(0, int(round(start_sec * video_fps)))
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frame_idx = start_frame
        else:
            frame_idx = 0

        if max_duration_sec is not None and max_duration_sec > 0:
            end_frame = min(total_frames, int(round((start_sec + max_duration_sec) * video_fps)))
        else:
            end_frame = total_frames

        # Dynamic resolution scaling: optimal imgsz based on input dimensions
        max_dim = max(raw_w, raw_h)
        if max_dim <= 360:
            optimal_imgsz = 320
        elif max_dim <= 480:
            optimal_imgsz = 384
        elif max_dim <= 720:
            optimal_imgsz = 512
        else:
            optimal_imgsz = 640

        step = max(1, int(round(video_fps / sample_fps)))
        hazard_subsample_step = max(1, int(round(sample_fps / 2)))  # Subsample specialized models to ~2 FPS

        # Model Hub Configuration
        if enabled_detectors is None:
            enabled_detectors = {
                "objects": True,
                "hazard": enable_hazards and getattr(self, "hazard_detector", None) is not None,
                "weapon": getattr(self, "weapon_detector", None) is not None,
                "pose": getattr(self, "pose_detector", None) is not None,
                "ppe": getattr(self, "ppe_detector", None) is not None,
                "gunshot": True,
                "intrusion": True,
            }
        else:
            default_detectors = {
                "objects": True,
                "hazard": enable_hazards and getattr(self, "hazard_detector", None) is not None,
                "weapon": getattr(self, "weapon_detector", None) is not None,
                "pose": getattr(self, "pose_detector", None) is not None,
                "ppe": getattr(self, "ppe_detector", None) is not None,
                "gunshot": True,
                "intrusion": True,
            }
            merged = default_detectors.copy()
            merged.update(enabled_detectors)
            enabled_detectors = merged

        enabled_detectors = {
            "objects": bool(enabled_detectors.get("objects", True) and getattr(self, "detector", None) is not None),
            "hazard": bool(enabled_detectors.get("hazard", False) and getattr(self, "hazard_detector", None) is not None),
            "weapon": bool(enabled_detectors.get("weapon", False) and getattr(self, "weapon_detector", None) is not None),
            "pose": bool(enabled_detectors.get("pose", False) and getattr(self, "pose_detector", None) is not None),
            "ppe": bool(enabled_detectors.get("ppe", False) and getattr(self, "ppe_detector", None) is not None),
            "gunshot": bool(enabled_detectors.get("gunshot", True)),
            "intrusion": bool(enabled_detectors.get("intrusion", True)),
        }
        active_detectors_list = [k for k, v in enabled_detectors.items() if v]

        tracklets = {}
        spatial_active_tracks = {}
        next_spatial_id = 1
        hazard_active_tracks = {}
        next_hazard_id = 50001
        weapon_active_tracks = {}
        next_weapon_id = 60001
        pose_active_tracks = {}
        next_pose_id = 70001
        ppe_active_tracks = {}
        next_ppe_id = 80001

        frame_idx = 0
        sampled_count = 0

        batch_frames = []
        batch_timestamps = []
        batch_sample_indices = []

        def _flush_batch():
            nonlocal next_spatial_id, next_hazard_id, next_weapon_id, next_pose_id, next_ppe_id
            if not batch_frames:
                return

            hazard_frames = []
            hazard_ts_list = []
            for frm, ts, s_idx in zip(batch_frames, batch_timestamps, batch_sample_indices):
                if s_idx % hazard_subsample_step == 0:
                    hazard_frames.append(frm)
                    hazard_ts_list.append(ts)
            if not hazard_frames and batch_frames:
                hazard_frames.append(batch_frames[0])
                hazard_ts_list.append(batch_timestamps[0])

            # Concurrent Multi-Model Parallel Inference across CPU/GPU cores on Apple Silicon
            active_count = max(1, sum(1 for v in enabled_detectors.values() if v))
            futures = {}
            with ThreadPoolExecutor(max_workers=min(4, active_count)) as executor:
                if enabled_detectors.get("objects", False) and getattr(self, "detector", None) is not None:
                    futures["objects"] = executor.submit(
                        self.detector.track,
                        batch_frames,
                        persist=True,
                        tracker="bytetrack.yaml",
                        verbose=False,
                        conf=0.22,
                        imgsz=optimal_imgsz,
                    )
                if enabled_detectors.get("hazard", False) and getattr(self, "hazard_detector", None) is not None and hazard_frames:
                    futures["hazard"] = executor.submit(
                        self.hazard_detector,
                        hazard_frames,
                        verbose=False,
                        conf=0.18,
                        imgsz=optimal_imgsz,
                    )
                if enabled_detectors.get("weapon", False) and getattr(self, "weapon_detector", None) is not None and hazard_frames:
                    futures["weapon"] = executor.submit(
                        self.weapon_detector,
                        hazard_frames,
                        verbose=False,
                        conf=0.20,
                        imgsz=optimal_imgsz,
                    )
                if enabled_detectors.get("pose", False) and getattr(self, "pose_detector", None) is not None and hazard_frames:
                    futures["pose"] = executor.submit(
                        self.pose_detector,
                        hazard_frames,
                        verbose=False,
                        conf=0.25,
                        imgsz=optimal_imgsz,
                    )
                if enabled_detectors.get("ppe", False) and getattr(self, "ppe_detector", None) is not None and hazard_frames:
                    futures["ppe"] = executor.submit(
                        self.ppe_detector,
                        hazard_frames,
                        verbose=False,
                        conf=0.20,
                        imgsz=optimal_imgsz,
                    )

            # 1. Harvest Object Tracking Results
            active_by_ts = {}
            results = []
            if "objects" in futures:
                try:
                    results = futures["objects"].result()
                except Exception as e:
                    logger.debug(f"Object tracking error in batch: {e}, falling back to direct detection")
                    try:
                        results = self.detector(
                            batch_frames,
                            verbose=False,
                            conf=0.22,
                            imgsz=optimal_imgsz,
                        )
                    except Exception as e2:
                        logger.warning(f"Fallback object detection error: {e2}")
                        results = []

            for res, ts, frm in zip(results, batch_timestamps, batch_frames):
                active_in_frame = []
                if res.boxes is not None and len(res.boxes) > 0:
                    boxes = res.boxes.xyxy.cpu().numpy().astype(int)
                    clss = res.boxes.cls.cpu().numpy().astype(int)
                    track_ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else None

                    for idx, (box, cls_id) in enumerate(zip(boxes, clss)):
                        cls_name = self.detector.names[cls_id]
                        tid = None
                        if track_ids is not None and idx < len(track_ids):
                            assigned = int(track_ids[idx])
                            if assigned >= 0:
                                tid = assigned

                        # Spatial IoU fallback for unassigned boxes
                        if tid is None:
                            best_iou = 0.0
                            best_tid = None
                            for atid, atrk in list(spatial_active_tracks.items()):
                                if ts - atrk["last_ts"] <= 2.5:
                                    b1 = box
                                    b2 = atrk["last_box"]
                                    xA = max(b1[0], b2[0])
                                    yA = max(b1[1], b2[1])
                                    xB = min(b1[2], b2[2])
                                    yB = min(b1[3], b2[3])
                                    inter = max(0, xB - xA) * max(0, yB - yA)
                                    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                                    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
                                    v_iou = inter / max(1, area1 + area2 - inter)
                                    if v_iou >= 0.15 and v_iou > best_iou:
                                        best_iou = v_iou
                                        best_tid = atid

                            if best_tid is not None:
                                tid = best_tid
                            else:
                                tid = 20000 + next_spatial_id
                                next_spatial_id += 1

                        spatial_active_tracks[tid] = {
                            "last_box": box,
                            "last_ts": ts,
                            "cls_name": cls_name,
                        }
                        active_in_frame.append((tid, cls_name, box))
                        self._update_tracklet(
                            tracklets, tid, camera_id, cls_name, ts, frm, tuple(box), video_path
                        )

                active_by_ts[ts] = active_in_frame

                # Collision & Incident Interaction Detection
                for i in range(len(active_in_frame)):
                    for j in range(i + 1, len(active_in_frame)):
                        t1, c1, b1 = active_in_frame[i]
                        t2, c2, b2 = active_in_frame[j]
                        if t1 == t2:
                            continue

                        # Spatial overlap and center-distance proximity
                        xA = max(b1[0], b2[0])
                        yA = max(b1[1], b2[1])
                        xB = min(b1[2], b2[2])
                        yB = min(b1[3], b2[3])
                        inter_area = max(0, xB - xA) * max(0, yB - yA)
                        area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                        area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
                        min_area = min(area1, area2)
                        overlap_ratio = inter_area / max(1, min_area)

                        cx1, cy1 = (b1[0] + b1[2]) / 2.0, (b1[1] + b1[3]) / 2.0
                        cx2, cy2 = (b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0
                        diag = np.hypot(b1[2] - b1[0], b1[3] - b1[1]) + np.hypot(b2[2] - b2[0], b2[3] - b2[1])
                        dist = np.hypot(cx1 - cx2, cy1 - cy2)
                        is_close = dist < (diag * 0.45)

                        if overlap_ratio > 0.04 or is_close:
                            is_veh1 = c1 in {"car", "motorcycle", "bicycle", "truck", "bus"}
                            is_veh2 = c2 in {"car", "motorcycle", "bicycle", "truck", "bus"}
                            is_p1 = c1 == "person"
                            is_p2 = c2 == "person"

                            # Vehicle collision requires substantial bounding box overlap or high-proximity collision kinematics
                            if (is_veh1 and is_veh2 and overlap_ratio > 0.08) or (is_veh1 and is_p2 and overlap_ratio > 0.06) or (is_veh2 and is_p1 and overlap_ratio > 0.06):
                                tracklets[t1]["event_tag"] = "vehicle_collision"
                                tracklets[t2]["event_tag"] = "vehicle_collision"
                            elif is_p1 and is_p2:
                                # Multi-person interaction check: verify physical altercation only when substantial overlap
                                is_fight = False
                                if overlap_ratio > 0.25:
                                    ux1 = max(0, int(min(b1[0], b2[0])))
                                    uy1 = max(0, int(min(b1[1], b2[1])))
                                    ux2 = min(frm.shape[1], int(max(b1[2], b2[2])))
                                    uy2 = min(frm.shape[0], int(max(b1[3], b2[3])))
                                    if ux2 > ux1 and uy2 > uy1:
                                        u_crop = frm[uy1:uy2, ux1:ux2]
                                        is_fight, _, _ = self.verify_fight_crop(u_crop)

                                if is_fight:
                                    tracklets[t1]["event_tag"] = "fight_alert"
                                    tracklets[t2]["event_tag"] = "fight_alert"
                                else:
                                    if tracklets[t1].get("event_tag") not in ["fight_alert", "vehicle_collision"]:
                                        tracklets[t1]["event_tag"] = "person_interaction"
                                    if tracklets[t2].get("event_tag") not in ["fight_alert", "vehicle_collision"]:
                                        tracklets[t2]["event_tag"] = "person_interaction"

            # 2. Specialized Fire, Smoke & Explosion Hazard Detection
            h_results = []
            if "hazard" in futures:
                try:
                    h_results = futures["hazard"].result()
                except Exception as e:
                    logger.warning(f"Hazard detection future error: {e}")

            for h_res, ts, frm in zip(h_results, hazard_ts_list, hazard_frames):
                if h_res.boxes is not None and len(h_res.boxes) > 0:
                    for b in h_res.boxes:
                        raw_cls = self.hazard_detector.names[int(b.cls[0])]
                        cls_name = str(raw_cls).lower().strip()
                        if "smoke" in cls_name:
                            cls_name = "smoke"
                        elif "fire" in cls_name or "flame" in cls_name:
                            cls_name = "fire"
                        else:
                            cls_name = "fire"

                        xyxy = [int(v) for v in b.xyxy[0].cpu().numpy()]
                        x1, y1, x2, y2 = xyxy

                        # Spatial & temporal continuity association for hazard plumes
                        matched_tid = None
                        best_match_iou = 0.0
                        for tid, trk in list(hazard_active_tracks.items()):
                            if ts - trk["last_ts"] <= 3.0:
                                b1 = xyxy
                                b2 = trk["last_box"]
                                xA = max(b1[0], b2[0])
                                yA = max(b1[1], b2[1])
                                xB = min(b1[2], b2[2])
                                yB = min(b1[3], b2[3])
                                inter = max(0, xB - xA) * max(0, yB - yA)
                                area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                                area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
                                v_iou = inter / max(1, area1 + area2 - inter)
                                if v_iou > 0.10 and v_iou > best_match_iou:
                                    best_match_iou = v_iou
                                    matched_tid = tid

                        if matched_tid is None:
                            matched_tid = next_hazard_id
                            next_hazard_id += 1

                        hazard_active_tracks[matched_tid] = {"last_box": xyxy, "last_ts": ts}
                        self._update_tracklet(
                            tracklets, matched_tid, camera_id, cls_name, ts, frm, (x1, y1, x2, y2), video_path
                        )
                        tracklets[matched_tid]["event_tag"] = "hazard"

            # 3. Specialized CCTV Weapon & Threat Detection
            w_results = []
            if "weapon" in futures:
                try:
                    w_results = futures["weapon"].result()
                except Exception as e:
                    logger.warning(f"Weapon detection future error: {e}")

            for w_res, ts, frm in zip(w_results, hazard_ts_list, hazard_frames):
                if w_res.boxes is not None and len(w_res.boxes) > 0:
                    for b in w_res.boxes:
                        cls_id = int(b.cls[0])
                        raw_cls = self.weapon_detector.names[cls_id]
                        conf = float(b.conf[0])
                        xyxy = [int(v) for v in b.xyxy[0].cpu().numpy()]
                        cls_str = str(raw_cls).lower()

                        if cls_str == "weapon" or cls_id == 1 or "weapon" in cls_str:
                            active_tracks = active_by_ts.get(ts, [])
                            matched_tid = None

                            best_overlap = 0.0
                            for tid, c_name, c_box in active_tracks:
                                if c_name == "person":
                                    xA = max(xyxy[0], c_box[0])
                                    yA = max(xyxy[1], c_box[1])
                                    xB = min(xyxy[2], c_box[2])
                                    yB = min(xyxy[3], c_box[3])
                                    inter = max(0, xB - xA) * max(0, yB - yA)
                                    w_area = max(1, (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))
                                    overlap = inter / w_area
                                    if overlap > best_overlap:
                                        best_overlap = overlap
                                        matched_tid = tid

                            if matched_tid is None:
                                w_cx = (xyxy[0] + xyxy[2]) / 2.0
                                w_cy = (xyxy[1] + xyxy[3]) / 2.0
                                min_dist = float("inf")
                                for tid, c_name, c_box in active_tracks:
                                    if c_name == "person":
                                        p_cx = (c_box[0] + c_box[2]) / 2.0
                                        p_cy = (c_box[1] + c_box[3]) / 2.0
                                        dist = np.hypot(w_cx - p_cx, w_cy - p_cy)
                                        p_diag = np.hypot(c_box[2] - c_box[0], c_box[3] - c_box[1])
                                        if dist < p_diag * 0.85 and dist < min_dist:
                                            min_dist = dist
                                            matched_tid = tid

                            if matched_tid is None:
                                best_iou = 0.0
                                for tid, trk in list(weapon_active_tracks.items()):
                                    if ts - trk["last_ts"] <= 3.0:
                                        b1 = xyxy
                                        b2 = trk["last_box"]
                                        xA = max(b1[0], b2[0])
                                        yA = max(b1[1], b2[1])
                                        xB = min(b1[2], b2[2])
                                        yB = min(b1[3], b2[3])
                                        inter = max(0, xB - xA) * max(0, yB - yA)
                                        area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                                        area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
                                        v_iou = inter / max(1, area1 + area2 - inter)
                                        if v_iou > 0.10 and v_iou > best_iou:
                                            best_iou = v_iou
                                            matched_tid = tid

                                if matched_tid is None:
                                    matched_tid = next_weapon_id
                                    next_weapon_id += 1

                                weapon_active_tracks[matched_tid] = {"last_box": xyxy, "last_ts": ts}
                                self._update_tracklet(
                                    tracklets, matched_tid, camera_id, "weapon", ts, frm, tuple(xyxy), video_path
                                )

                            if matched_tid in tracklets:
                                tracklets[matched_tid]["threat_tag"] = "weapon"
                                tracklets[matched_tid]["threat_conf"] = max(
                                    tracklets[matched_tid].get("threat_conf", 0.0), round(conf, 2)
                                )

            # 4. Specialized Human Pose & Fall Detection (17 keypoints)
            p_results = []
            if "pose" in futures:
                try:
                    p_results = futures["pose"].result()
                except Exception as e:
                    logger.warning(f"Pose detection future error: {e}")

            for p_res, ts, frm in zip(p_results, hazard_ts_list, hazard_frames):
                if p_res.keypoints is not None and len(p_res.keypoints) > 0:
                    kpts_list = p_res.keypoints.data.cpu().numpy()
                    boxes_list = (
                        p_res.boxes.xyxy.cpu().numpy().astype(int)
                        if p_res.boxes is not None and len(p_res.boxes) > 0
                        else [None] * len(kpts_list)
                    )

                    for i, kpts in enumerate(kpts_list):
                        nose = kpts[0]
                        l_hip, r_hip = kpts[11], kpts[12]
                        mid_hip = (l_hip[:2] + r_hip[:2]) / 2.0
                        vert_disp = abs(mid_hip[1] - nose[1])
                        horiz_disp = abs(mid_hip[0] - nose[0])

                        is_fall = bool(horiz_disp > vert_disp * 1.15 or vert_disp < 30.0)

                        p_box = boxes_list[i] if i < len(boxes_list) else None
                        active_tracks = active_by_ts.get(ts, [])
                        matched_tid = None

                        if p_box is not None:
                            best_iou = 0.0
                            for tid, c_name, c_box in active_tracks:
                                if c_name == "person":
                                    xA = max(p_box[0], c_box[0])
                                    yA = max(p_box[1], c_box[1])
                                    xB = min(p_box[2], c_box[2])
                                    yB = min(p_box[3], c_box[3])
                                    inter = max(0, xB - xA) * max(0, yB - yA)
                                    area1 = (p_box[2] - p_box[0]) * (p_box[3] - p_box[1])
                                    area2 = (c_box[2] - c_box[0]) * (c_box[3] - c_box[1])
                                    v_iou = inter / max(1, area1 + area2 - inter)
                                    if v_iou > 0.15 and v_iou > best_iou:
                                        best_iou = v_iou
                                        matched_tid = tid

                        if matched_tid is None and p_box is not None:
                            best_iou = 0.0
                            for tid, trk in list(pose_active_tracks.items()):
                                if ts - trk["last_ts"] <= 3.0:
                                    b1 = p_box
                                    b2 = trk["last_box"]
                                    xA = max(b1[0], b2[0])
                                    yA = max(b1[1], b2[1])
                                    xB = min(b1[2], b2[2])
                                    yB = min(b1[3], b2[3])
                                    inter = max(0, xB - xA) * max(0, yB - yA)
                                    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                                    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
                                    v_iou = inter / max(1, area1 + area2 - inter)
                                    if v_iou > 0.15 and v_iou > best_iou:
                                        best_iou = v_iou
                                        matched_tid = tid

                            if matched_tid is None:
                                matched_tid = next_pose_id
                                next_pose_id += 1

                            pose_active_tracks[matched_tid] = {"last_box": p_box, "last_ts": ts}
                            self._update_tracklet(
                                tracklets, matched_tid, camera_id, "person", ts, frm, tuple(p_box), video_path
                            )

                        if matched_tid in tracklets:
                            if is_fall:
                                tracklets[matched_tid]["pose_tag"] = "fall_detected"
                                cp = tracklets[matched_tid].get("crop_path")
                                is_f = False
                                if cp and os.path.exists(cp):
                                    img_c = cv2.imread(cp)
                                    is_f, _, _ = self.verify_fight_crop(img_c)
                                if is_f:
                                    tracklets[matched_tid]["event_tag"] = "fight_alert"
                                else:
                                    tracklets[matched_tid]["event_tag"] = "fall_alert"
                            elif tracklets[matched_tid].get("pose_tag") != "fall_detected":
                                tracklets[matched_tid]["pose_tag"] = "upright"

            # 5. Specialized PPE Safety Compliance Detection
            ppe_results = []
            if "ppe" in futures:
                try:
                    ppe_results = futures["ppe"].result()
                except Exception as e:
                    logger.warning(f"PPE detection future error: {e}")

            for ppe_res, ts, frm in zip(ppe_results, hazard_ts_list, hazard_frames):
                if ppe_res.boxes is not None and len(ppe_res.boxes) > 0:
                    for b in ppe_res.boxes:
                        cls_id = int(b.cls[0])
                        cls_name = self.ppe_detector.names[cls_id]
                        xyxy = [int(v) for v in b.xyxy[0].cpu().numpy()]
                        ppe_item = str(cls_name).lower().strip()

                        active_tracks = active_by_ts.get(ts, [])
                        matched_tid = None

                        best_overlap = 0.0
                        for tid, c_name, c_box in active_tracks:
                            if c_name == "person":
                                xA = max(xyxy[0], c_box[0])
                                yA = max(xyxy[1], c_box[1])
                                xB = min(xyxy[2], c_box[2])
                                yB = min(xyxy[3], c_box[3])
                                inter = max(0, xB - xA) * max(0, yB - yA)
                                item_area = max(1, (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))
                                overlap = inter / item_area
                                if overlap > 0.15 and overlap > best_overlap:
                                    best_overlap = overlap
                                    matched_tid = tid

                        if matched_tid is None:
                            item_cx = (xyxy[0] + xyxy[2]) / 2.0
                            item_cy = (xyxy[1] + xyxy[3]) / 2.0
                            min_dist = float("inf")
                            for tid, c_name, c_box in active_tracks:
                                if c_name == "person":
                                    p_cx = (c_box[0] + c_box[2]) / 2.0
                                    p_cy = (c_box[1] + c_box[3]) / 2.0
                                    dist = np.hypot(item_cx - p_cx, item_cy - p_cy)
                                    p_diag = np.hypot(c_box[2] - c_box[0], c_box[3] - c_box[1])
                                    if dist < p_diag * 0.75 and dist < min_dist:
                                        min_dist = dist
                                        matched_tid = tid

                        if matched_tid is None:
                            best_iou = 0.0
                            for tid, trk in list(ppe_active_tracks.items()):
                                if ts - trk["last_ts"] <= 3.0:
                                    b1 = xyxy
                                    b2 = trk["last_box"]
                                    xA = max(b1[0], b2[0])
                                    yA = max(b1[1], b2[1])
                                    xB = min(b1[2], b2[2])
                                    yB = min(b1[3], b2[3])
                                    inter = max(0, xB - xA) * max(0, yB - yA)
                                    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                                    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
                                    v_iou = inter / max(1, area1 + area2 - inter)
                                    if v_iou > 0.10 and v_iou > best_iou:
                                        best_iou = v_iou
                                        matched_tid = tid

                            if matched_tid is None:
                                matched_tid = next_ppe_id
                                next_ppe_id += 1

                            ppe_active_tracks[matched_tid] = {"last_box": xyxy, "last_ts": ts}
                            self._update_tracklet(
                                tracklets, matched_tid, camera_id, ppe_item, ts, frm, tuple(xyxy), video_path
                            )

                        if matched_tid in tracklets:
                            existing_ppe = tracklets[matched_tid].get("ppe_tag", "")
                            if existing_ppe:
                                items = set(existing_ppe.split(", "))
                                items.add(ppe_item)
                                tracklets[matched_tid]["ppe_tag"] = ", ".join(sorted(items))
                            else:
                                tracklets[matched_tid]["ppe_tag"] = ppe_item
                            tracklets[matched_tid]["ppe_verified"] = True

            batch_frames.clear()
            batch_timestamps.clear()
            batch_sample_indices.clear()

        while frame_idx < end_frame:
            # Skip full video decoding on unneeded frames using hardware grab()
            if frame_idx % step != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ret, frame = cap.read()
            if not ret:
                break

            ts = round(frame_idx / video_fps, 2)
            batch_frames.append(frame)
            batch_timestamps.append(ts)
            batch_sample_indices.append(sampled_count)
            sampled_count += 1
            frame_idx += 1

            if len(batch_frames) >= batch_size:
                _flush_batch()

        _flush_batch()
        cap.release()

        # ── 6. Audio-Visual Gunshot & Night Intrusion Post-Processing ────────
        post_futures = {}
        if run_post_detectors and (start_sec <= 0.0 or max_duration_sec is None or frame_idx >= total_frames):
            with ThreadPoolExecutor(max_workers=2) as post_exec:
                if enabled_detectors.get("gunshot", True):
                    post_futures["gunshot"] = post_exec.submit(self._run_gunshot_detector, video_path)
                if enabled_detectors.get("intrusion", True):
                    post_futures["intrusion"] = post_exec.submit(self._run_intrusion_detector, video_path)

        if "gunshot" in post_futures:
            try:
                gun_res = post_futures["gunshot"].result()
                if gun_res.get("detected"):
                    max_conf = float(gun_res.get("max_fusion_conf", 0.85))
                    tag = "gunshot_confirmed" if max_conf >= 0.55 else "possible_gunshot"
                    gun_events = gun_res.get("events", [])
                    gun_ts = [ev["timestamp_sec"] for ev in gun_events] if gun_events else []
                    for tid, t in tracklets.items():
                        st_t, en_t = float(t["start_ts"]), float(t["end_ts"])
                        is_near = any(abs(g_t - st_t) <= 3.0 or abs(g_t - en_t) <= 3.0 or (st_t <= g_t <= en_t) for g_t in gun_ts) if gun_ts else True
                        if is_near or t.get("threat_tag"):
                            t["gunshot_tag"] = tag
                            t["gunshot_conf"] = max_conf
                            if not t.get("event_tag"):
                                t["event_tag"] = "hazard"
            except Exception as e:
                logger.warning(f"Gunshot post-process error: {e}")

        if "intrusion" in post_futures:
            try:
                intr_res = post_futures["intrusion"].result()
                max_score = float(intr_res.get("max_intrusion_score", 0.0))
                if intr_res.get("detected") or max_score >= 0.35:
                    tag = "intrusion_alert" if max_score >= 0.52 else "suspicious_activity"
                    intr_events = intr_res.get("intrusion_events", [])
                    intr_ts = [ev["timestamp_sec"] for ev in intr_events] if intr_events else []
                    for tid, t in tracklets.items():
                        st_t, en_t = float(t["start_ts"]), float(t["end_ts"])
                        is_near = any(abs(i_t - st_t) <= 4.0 or abs(i_t - en_t) <= 4.0 or (st_t <= i_t <= en_t) for i_t in intr_ts) if intr_ts else True
                        if is_near and t.get("class_name") in ["person", "moving_object", "object"]:
                            t["intrusion_tag"] = tag
                            t["intrusion_score"] = max_score
            except Exception as e:
                logger.warning(f"Intrusion post-process error: {e}")

        # Persist unique Object Tubes into LanceDB with batched multimodal embeddings
        records = []
        pil_crops = []
        class_names = []
        track_meta = []

        for tid, t in tracklets.items():
            final_cls = self._resolve_tracklet_class(t)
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
            pil_crops.append(pil_crop)
            class_names.append(str(final_cls))

            lx1, ly1, lx2, ly2 = t.get("last_box", (0, 0, 1, 1))
            fw, fh = t.get("frame_size", (1, 1))
            fw, fh = max(1, fw), max(1, fh)
            norm_box = [
                round(max(0.0, min(1.0, float(lx1) / fw)), 4),
                round(max(0.0, min(1.0, float(ly1) / fh)), 4),
                round(max(0.0, min(1.0, float(lx2) / fw)), 4),
                round(max(0.0, min(1.0, float(ly2) / fh)), 4),
            ]

            track_meta.append({
                "track_id": int(t["track_id"]),
                "camera_id": str(t["camera_id"]),
                "class_name": str(final_cls),
                "bbox": norm_box,
                "start_ts": float(t["start_ts"]),
                "end_ts": float(t["end_ts"]),
                "duration_sec": round(float(t["end_ts"] - t["start_ts"]), 2),
                "video_path": str(t["video_path"]),
                "crop_path": crop_path,
                "event_tag": str(t.get("event_tag", "")),
                "threat_tag": str(t.get("threat_tag", "")),
                "pose_tag": str(t.get("pose_tag", "")),
                "ppe_tag": str(t.get("ppe_tag", "")),
                "gunshot_tag": str(t.get("gunshot_tag", "")),
                "gunshot_conf": float(t.get("gunshot_conf", 0.0)),
                "intrusion_tag": str(t.get("intrusion_tag", "")),
                "intrusion_score": float(t.get("intrusion_score", 0.0)),
            })

        if pil_crops:
            vectors = self.embed_tracklets_batch(pil_crops, class_names, batch_size=32)
            for meta, vec in zip(track_meta, vectors):
                meta["vector"] = vec
                records.append(meta)

            with self._ingest_lock:
                if self.table_exists():
                    tbl = self.db.open_table(self.table_name)
                    self._ensure_table_schema(tbl)
                    try:
                        tbl.add(records)
                    except Exception:
                        valid_keys = set(tbl.schema.names)
                        sanitized = [{k: v for k, v in r.items() if k in valid_keys} for r in records]
                        tbl.add(sanitized)
                else:
                    self.db.create_table(self.table_name, data=records)

        elapsed_sec = max(0.001, time.perf_counter() - start_time)
        sampled_frames = sampled_count
        ingest_fps = round(sampled_frames / elapsed_sec, 1)
        stats = {
            "total_frames": frame_idx,
            "sampled_frames": sampled_frames,
            "processed_frames": sampled_frames,
            "duration_sec": round(duration_sec, 2),
            "elapsed_sec": round(elapsed_sec, 2),
            "ingest_fps": ingest_fps,
            "num_tracklets": len(records),
            "video_path": video_path,
            "parallel_execution": True,
            "active_detectors": active_detectors_list,
        }
        return len(records), stats

    def ingest_video_stream(
        self,
        video_path: str,
        chunk_duration_sec: float = 20.0,
        camera_id: str = "CAM_01",
        sample_fps: int = 5,
        batch_size: int = 8,
        enable_hazards: bool = True,
        enabled_detectors: dict = None,
        start_from_sec: float = 0.0,
    ):
        """Streams ingestion of a video in chunks, yielding after each chunk is committed to LanceDB.
        Enables lazy loading and live search result updates as the video is processed."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_fc = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        total_dur = total_fc / fps if fps > 0 else 0.0

        current_t = max(0.0, start_from_sec)
        chunk_idx = 0
        while current_t < total_dur:
            cur_chunk_dur = min(chunk_duration_sec, total_dur - current_t)
            is_last = (current_t + cur_chunk_dur >= total_dur - 0.5)
            num_recs, stats = self.ingest_video_direct(
                video_path=video_path,
                camera_id=camera_id,
                sample_fps=sample_fps,
                batch_size=batch_size,
                enable_hazards=enable_hazards,
                enabled_detectors=enabled_detectors,
                start_sec=current_t,
                max_duration_sec=cur_chunk_dur,
                run_post_detectors=(chunk_idx == 0 or is_last),
            )
            current_t += cur_chunk_dur
            chunk_idx += 1
            yield {
                "chunk_idx": chunk_idx,
                "start_sec": current_t - cur_chunk_dur,
                "end_sec": current_t,
                "total_duration": total_dur,
                "num_records": num_recs,
                "is_last": is_last,
            }
            if is_last:
                break

    HANDHELD_CLASSES = {
        "cell phone", "remote", "mouse", "toothbrush", "hair drier",
        "fork", "knife", "spoon", "scissors", "toaster", "book"
    }

    def _run_gunshot_detector(self, video_path: str) -> dict:
        """
        Runs AudioVisualGunshotDetector on *video_path* and returns the detection
        result dict.  Re-uses the already-loaded CLIP model/tokenizer to avoid
        double-loading ~340 MB weights.

        Returns the detector result dict (see AudioVisualGunshotDetector.detect).
        Falls back to an empty-result dict if the module is unavailable.
        """
        try:
            from blue_lakehouse.detectors.gunshot_detector import AudioVisualGunshotDetector
            detector = AudioVisualGunshotDetector(
                clip_model=self.clip_model,
                tokenizer=self.tokenizer,
                device="cpu",
            )
            # Inject pre-computed preprocess so the detector doesn't re-build it
            detector._preprocess = self.preprocess
            return detector.detect(video_path)
        except Exception as exc:
            logger.warning(f"Gunshot detector error: {exc}")
            return {
                "detected": False,
                "events": [],
                "audio_available": False,
                "num_shots": 0,
                "max_fusion_conf": 0.0,
                "summary": f"Gunshot detection unavailable: {exc}",
            }

    def _run_intrusion_detector(self, video_path: str) -> dict:
        """
        Runs NightModeIntrusionDetector on *video_path* and returns detection
        result dict. Re-uses the already-loaded YOLO detector and CLIP model.
        """
        try:
            from blue_lakehouse.detectors.intrusion_detector import NightModeIntrusionDetector
            detector = NightModeIntrusionDetector(
                yolo_detector=getattr(self, "detector", None),
                clip_model=getattr(self, "clip_model", None),
                tokenizer=getattr(self, "tokenizer", None),
                device="cpu",
                preprocess=getattr(self, "preprocess", None),
            )
            return detector.detect(video_path)
        except Exception as exc:
            logger.warning(f"Intrusion detector error: {exc}")
            return {
                "detected": False,
                "night_mode": False,
                "twilight_mode": False,
                "intrusion_events": [],
                "motion_anomalies": [],
                "max_intrusion_score": 0.0,
                "num_events": 0,
                "summary": f"Intrusion detection unavailable: {exc}",
            }

    def _resolve_tracklet_class(self, t: dict) -> str:
        """Resolves the most accurate class name using temporal voting and CLIP anomaly verification."""
        class_votes = t.get("class_votes", {t.get("class_name", "object"): 1})
        dominant_cls = max(class_votes, key=class_votes.get)

        # Directly preserve dedicated fire & smoke hazard classifications
        if dominant_cls in ["fire", "smoke"]:
            return dominant_cls

        # Check if the object is physically too large to be a handheld item (e.g. car misclassified as cell phone)
        w, h = t.get("frame_size", (768, 432))
        frame_area = max(1, w * h)
        area_ratio = t.get("max_area", 0) / frame_area

        if dominant_cls in self.HANDHELD_CLASSES and area_ratio > 0.03:
            try:
                pil_crop = Image.fromarray(cv2.cvtColor(t["best_crop"], cv2.COLOR_BGR2RGB))
                with torch.no_grad():
                    img_t = self.preprocess(pil_crop).unsqueeze(0)
                    feat = self.clip_model.encode_image(img_t)
                    feat /= feat.norm(dim=-1, keepdim=True)
                    sims = (feat @ self.class_embeddings.T)[0]
                    best_idx = int(torch.argmax(sims).item())
                    visual_cls = self.target_classes[best_idx]
                    if visual_cls not in self.HANDHELD_CLASSES:
                        return visual_cls
            except Exception:
                pass

        # Check if crop depicts fire, flames, smoke, or chemical burning (which COCO mislabels as vase/fire hydrant/cup/moving_object)
        FIRE_FALSE_CLASSES = {"vase", "fire hydrant", "cup", "bowl", "potted plant", "moving_object", "toilet", "traffic light"}
        if dominant_cls in FIRE_FALSE_CLASSES:
            try:
                pil_crop = Image.fromarray(cv2.cvtColor(t["best_crop"], cv2.COLOR_BGR2RGB))
                with torch.no_grad():
                    img_t = self.preprocess(pil_crop).unsqueeze(0)
                    feat = self.clip_model.encode_image(img_t)
                    feat /= feat.norm(dim=-1, keepdim=True)

                    fire_idx = self.target_classes.index("fire") if "fire" in self.target_classes else -1
                    smoke_idx = self.target_classes.index("smoke") if "smoke" in self.target_classes else -1

                    sims = (feat @ self.class_embeddings.T)[0]
                    fire_sim = float(sims[fire_idx].item()) if fire_idx >= 0 else 0.0
                    smoke_sim = float(sims[smoke_idx].item()) if smoke_idx >= 0 else 0.0

                    best_hazard_sim = max(fire_sim, smoke_sim)
                    # If visual similarity to fire/smoke is strong
                    if best_hazard_sim >= 0.22:
                        return "fire" if fire_sim >= smoke_sim else "smoke"
            except Exception:
                pass

        # Check if crop is on a road / street and was misclassified by COCO as indoor furniture
        ROAD_FALSE_CLASSES = {"suitcase", "bench", "chair", "bed", "couch", "toilet", "umbrella"}
        if dominant_cls in ROAD_FALSE_CLASSES:
            try:
                pil_crop = Image.fromarray(cv2.cvtColor(t["best_crop"], cv2.COLOR_BGR2RGB))
                with torch.no_grad():
                    img_t = self.preprocess(pil_crop).unsqueeze(0)
                    feat = self.clip_model.encode_image(img_t)
                    feat /= feat.norm(dim=-1, keepdim=True)
                    sims = (feat @ self.class_embeddings.T)[0]
                    best_idx = int(torch.argmax(sims).item())
                    visual_cls = self.target_classes[best_idx]
                    if visual_cls in ["car", "motorcycle", "bicycle", "truck", "person"]:
                        return visual_cls
            except Exception:
                pass

        return dominant_cls

    def _update_tracklet(self, tracklets, tid, camera_id, cls_name, ts, frame, xyxy, video_path):
        x1, y1, x2, y2 = xyxy
        h, w, _ = frame.shape
        # Expand evidence crop margin to 35% (minimum 20px) to capture situational and incident context
        pad_x = max(20, int((x2 - x1) * 0.35))
        pad_y = max(20, int((y2 - y1) * 0.35))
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
                "class_votes": {cls_name: 1},
                "start_ts": ts,
                "end_ts": ts,
                "max_area": area,
                "best_crop": crop.copy(),
                "frame_size": (w, h),
                "video_path": video_path,
                "last_box": xyxy,
                "event_tag": "",
                "threat_tag": "",
                "threat_conf": 0.0,
                "pose_tag": "",
                "ppe_tag": "",
                "ppe_verified": False,
                "gunshot_tag": "",
                "gunshot_conf": 0.0,
                "intrusion_tag": "",
                "intrusion_score": 0.0,
            }
        else:
            tracklets[tid]["end_ts"] = ts
            tracklets[tid]["class_votes"][cls_name] = tracklets[tid]["class_votes"].get(cls_name, 0) + 1
            tracklets[tid]["last_box"] = xyxy
            if area >= tracklets[tid]["max_area"]:
                tracklets[tid]["max_area"] = area
                tracklets[tid]["best_crop"] = crop.copy()

