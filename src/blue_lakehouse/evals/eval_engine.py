"""
BLUE Video Lakehouse — Evaluation Engine & Benchmark Suite.
Evaluates natural language retrieval, temporal IoU, Precision@K, MRR, and mAP
against UCF-Crime temporal intervals, SmolVLM2 structured ground truth, and BRB Traffic CCTV.
"""

import json
import os
import re
import time
from pathlib import Path
from blue_lakehouse.evals.metric_tracker import MetricTracker

CATALOG_PATH = Path("test_dataset/dataset_catalog.json")

# Category mapping to target classes for semantic evaluation
SEMANTIC_MATCH_RULES = {
    "RoadAccidents": ["car", "truck", "motorcycle", "bus", "vehicle_collision", "moving_object"],
    "road_accidents": ["car", "truck", "motorcycle", "bus", "vehicle_collision", "moving_object"],
    "Arson": ["fire", "smoke", "hazard", "moving_object"],
    "fire": ["fire", "smoke", "hazard"],
    "smoke": ["smoke", "fire", "hazard"],
    "fire_smoke_hazards": ["fire", "smoke", "hazard"],
    "Explosion": ["fire", "smoke", "hazard", "moving_object"],
    "explosions": ["fire", "smoke", "hazard", "moving_object"],
    "Robbery": ["person", "person_interaction", "backpack", "handbag", "knife"],
    "robbery_theft": ["person", "person_interaction", "backpack", "handbag", "knife"],
    "Burglary": ["person", "person_interaction", "backpack"],
    "burglary_intrusion": ["person", "person_interaction", "backpack"],
    "Stealing": ["person", "person_interaction", "backpack", "handbag", "suitcase"],
    "Shoplifting": ["person", "person_interaction", "backpack", "bottle", "cell phone"],
    "shoplifting_retail": ["person", "person_interaction", "backpack", "bottle", "cell phone"],
    "Fighting": ["person", "person_interaction"],
    "fighting_violence": ["person", "person_interaction"],
    "Assault": ["person", "person_interaction"],
    "Abuse": ["person", "person_interaction"],
    "Vandalism": ["person", "moving_object"],
    "vandalism_arrest": ["person", "person_interaction"],
    "Arrest": ["person", "person_interaction"],
    "traffic_flow": ["car", "truck", "bus", "motorcycle"],
    "traffic_mobility": ["car", "truck", "bus", "motorcycle"],
    "pedestrian_walking": ["person"],
    "street_pedestrians": ["person", "bicycle", "car"],
}


def compute_temporal_iou(
    t_start: float, t_end: float, gt_spans_sec: list[tuple[float, float]]
) -> float:
    """Computes temporal Intersection-over-Union (tIoU) between a tracklet span and GT intervals."""
    if not gt_spans_sec:
        return 0.0

    best_iou = 0.0
    for gt_start, gt_end in gt_spans_sec:
        overlap_start = max(t_start, gt_start)
        overlap_end = min(t_end, gt_end)
        overlap = max(0.0, overlap_end - overlap_start)

        union_start = min(t_start, gt_start)
        union_end = max(t_end, gt_end)
        union = max(0.001, union_end - union_start)

        iou = overlap / union
        # If tracklet is strictly inside the anomaly window, credit high overlap
        if gt_start <= t_start <= gt_end or gt_start <= t_end <= gt_end:
            overlap_ratio = overlap / max(0.1, t_end - t_start)
            iou = max(iou, min(1.0, overlap_ratio))

        best_iou = max(best_iou, iou)

    return round(best_iou, 3)


def is_semantic_match(tracklet: dict, query: str, gt_label: str, category: str) -> bool:
    """Evaluates whether a retrieved tracklet matches the ground-truth concept or query intent."""
    cls_name = str(tracklet.get("class_name", "")).lower()
    event_tag = str(tracklet.get("event_tag", "")).lower()
    relevance = float(tracklet.get("relevance_score", tracklet.get("relevance", 0.0)))
    q_lower = query.lower()

    # Direct query concept match
    if q_lower in cls_name or cls_name in q_lower:
        return True

    # Check vehicle concepts
    vehicle_words = ["car", "vehicle", "truck", "bus", "motorcycle", "traffic", "automobile", "sedan"]
    if any(w in q_lower for w in vehicle_words) and cls_name in ["car", "truck", "bus", "motorcycle"]:
        return True

    # Check person concepts
    person_words = ["person", "pedestrian", "individual", "man", "woman", "crowd", "people", "worker"]
    if any(w in person_words for w in q_lower) and cls_name == "person":
        return True

    # Check fire/hazard concepts
    fire_words = ["fire", "smoke", "flame", "blaze", "burn", "explosion"]
    if any(w in fire_words for w in q_lower) and cls_name in ["fire", "smoke", "hazard"]:
        return True

    # Check ground truth label match rules
    allowed = SEMANTIC_MATCH_RULES.get(gt_label, [])
    if not allowed and category:
        clean_cat = category.split("_", 1)[-1] if "_" in category else category
        allowed = SEMANTIC_MATCH_RULES.get(clean_cat, [])

    if cls_name in allowed:
        return True
    if event_tag in allowed:
        return True

    # Incident boost match
    if "accident" in gt_label.lower() and (cls_name in ["car", "truck", "motorcycle", "bus"] or event_tag == "vehicle_collision"):
        return True
    if "fire" in gt_label.lower() and cls_name in ["fire", "smoke"]:
        return True
    if "robbery" in gt_label.lower() and cls_name == "person":
        return True
    if "fighting" in gt_label.lower() and cls_name == "person":
        return True

    return False


def load_benchmark_suite(suite_name: str = "quick") -> list[dict]:
    """Loads and filters benchmark videos from dataset_catalog.json."""
    if not CATALOG_PATH.exists():
        return []

    with open(CATALOG_PATH, "r") as f:
        catalog = json.load(f)

    # Filter only videos that physically exist on disk
    existing_items = [item for item in catalog if os.path.exists(item["path"])]
    if not existing_items:
        return []

    if suite_name == "quick":
        # 1 video per category (up to 10 categories)
        grouped = {}
        for item in existing_items:
            cat = item.get("category", "general")
            grouped.setdefault(cat, []).append(item)
        selected = [vids[0] for vids in grouped.values()]
        return selected

    elif suite_name == "standard":
        # Up to 3 videos per category (~30 videos)
        grouped = {}
        for item in existing_items:
            cat = item.get("category", "general")
            grouped.setdefault(cat, []).append(item)
        selected = []
        for vids in grouped.values():
            selected.extend(vids[:3])
        return selected

    elif suite_name == "temporal":
        # Only videos with exact frame-level temporal annotations
        return [
            item for item in existing_items
            if item.get("ground_truth", {}).get("tier") == "temporal_frame_intervals"
        ]

    elif suite_name.startswith("category:"):
        target_cat = suite_name.split(":", 1)[1].strip()
        return [item for item in existing_items if target_cat in item.get("category", "")]

    elif suite_name == "full":
        return existing_items

    return existing_items[:15]


def evaluate_single_query(
    lake,
    video_item: dict,
    query: str,
    top_k: int = 5,
    min_relevance: float = 40.0,
) -> dict:
    """Executes a single natural language query and evaluates metrics against ground truth."""
    video_path = video_item["path"]
    gt_info = video_item.get("ground_truth", {})
    gt_label = gt_info.get("label", video_item.get("category", "general"))
    cat = video_item.get("category", "general")

    # Temporal ground truth conversion (frames -> seconds, assuming 30 FPS standard surveillance)
    frame_spans = gt_info.get("temporal_spans_frames", [])
    fps = 30.0
    gt_spans_sec = [(round(sf / fps, 2), round(ef / fps, 2)) for sf, ef in frame_spans]

    # Measure latency
    t0 = time.perf_counter()
    results = lake.search_lake(
        query=query,
        video_path=video_path,
        limit=top_k,
        min_relevance=min_relevance,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    # Evaluate matches
    binary_matches = []
    t_ious = []
    top_pred = results[0].get("class_name", "None") if results else "None"
    top_rel = results[0].get("relevance_score", 0.0) if results else 0.0

    for r in results:
        match = is_semantic_match(r, query, gt_label, cat)
        binary_matches.append(1 if match else 0)

        # Temporal IoU if ground truth temporal spans exist
        if gt_spans_sec:
            tiou = compute_temporal_iou(float(r.get("start_ts", 0)), float(r.get("end_ts", 0)), gt_spans_sec)
            t_ious.append(tiou)

    # Pad binary matches to top_k with 0
    padded_matches = binary_matches + [0] * max(0, top_k - len(binary_matches))

    # Compute P@K
    p_at_1 = float(padded_matches[0]) if padded_matches else 0.0
    p_at_3 = round(sum(padded_matches[:3]) / 3.0, 3)
    p_at_5 = round(sum(padded_matches[:5]) / 5.0, 3)

    # Compute MRR (Reciprocal Rank)
    rr = 0.0
    for idx, m in enumerate(padded_matches):
        if m == 1:
            rr = round(1.0 / (idx + 1), 3)
            break

    # Compute Average Precision (AP)
    cum_matches = 0
    sum_prec = 0.0
    for idx, m in enumerate(padded_matches):
        if m == 1:
            cum_matches += 1
            sum_prec += cum_matches / (idx + 1)
    ap = round(sum_prec / max(1, sum(padded_matches)), 3) if sum(padded_matches) > 0 else 0.0

    mean_tiou = round(sum(t_ious) / len(t_ious), 3) if t_ious else 0.0

    failure_reason = ""
    if p_at_1 == 0.0:
        if not results:
            failure_reason = "No tracklets returned (below relevance threshold)"
        else:
            failure_reason = f"Top prediction was '{top_pred}' ({top_rel}%), expected '{gt_label}'"

    return {
        "video_filename": video_item["filename"],
        "category": cat,
        "query": query,
        "ground_truth_label": gt_label,
        "results_count": len(results),
        "top_prediction": top_pred,
        "top_relevance": top_rel,
        "p_at_1": p_at_1,
        "p_at_3": p_at_3,
        "p_at_5": p_at_5,
        "mrr": rr,
        "ap": ap,
        "temporal_iou": mean_tiou,
        "latency_ms": latency_ms,
        "failure_reason": failure_reason,
    }


def run_benchmark(
    lake=None,
    suite_name: str = "quick",
    sample_fps: int = 2,
    enable_hazards: bool = True,
    notes: str = "",
    progress_callback=None,
) -> dict:
    """Runs end-to-end benchmark evaluation and records results with MetricTracker."""
    if lake is None:
        from blue_lakehouse.lake.data_lake import SemanticVideoDataLake
        lake = SemanticVideoDataLake()

    videos = load_benchmark_suite(suite_name)
    if not videos:
        return {"error": "No benchmark test videos found on disk."}

    tracker = MetricTracker()
    query_results = []
    total_videos = len(videos)

    for v_idx, v_item in enumerate(videos, 1):
        v_path = v_item["path"]
        v_name = v_item["filename"]

        if progress_callback:
            progress_callback(v_idx, total_videos, f"Ingesting/verifying {v_name}...")

        # Ensure video is indexed in lakehouse
        is_indexed = (
            lake.table_exists() and len(lake.get_all_tracklets(video_path=v_path)) > 0
        )
        if not is_indexed and os.path.exists(v_path):
            try:
                lake.ingest_video_direct(
                    v_path,
                    camera_id="CAM_EVAL",
                    sample_fps=sample_fps,
                    enable_hazards=enable_hazards,
                )
            except Exception as e:
                print(f"⚠️ Error ingesting {v_name}: {e}")

        # Run queries
        queries = v_item.get("recommended_queries", [])[:2]
        if not queries:
            queries = [v_item.get("ground_truth", {}).get("label", "object")]

        for q in queries:
            q_res = evaluate_single_query(lake, v_item, q)
            query_results.append(q_res)

    if not query_results:
        return {"error": "No queries were successfully evaluated."}

    # Aggregate Summary Metrics
    total_q = len(query_results)
    mean_map = round(sum(q["ap"] for q in query_results) / total_q, 3)
    mean_p1 = round(sum(q["p_at_1"] for q in query_results) / total_q, 3)
    mean_p3 = round(sum(q["p_at_3"] for q in query_results) / total_q, 3)
    mean_p5 = round(sum(q["p_at_5"] for q in query_results) / total_q, 3)
    mean_mrr = round(sum(q["mrr"] for q in query_results) / total_q, 3)
    mean_tiou = round(sum(q["temporal_iou"] for q in query_results) / total_q, 3)
    pass_rate = round((sum(1 for q in query_results if q["p_at_1"] >= 1.0) / total_q) * 100, 1)
    avg_lat = round(sum(q["latency_ms"] for q in query_results) / total_q, 1)

    summary = {
        "mAP": mean_map,
        "p_at_1": mean_p1,
        "p_at_3": mean_p3,
        "p_at_5": mean_p5,
        "mrr": mean_mrr,
        "temporal_iou": mean_tiou,
        "pass_rate_pct": pass_rate,
        "avg_latency_ms": avg_lat,
    }

    # Aggregate Category Metrics
    category_metrics = {}
    cat_groups = {}
    for q in query_results:
        cat_groups.setdefault(q["category"], []).append(q)

    for cat, c_queries in cat_groups.items():
        cq_len = len(c_queries)
        category_metrics[cat] = {
            "mAP": round(sum(q["ap"] for q in c_queries) / cq_len, 3),
            "p_at_1": round(sum(q["p_at_1"] for q in c_queries) / cq_len, 3),
            "p_at_5": round(sum(q["p_at_5"] for q in c_queries) / cq_len, 3),
            "mrr": round(sum(q["mrr"] for q in c_queries) / cq_len, 3),
            "queries_tested": cq_len,
            "pass_rate_pct": round((sum(1 for q in c_queries if q["p_at_1"] >= 1.0) / cq_len) * 100, 1),
        }

    # Log to MetricTracker
    config = {
        "sample_fps": sample_fps,
        "enable_hazards": enable_hazards,
        "detector": getattr(lake, "detector_model", "yolo11n.pt"),
        "total_test_videos": total_videos,
    }
    run_id = tracker.log_run(
        suite_name=suite_name,
        summary_metrics=summary,
        category_metrics=category_metrics,
        query_results=query_results,
        config=config,
        notes=notes,
    )

    return {
        "run_id": run_id,
        "summary": summary,
        "category_metrics": category_metrics,
        "query_results": query_results,
    }

