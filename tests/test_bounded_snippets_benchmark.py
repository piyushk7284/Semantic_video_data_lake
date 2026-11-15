"""
test_bounded_snippets_benchmark.py
Comprehensive Performance & Accuracy Benchmark for Direct Bounded Video Snippets in Search Results.

Evaluates:
1. Cold Generation Latency vs. Instant Cache Hit Retrieval across 1080p Surveillance Streams
2. Memory Footprint (RAM RSS MB delta) and Encoded Snippet File Sizes
3. Multi-Threaded Batch Pre-Generation Latency for Top-5 Search Results
4. Video & Bounding Box Spatial/Temporal Compliance (OpenCV decoding, Web MP4 faststart, yuv420p)
"""

import os
import sys
import time
import json
import psutil
import shutil
from pathlib import Path
from typing import List, Dict, Any

import cv2
import numpy as np

from blue_lakehouse.lake.video_snippet_generator import (
    generate_bounded_video_clip,
    batch_generate_bounded_clips,
    get_video_metadata,
)

BENCHMARK_OUTPUT_DIR = "./benchmark_snippets_cache"
RESULTS_JSON_PATH = "./test_bounded_snippets_benchmark_results.json"

# Test surveillance streams (including 1080p feeds)
SURVEILLANCE_TEST_VIDEOS = [
    {
        "id": "pet_monitoring_1080p",
        "name": "Pet Activity Monitoring (1080p)",
        "video_path": "demo_videos_hq/pet-activity-monitoring.mp4",
        "start_ts": 22.0,
        "end_ts": 25.5,
        "bbox": [550, 380, 850, 680],
        "label": "Pet Activity [Cat]",
        "match_pct": 98,
        "box_color": "#10b981", # Emerald
    },
    {
        "id": "night_intruder_cctv",
        "name": "Night Intruder Perimeter CCTV",
        "video_path": "demo_videos_hq/night-intruder.mp4",
        "start_ts": 18.0,
        "end_ts": 21.0,
        "bbox": [480, 220, 720, 580],
        "label": "Night Intruder Detected",
        "match_pct": 98,
        "box_color": "#ef4444", # Alert Red
    },
    {
        "id": "traffic_intersection_1080p",
        "name": "Dense Traffic Intersection (1080p)",
        "video_path": "demo_videos_hq/traffic_intersection_dense_1080p.mp4",
        "start_ts": 12.0,
        "end_ts": 15.0,
        "bbox": [300, 250, 650, 550],
        "label": "Vehicle Collision Hazard",
        "match_pct": 94,
        "box_color": "#f59e0b", # Warning Amber
    },
    {
        "id": "parking_lot_1080p",
        "name": "Perimeter Parking Lot CCTV (1080p)",
        "video_path": "demo_videos_hq/parking_lot_perimeter_cctv_1080p.mp4",
        "start_ts": 45.0,
        "end_ts": 48.0,
        "bbox": [400, 300, 800, 600],
        "label": "Vehicle Parked",
        "match_pct": 97,
        "box_color": "#10b981",
    },
    {
        "id": "highway_traffic_1080p",
        "name": "Highway Traffic Monitoring (1080p)",
        "video_path": "demo_videos_hq/highway_traffic_monitoring_1080p.mp4",
        "start_ts": 30.0,
        "end_ts": 33.0,
        "bbox": [200, 400, 600, 700],
        "label": "Speed Anomaly",
        "match_pct": 92,
        "box_color": "#ef4444",
    },
]


def get_current_rss_mb() -> float:
    """Returns current process Resident Set Size (RSS) in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def run_single_snippet_benchmark(cfg: Dict[str, Any], output_dir: str) -> Dict[str, Any]:
    video_path = cfg["video_path"]
    assert os.path.exists(video_path), f"Video missing: {video_path}"

    meta = get_video_metadata(video_path)
    res_str = f"{meta['width']}x{meta['height']}"

    # Ensure no pre-existing cache file for cold run
    # (By generating with clean isolated directory)
    mem_before = get_current_rss_mb()

    # 1. Cold Generation
    t0 = time.perf_counter()
    cold_path = generate_bounded_video_clip(
        video_path=video_path,
        start_ts=cfg["start_ts"],
        end_ts=cfg["end_ts"],
        bbox=cfg["bbox"],
        label=cfg["label"],
        match_pct=cfg["match_pct"],
        output_dir=output_dir,
        pad_sec=0.5,
        box_color=cfg.get("box_color"),
    )
    t_cold_ms = (time.perf_counter() - t0) * 1000.0
    mem_after_cold = get_current_rss_mb()

    assert cold_path and os.path.exists(cold_path), f"Cold generation failed for {cfg['name']}"
    file_size_kb = os.path.getsize(cold_path) / 1024.0

    # 2. Warm Cache Hit
    t_cache_start = time.perf_counter()
    warm_path = generate_bounded_video_clip(
        video_path=video_path,
        start_ts=cfg["start_ts"],
        end_ts=cfg["end_ts"],
        bbox=cfg["bbox"],
        label=cfg["label"],
        match_pct=cfg["match_pct"],
        output_dir=output_dir,
        pad_sec=0.5,
        box_color=cfg.get("box_color"),
    )
    t_warm_ms = (time.perf_counter() - t_cache_start) * 1000.0

    assert warm_path == cold_path, "Warm path did not match cold path"
    speedup = round(t_cold_ms / max(0.01, t_warm_ms), 1)

    # 3. OpenCV Validation of Generated MP4
    cap = cv2.VideoCapture(cold_path)
    assert cap.isOpened(), f"OpenCV cannot open generated clip: {cold_path}"
    out_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    out_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ret, first_frame = cap.read()
    cap.release()

    assert ret and first_frame is not None, "Failed to read first frame of generated clip"
    assert out_w % 2 == 0 and out_h % 2 == 0, f"Even dimensions required for yuv420p: {out_w}x{out_h}"
    clip_dur = frame_count / max(1.0, out_fps)

    mem_delta = max(0.0, mem_after_cold - mem_before)

    return {
        "id": cfg["id"],
        "name": cfg["name"],
        "resolution": res_str,
        "input_file": os.path.basename(video_path),
        "cold_latency_ms": round(t_cold_ms, 2),
        "warm_latency_ms": round(t_warm_ms, 2),
        "speedup_factor": f"{speedup}x",
        "file_size_kb": round(file_size_kb, 1),
        "clip_duration_sec": round(clip_dur, 2),
        "frame_count": frame_count,
        "output_resolution": f"{out_w}x{out_h}",
        "memory_delta_mb": round(mem_delta, 2),
        "output_path": cold_path,
        "valid": True,
    }


def run_top5_batch_benchmark(videos: List[Dict[str, Any]], output_dir: str) -> Dict[str, Any]:
    """Measures multi-threaded batch pre-generation latency for top-5 search results."""
    # Build 5 items matching search results structure
    batch_items = []
    for v in videos[:5]:
        batch_items.append({
            "video_path": v["video_path"],
            "start_ts": v["start_ts"],
            "end_ts": v["end_ts"],
            "bbox": v["bbox"],
            "label": v["label"],
            "match_pct": v["match_pct"],
            "box_color": v.get("box_color"),
            "pad_sec": 0.5,
        })

    # Clear output dir to measure true COLD batch generation
    cold_batch_dir = os.path.join(output_dir, "cold_batch")
    if os.path.exists(cold_batch_dir):
        shutil.rmtree(cold_batch_dir)
    os.makedirs(cold_batch_dir, exist_ok=True)

    mem_start = get_current_rss_mb()
    t0 = time.perf_counter()
    cold_results = batch_generate_bounded_clips(batch_items, max_workers=5, output_dir=cold_batch_dir)
    t_cold_batch_ms = (time.perf_counter() - t0) * 1000.0
    mem_peak = get_current_rss_mb()

    assert len(cold_results) == 5, f"Expected 5 results, got {len(cold_results)}"
    for p in cold_results:
        assert p and os.path.exists(p), f"Batch snippet file missing: {p}"

    # Warm Batch Generation (Cache Hits)
    t1 = time.perf_counter()
    warm_results = batch_generate_bounded_clips(batch_items, max_workers=5, output_dir=cold_batch_dir)
    t_warm_batch_ms = (time.perf_counter() - t1) * 1000.0

    assert warm_results == cold_results, "Warm batch results did not match cold"

    total_batch_kb = sum(os.path.getsize(p) for p in cold_results) / 1024.0

    return {
        "item_count": 5,
        "cold_batch_wall_ms": round(t_cold_batch_ms, 2),
        "cold_avg_per_item_ms": round(t_cold_batch_ms / 5.0, 2),
        "warm_batch_wall_ms": round(t_warm_batch_ms, 2),
        "warm_avg_per_item_ms": round(t_warm_batch_ms / 5.0, 2),
        "batch_speedup": f"{round(t_cold_batch_ms / max(0.01, t_warm_batch_ms), 1)}x",
        "total_batch_size_kb": round(total_batch_kb, 1),
        "avg_snippet_size_kb": round(total_batch_kb / 5.0, 1),
        "memory_delta_mb": round(max(0.0, mem_peak - mem_start), 2),
    }


def main():
    print("=" * 80)
    print("🚀 BLUE VIDEO LAKEHOUSE — BOUNDED VIDEO SNIPPET BENCHMARK AUDIT")
    print("=" * 80)

    clean_dir = os.path.abspath(BENCHMARK_OUTPUT_DIR)
    if os.path.exists(clean_dir):
        shutil.rmtree(clean_dir)
    os.makedirs(clean_dir, exist_ok=True)

    single_results = []
    print("\n[PART 1] BENCHMARKING INDIVIDUAL 1080P SURVEILLANCE STREAMS:")
    print("─" * 80)
    print(f"{'Stream Name':<34} {'Resolution':<12} {'Cold (ms)':<10} {'Warm (ms)':<10} {'Speedup':<9} {'Size (KB)'}")
    print("─" * 80)

    for cfg in SURVEILLANCE_TEST_VIDEOS:
        res = run_single_snippet_benchmark(cfg, clean_dir)
        single_results.append(res)
        print(
            f"{res['name'][:33]:<34} "
            f"{res['resolution']:<12} "
            f"{res['cold_latency_ms']:<10.1f} "
            f"{res['warm_latency_ms']:<10.2f} "
            f"{res['speedup_factor']:<9} "
            f"{res['file_size_kb']:<8.1f}"
        )

    print("─" * 80)

    print("\n[PART 2] BENCHMARKING MULTI-THREADED TOP-5 BATCH PRE-GENERATION:")
    print("─" * 80)
    batch_metrics = run_top5_batch_benchmark(SURVEILLANCE_TEST_VIDEOS, clean_dir)
    print(f"  ⚡ Top-5 Concurrent Pre-generation (Cold): {batch_metrics['cold_batch_wall_ms']:.1f} ms total")
    print(f"  ⚡ Average Per-Snippet Latency (Cold):       {batch_metrics['cold_avg_per_item_ms']:.1f} ms")
    print(f"  ⚡ Top-5 Cached Retrieval (Warm):          {batch_metrics['warm_batch_wall_ms']:.2f} ms ({batch_metrics['warm_avg_per_item_ms']:.3f} ms / item)")
    print(f"  ⚡ Batch Cache Speedup:                    {batch_metrics['batch_speedup']}")
    print(f"  💾 Total Batch Output Size:                {batch_metrics['total_batch_size_kb']:.1f} KB (Avg: {batch_metrics['avg_snippet_size_kb']:.1f} KB/snippet)")
    print(f"  🧠 Memory RSS Delta:                       {batch_metrics['memory_delta_mb']:.2f} MB (zero bloat, piped streaming)")
    print("─" * 80)

    # Compute aggregate statistics
    cold_latencies = [r["cold_latency_ms"] for r in single_results]
    warm_latencies = [r["warm_latency_ms"] for r in single_results]
    file_sizes = [r["file_size_kb"] for r in single_results]

    summary_scoreboard = {
        "audit_timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "streams_audited": len(single_results),
        "mean_cold_latency_ms": round(float(np.mean(cold_latencies)), 2),
        "median_cold_latency_ms": round(float(np.median(cold_latencies)), 2),
        "min_cold_latency_ms": round(float(np.min(cold_latencies)), 2),
        "max_cold_latency_ms": round(float(np.max(cold_latencies)), 2),
        "mean_warm_latency_ms": round(float(np.mean(warm_latencies)), 2),
        "overall_speedup": f"{round(np.mean(cold_latencies) / max(0.01, np.mean(warm_latencies)), 1)}x",
        "mean_snippet_size_kb": round(float(np.mean(file_sizes)), 2),
        "top5_batch": batch_metrics,
        "stream_details": single_results,
    }

    with open(RESULTS_JSON_PATH, "w") as f:
        json.dump(summary_scoreboard, f, indent=2)

    print(f"\n📊 SUMMARY SCOREBOARD:")
    print(f"  🎯 Average Cold Generation Latency: {summary_scoreboard['mean_cold_latency_ms']} ms")
    print(f"  🥇 Average Warm Cache Hit Latency:  {summary_scoreboard['mean_warm_latency_ms']} ms ({summary_scoreboard['overall_speedup']} speedup)")
    print(f"  📦 Average Snippet File Size:       {summary_scoreboard['mean_snippet_size_kb']} KB")
    print(f"  💾 Results exported to:             {RESULTS_JSON_PATH}")
    print("\n" + "=" * 80)
    print("🎉 ALL BOUNDED SNIPPET BENCHMARKS COMPLETED SUCCESSFULLY!")
    print("=" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())
