"""
test_bbox_timeline.py
Comprehensive test suite for temporal merging and bbox_timeline rendering.
"""

import os
import sys
import time
import cv2
import numpy as np

from blue_lakehouse.ui.ui_components import create_bounded_video_snippet, batch_pregenerate_bounded_snippets
from blue_lakehouse.lake.video_snippet_generator import generate_bounded_video_clip

SAMPLE_VIDEO = "test_dataset/02_robbery_theft/Robbery002_x264.mp4"


def test_timeline_rendering():
    print("\n[TEST 1] Testing create_bounded_video_snippet with bbox_timeline...")
    # Interval 1: 2.0 - 4.0s (Person)
    # Gap: 4.0 - 7.0s (No detection - merged due to proximity <= 5s)
    # Interval 2: 7.0 - 9.0s (Person)
    timeline = [
        {
            "start_ts": 2.0,
            "end_ts": 4.0,
            "bbox": [50, 40, 160, 180],
            "label": "Suspect A",
            "match_pct": 96,
        },
        {
            "start_ts": 7.0,
            "end_ts": 9.0,
            "bbox": [60, 50, 170, 190],
            "label": "Suspect A",
            "match_pct": 92,
        },
    ]

    t0 = time.perf_counter()
    clip_p = create_bounded_video_snippet(
        video_path=SAMPLE_VIDEO,
        start_ts=2.0,
        end_ts=9.0,
        bbox=None,  # Base bbox None, relying entirely on timeline
        bbox_timeline=timeline,
        temporal_padding=0.5,
    )
    t_tot = time.perf_counter() - t0

    assert clip_p and os.path.exists(clip_p), "Clip must exist"
    assert os.path.getsize(clip_p) > 1024, "Clip size must be > 1KB"
    print(f"  ✓ Rendered timeline clip in {t_tot*1000:.2f}ms: {clip_p}")

    # Inspect frames along the clip timeline
    cap = cv2.VideoCapture(clip_p)
    assert cap.isOpened()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  ✓ Total frames: {fc} @ {fps:.1f} fps")

    # eff_start was max(0, 2.0 - 0.5) = 1.5s
    # Interval 1 is 2.0 - 4.0s -> clip relative time: (2.0 - 1.5) to (4.0 - 1.5) = 0.5s to 2.5s
    # Gap is 4.0 - 7.0s -> clip relative time: 2.5s to 5.5s
    # Interval 2 is 7.0 - 9.0s -> clip relative time: 5.5s to 7.5s

    # Sample frame at relative time 1.5s (inside Interval 1)
    cap.set(cv2.CAP_PROP_POS_MSEC, 1500)
    ret1, frame1 = cap.read()
    assert ret1 and frame1 is not None

    # Sample frame at relative time 4.0s (inside Gap)
    cap.set(cv2.CAP_PROP_POS_MSEC, 4000)
    ret_gap, frame_gap = cap.read()
    assert ret_gap and frame_gap is not None

    # Sample frame at relative time 6.5s (inside Interval 2)
    cap.set(cv2.CAP_PROP_POS_MSEC, 6500)
    ret2, frame2 = cap.read()
    assert ret2 and frame2 is not None

    cap.release()

    # Emerald badge color in BGR: (129, 185, 16) or (16, 185, 129)
    # Check that emerald color pixels exist in frame1 (Interval 1)
    has_emerald1 = np.any((frame1[:, :, 1] > 160) & (frame1[:, :, 2] < 50))
    print(f"  ✓ Interval 1 has bounding box overlay: {has_emerald1}")
    assert has_emerald1, "Interval 1 should have emerald bounding box"

    # Check that emerald color pixels do NOT exist in frame_gap (Gap)
    has_emerald_gap = np.any((frame_gap[:, :, 1] > 160) & (frame_gap[:, :, 2] < 50))
    print(f"  ✓ Gap has NO bounding box overlay: {not has_emerald_gap}")
    assert not has_emerald_gap, "Gap between merged events should NOT have bounding box"

    # Check that emerald color pixels exist in frame2 (Interval 2)
    has_emerald2 = np.any((frame2[:, :, 1] > 160) & (frame2[:, :, 2] < 50))
    print(f"  ✓ Interval 2 has bounding box overlay: {has_emerald2}")
    assert has_emerald2, "Interval 2 should have emerald bounding box"

    # Verify deterministic permanent caching
    t_c0 = time.perf_counter()
    cached_p = create_bounded_video_snippet(
        video_path=SAMPLE_VIDEO,
        start_ts=2.0,
        end_ts=9.0,
        bbox=None,
        bbox_timeline=timeline,
        temporal_padding=0.5,
    )
    t_cache = time.perf_counter() - t_c0
    assert cached_p == clip_p
    print(f"  ✓ Permanent cache hit with timeline: {t_cache*1000:.3f}ms")


def test_batch_with_timeline():
    print("\n[TEST 2] Testing batch_pregenerate_bounded_snippets with bbox_timeline...")
    events = [
        {
            "video_path": SAMPLE_VIDEO,
            "start_ts": 2.0,
            "end_ts": 8.0,
            "bbox_timeline": [
                {"start_ts": 2.0, "end_ts": 4.0, "bbox": [40, 50, 150, 180], "label": "Shoplifting", "match_pct": 95},
                {"start_ts": 6.0, "end_ts": 8.0, "bbox": [50, 60, 160, 190], "label": "Shoplifting", "match_pct": 91},
            ],
            "class_name": "Shoplifting",
            "relevance_score": 95.0,
        },
        {
            "video_path": SAMPLE_VIDEO,
            "start_ts": 12.0,
            "end_ts": 18.0,
            "bbox_timeline": [
                {"start_ts": 12.0, "end_ts": 14.5, "bbox": [30, 40, 130, 170], "label": "Threat", "match_pct": 98},
                {"start_ts": 16.0, "end_ts": 18.0, "bbox": [35, 45, 135, 175], "label": "Threat", "match_pct": 94},
            ],
            "class_name": "Threat",
            "relevance_score": 98.0,
        },
    ]

    t0 = time.perf_counter()
    results = batch_pregenerate_bounded_snippets(events, max_workers=2, limit=2)
    t_tot = time.perf_counter() - t0

    assert len(results) == 2, f"Expected 2 results, got {len(results)}"
    for idx, path in results.items():
        assert path and os.path.exists(path)
        assert events[idx].get("snippet_path") == path
    print(f"  ✓ Batch pregenerated 2 timeline snippets in {t_tot*1000:.2f}ms")


def test_video_snippet_generator_timeline():
    print("\n[TEST 3] Testing generate_bounded_video_clip with bbox_timeline...")
    timeline = [
        {"start_ts": 1.0, "end_ts": 2.5, "bbox": [30, 30, 100, 120], "label": "Intruder", "match_pct": 97},
        {"start_ts": 4.5, "end_ts": 6.0, "bbox": [40, 40, 110, 130], "label": "Intruder", "match_pct": 93},
    ]

    clip_p = generate_bounded_video_clip(
        video_path=SAMPLE_VIDEO,
        start_ts=1.0,
        end_ts=6.0,
        bbox=None,
        bbox_timeline=timeline,
        pad_sec=0.5,
    )
    assert clip_p and os.path.exists(clip_p)
    print(f"  ✓ video_snippet_generator.py rendered timeline clip: {clip_p}")


def main():
    print("=" * 70)
    print("RUNNING BBOX_TIMELINE & TEMPORAL MERGING TEST SUITE")
    print("=" * 70)

    test_timeline_rendering()
    test_batch_with_timeline()
    test_video_snippet_generator_timeline()

    print("\n" + "=" * 70)
    print("🎉 ALL TIMELINE & TEMPORAL MERGING TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
