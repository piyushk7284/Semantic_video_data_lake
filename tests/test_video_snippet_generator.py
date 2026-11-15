"""
test_video_snippet_generator.py
Comprehensive test suite for video_snippet_generator.py
"""

import os
import sys
import time
import shutil
from pathlib import Path

import cv2
import numpy as np

from blue_lakehouse.lake.video_snippet_generator import (
    generate_bounded_video_clip,
    generate_bounded_frame,
    draw_surveillance_box,
    get_video_metadata,
    COLOR_EMERALD_BGR,
    COLOR_ALERT_RED_BGR,
)

SAMPLE_VIDEO = "test_dataset/02_robbery_theft/Robbery002_x264.mp4"
TEST_THUMB_DIR = "./test_thumbnails_output"


def test_metadata():
    print("\n[TEST 1] Testing get_video_metadata...")
    meta = get_video_metadata(SAMPLE_VIDEO)
    assert meta["valid"] is True, "Metadata should be valid"
    assert meta["width"] == 320, f"Expected width 320, got {meta['width']}"
    assert meta["height"] == 240, f"Expected height 240, got {meta['height']}"
    assert meta["fps"] > 0, f"Expected fps > 0, got {meta['fps']}"
    assert meta["duration"] > 10.0, f"Expected duration > 10s, got {meta['duration']}"
    print(f"  ✓ Metadata: {meta['width']}x{meta['height']} @ {meta['fps']}fps, duration={meta['duration']:.2f}s")


def test_bounded_video_clip():
    print("\n[TEST 2] Testing generate_bounded_video_clip with surveillance bbox...")
    # Bounding box in Robbery002_x264.mp4 (320x240)
    bbox = [40, 50, 160, 200]
    label = "Robbery Suspect"
    match_pct = 96

    t0 = time.perf_counter()
    clip_path = generate_bounded_video_clip(
        video_path=SAMPLE_VIDEO,
        start_ts=2.0,
        end_ts=5.0,
        bbox=bbox,
        label=label,
        match_pct=match_pct,
        output_dir=TEST_THUMB_DIR,
        pad_sec=0.5,
    )
    t_render = time.perf_counter() - t0

    assert clip_path, "Output path must not be empty"
    assert os.path.exists(clip_path), f"File {clip_path} does not exist"
    file_size = os.path.getsize(clip_path)
    assert file_size > 5000, f"File size too small: {file_size} bytes"
    print(f"  ✓ Rendered clip to: {clip_path} ({file_size / 1024:.1f} KB in {t_render:.2f}s)")

    # Verify OpenCV can read the generated clip
    cap = cv2.VideoCapture(clip_path)
    assert cap.isOpened(), "cv2.VideoCapture should be able to open generated MP4"
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ret, frame = cap.read()
    cap.release()

    assert ret is True and frame is not None, "Failed to read first frame from generated MP4"
    assert frame_count > 0, f"Frame count should be > 0, got {frame_count}"
    assert w % 2 == 0 and h % 2 == 0, f"Dimensions must be even for yuv420p: {w}x{h}"
    print(f"  ✓ OpenCV verified: {w}x{h}, {frame_count} frames @ {fps:.1f}fps")

    # Verify permanent caching: second call must be instantaneous
    t_cache_start = time.perf_counter()
    cached_path = generate_bounded_video_clip(
        video_path=SAMPLE_VIDEO,
        start_ts=2.0,
        end_ts=5.0,
        bbox=bbox,
        label=label,
        match_pct=match_pct,
        output_dir=TEST_THUMB_DIR,
        pad_sec=0.5,
    )
    t_cached = time.perf_counter() - t_cache_start
    assert cached_path == clip_path, "Cached path should match original"
    assert t_cached < 0.05, f"Cache retrieval should be instant, took {t_cached:.4f}s"
    print(f"  ✓ Permanent cache hit: {t_cached*1000:.2f}ms (instant return)")


def test_clean_trimmed_subclip():
    print("\n[TEST 3] Testing generate_bounded_video_clip without bbox (clean subclip)...")
    clip_path = generate_bounded_video_clip(
        video_path=SAMPLE_VIDEO,
        start_ts=10.0,
        end_ts=12.5,
        bbox=None,
        output_dir=TEST_THUMB_DIR,
        pad_sec=0.5,
    )
    assert clip_path and os.path.exists(clip_path), "Clean subclip must exist"
    file_size = os.path.getsize(clip_path)
    assert file_size > 5000, f"File size too small: {file_size} bytes"

    cap = cv2.VideoCapture(clip_path)
    assert cap.isOpened()
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ret, frame = cap.read()
    cap.release()
    assert ret and fc > 0, "Clean subclip must have readable frames"
    print(f"  ✓ Clean subclip verified: {clip_path} ({file_size / 1024:.1f} KB, {fc} frames)")


def test_bounded_frame_thumbnail():
    print("\n[TEST 4] Testing generate_bounded_frame (16:9 thumbnail)...")
    bbox = [50, 40, 180, 210]
    label = "Perimeter Intruder"
    match_pct = 92

    t0 = time.perf_counter()
    img_path = generate_bounded_frame(
        video_path=SAMPLE_VIDEO,
        timestamp=3.5,
        bbox=bbox,
        label=label,
        match_pct=match_pct,
        output_dir=TEST_THUMB_DIR,
        target_width=1280,
        target_height=720,
    )
    t_render = time.perf_counter() - t0

    assert img_path and os.path.exists(img_path), "Image thumbnail must exist"
    img_size = os.path.getsize(img_path)
    assert img_size > 1000, f"Thumbnail size too small: {img_size} bytes"

    img = cv2.imread(img_path)
    assert img is not None, "cv2.imread must be able to load thumbnail"
    h, w, c = img.shape
    assert (w, h) == (1280, 720), f"Expected 1280x720, got {w}x{h}"
    print(f"  ✓ High-res 16:9 thumbnail verified: {img_path} ({w}x{h}, {img_size / 1024:.1f} KB in {t_render:.2f}s)")

    # Verify permanent caching
    t_cache = time.perf_counter()
    cached_img = generate_bounded_frame(
        video_path=SAMPLE_VIDEO,
        timestamp=3.5,
        bbox=bbox,
        label=label,
        match_pct=match_pct,
        output_dir=TEST_THUMB_DIR,
        target_width=1280,
        target_height=720,
    )
    t_cached = time.perf_counter() - t_cache
    assert cached_img == img_path
    assert t_cached < 0.05
    print(f"  ✓ Thumbnail cache hit: {t_cached*1000:.2f}ms")


def test_normalized_bbox_and_colors():
    print("\n[TEST 5] Testing normalized bbox [0, 1] and color assignment...")
    frame = np.full((480, 640, 3), (30, 30, 30), dtype=np.uint8)

    # 1. Threat label should trigger alert red
    frame_red = frame.copy()
    draw_surveillance_box(frame_red, [0.1, 0.1, 0.4, 0.6], label="Active Weapon Threat", match_pct=99)
    # Check that red pixels exist in frame_red
    has_red = np.any((frame_red[:, :, 2] > 200) & (frame_red[:, :, 0] < 100))
    assert has_red, "Threat label must produce crisp alert red stroke"
    print("  ✓ Alert red applied for threat label")

    # 2. General label should trigger emerald
    frame_green = frame.copy()
    draw_surveillance_box(frame_green, [0.5, 0.2, 0.9, 0.8], label="Person Walking", match_pct=94)
    # Check that emerald pixels (G > 150, R < 50) exist
    has_emerald = np.any((frame_green[:, :, 1] > 150) & (frame_green[:, :, 2] < 50))
    assert has_emerald, "Standard label must produce clean emerald stroke"
    print("  ✓ Emerald applied for standard label")


def test_edge_cases():
    print("\n[TEST 6] Testing edge cases (invalid video, clamping, empty box)...")
    # Non-existent video
    res = generate_bounded_video_clip("non_existent_12345.mp4", 1.0, 3.0)
    assert res == "", f"Non-existent video should return empty string, got '{res}'"

    res_frame = generate_bounded_frame("non_existent_12345.mp4", 1.0)
    assert res_frame == "", f"Non-existent video thumbnail should return empty string, got '{res_frame}'"

    # Start time beyond duration
    res_clamp = generate_bounded_video_clip(SAMPLE_VIDEO, 200.0, 205.0, output_dir=TEST_THUMB_DIR)
    assert res_clamp and os.path.exists(res_clamp), "Clamped timestamp should still succeed"
    print("  ✓ Edge cases passed successfully")


def main():
    print("=" * 70)
    print("RUNNING VIDEO SNIPPET GENERATOR TEST SUITE")
    print("=" * 70)

    Path(TEST_THUMB_DIR).mkdir(parents=True, exist_ok=True)
    try:
        test_metadata()
        test_bounded_video_clip()
        test_clean_trimmed_subclip()
        test_bounded_frame_thumbnail()
        test_normalized_bbox_and_colors()
        test_edge_cases()
        print("\n" + "=" * 70)
        print("🎉 ALL TESTS PASSED SUCCESSFULLY!")
        print("=" * 70)
    finally:
        # Clean up test output directory
        if os.path.exists(TEST_THUMB_DIR):
            shutil.rmtree(TEST_THUMB_DIR)
            print(f"Cleaned up temporary test directory: {TEST_THUMB_DIR}")


if __name__ == "__main__":
    main()
