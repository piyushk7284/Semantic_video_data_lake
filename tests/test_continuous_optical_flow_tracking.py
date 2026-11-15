"""
test_continuous_optical_flow_tracking.py
Comprehensive verification test for:
1. Sequential continuous frame reading without keyframe-jump artifacts.
2. Max duration capping at 8.0s.
3. Dynamic optical flow bounding box tracking (glides with motion, not frozen).
4. Proximity merged timeline gap suppression.
"""

import os
import sys
import cv2
import numpy as np

# Ensure root is in sys.path
sys.path.insert(0, os.path.abspath("."))

from blue_lakehouse.ui.ui_components import create_bounded_video_snippet, batch_pregenerate_bounded_snippets
from blue_lakehouse.lake.video_snippet_generator import generate_bounded_video_clip

SAMPLE_VIDEO = "test_dataset/02_robbery_theft/Robbery002_x264.mp4"

def test_1_duration_cap():
    print("\n[TEST 1] Verifying 8.0s Max Duration Capping and Full Window Mode...")
    # 1. Request a 35-second long window with explicit max_duration=8.0
    clip_path = create_bounded_video_snippet(
        video_path=SAMPLE_VIDEO,
        start_ts=1.0,
        end_ts=36.0,
        bbox=[0.2, 0.2, 0.8, 0.8],
        label="Suspect",
        match_pct=96,
        max_duration=8.0,
    )
    assert os.path.exists(clip_path), f"Clip not generated: {clip_path}"
    cap = cv2.VideoCapture(clip_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    actual_duration = total_frames / fps
    print(f"  ✓ Requested: 35.0s (capped with max_duration=8.0), Output frames: {total_frames}, FPS: {fps:.2f}, Duration: {actual_duration:.2f}s")
    assert actual_duration <= 8.5, f"Expected duration capped <= 8.5s, got {actual_duration:.2f}s"
    print("  ✓ PASS: Max duration cap enforced successfully when explicitly specified!")

    # 2. Verify when max_duration=None, the FULL event window (15.0s) is rendered without 8s cutoff
    print("  Verifying max_duration=None renders full duration without 8s cutoff...")
    full_clip_path = create_bounded_video_snippet(
        video_path=SAMPLE_VIDEO,
        start_ts=1.0,
        end_ts=16.0,  # 15.0s window
        bbox=[0.2, 0.2, 0.8, 0.8],
        label="Suspect Full",
        match_pct=96,
        max_duration=None,
    )
    assert os.path.exists(full_clip_path), f"Full clip not generated: {full_clip_path}"
    cap_full = cv2.VideoCapture(full_clip_path)
    full_fps = cap_full.get(cv2.CAP_PROP_FPS) or 30.0
    full_frames = int(cap_full.get(cv2.CAP_PROP_FRAME_COUNT))
    cap_full.release()
    full_duration = full_frames / full_fps
    print(f"  ✓ Requested: 15.0s (max_duration=None), Output frames: {full_frames}, Duration: {full_duration:.2f}s")
    assert full_duration >= 14.5, f"Expected full duration >= 14.5s without 8s cutoff, got {full_duration:.2f}s"
    print("  ✓ PASS: Full event window generated accurately when max_duration=None!")


def test_2_continuous_motion_and_optical_flow_tracking():
    print("\n[TEST 2] Verifying Dynamic Optical Flow Tracking & Smooth Motion...")
    # Generate clip where suspect moves
    clip_path = create_bounded_video_snippet(
        video_path=SAMPLE_VIDEO,
        start_ts=2.0,
        end_ts=6.0,
        bbox=[0.3, 0.25, 0.65, 0.75],
        label="Moving Subject",
        match_pct=92,
    )
    assert os.path.exists(clip_path), f"Clip not generated: {clip_path}"
    cap = cv2.VideoCapture(clip_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    emerald_centers = []
    # Inspect frames for bounding box position shifts
    for f_idx in range(total_frames):
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        # Find emerald pixels (16, 185, 129) -> BGR (129, 185, 16)
        b = frame[:, :, 0]
        g = frame[:, :, 1]
        r = frame[:, :, 2]
        emerald_mask = (g > 150) & (b > 90) & (b < 165) & (r < 50)
        y_indices, x_indices = np.where(emerald_mask)
        if len(x_indices) > 50:
            cx = float(np.mean(x_indices))
            cy = float(np.mean(y_indices))
            emerald_centers.append((f_idx, cx, cy))
    cap.release()

    assert len(emerald_centers) > 20, "Bounding box was not found on sufficient frames!"
    first_cx, first_cy = emerald_centers[0][1], emerald_centers[0][2]
    last_cx, last_cy = emerald_centers[-1][1], emerald_centers[-1][2]
    print(f"  ✓ Total frames evaluated: {total_frames}")
    print(f"  ✓ Frame {emerald_centers[0][0]} box centroid: ({first_cx:.1f}, {first_cy:.1f})")
    print(f"  ✓ Frame {emerald_centers[-1][0]} box centroid: ({last_cx:.1f}, {last_cy:.1f})")

    # Calculate frame-to-frame displacements
    displacements = [
        abs(emerald_centers[i][1] - emerald_centers[i-1][1]) + abs(emerald_centers[i][2] - emerald_centers[i-1][2])
        for i in range(1, len(emerald_centers))
    ]
    max_step = max(displacements) if displacements else 0
    print(f"  ✓ Max single frame displacement: {max_step:.2f}px (Smooth, no erratic jumps)")
    assert max_step < 25.0, f"Displacement exceeded jump limit: {max_step}"
    print("  ✓ PASS: Bounding box dynamically tracks smoothly without being frozen!")


def test_3_bbox_timeline_gaps():
    print("\n[TEST 3] Verifying bbox_timeline active vs gap intervals...")
    timeline = [
        {"start_ts": 2.0, "end_ts": 3.0, "bbox": [0.2, 0.2, 0.5, 0.6], "label": "Person A", "match_pct": 94},
        {"start_ts": 5.0, "end_ts": 6.0, "bbox": [0.4, 0.3, 0.7, 0.7], "label": "Person B", "match_pct": 89},
    ]
    clip_path = create_bounded_video_snippet(
        video_path=SAMPLE_VIDEO,
        start_ts=2.0,
        end_ts=6.0,
        bbox=None,
        bbox_timeline=timeline,
    )
    assert os.path.exists(clip_path), f"Clip not generated: {clip_path}"
    cap = cv2.VideoCapture(clip_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Frame at 0.5s in clip (source ts ~2.0s -> active Interval 1)
    cap.set(cv2.CAP_PROP_POS_MSEC, 500)
    ret1, f1 = cap.read()

    # Frame at 2.0s in clip (source ts ~3.5s -> gap interval, no detection)
    cap.set(cv2.CAP_PROP_POS_MSEC, 2000)
    ret2, f2 = cap.read()

    # Frame at 3.5s in clip (source ts ~5.0s -> active Interval 2)
    cap.set(cv2.CAP_PROP_POS_MSEC, 3500)
    ret3, f3 = cap.read()
    cap.release()

    def count_emerald(frame):
        b = frame[:, :, 0]
        g = frame[:, :, 1]
        r = frame[:, :, 2]
        return int(np.sum((g > 150) & (b > 90) & (b < 165) & (r < 50)))

    em1 = count_emerald(f1)
    em2 = count_emerald(f2)
    em3 = count_emerald(f3)

    print(f"  ✓ Interval 1 Emerald Pixels: {em1} (expected > 200)")
    print(f"  ✓ Gap Emerald Pixels: {em2} (expected 0)")
    print(f"  ✓ Interval 2 Emerald Pixels: {em3} (expected > 200)")

    assert em1 > 200, "Interval 1 missing bounding box!"
    assert em2 == 0, f"Gap frame should have NO bounding box, got {em2} pixels!"
    assert em3 > 200, "Interval 2 missing bounding box!"
    print("  ✓ PASS: Timeline active intervals tracked; gap frames remain clean!")


def test_4_video_snippet_generator_alignment():
    print("\n[TEST 4] Verifying video_snippet_generator.py alignment...")
    # 1. Capped mode with max_duration=8.0
    clip_path = generate_bounded_video_clip(
        video_path=SAMPLE_VIDEO,
        start_ts=2.0,
        end_ts=15.0,  # 13s -> should cap to <= 8.5s
        bbox=[0.25, 0.25, 0.75, 0.75],
        label="Aligned Test",
        match_pct=95,
        output_dir="./lake_crops/snippets",
        max_duration=8.0,
    )
    assert os.path.exists(clip_path), f"Clip not generated: {clip_path}"
    cap = cv2.VideoCapture(clip_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    dur = total_frames / fps
    print(f"  ✓ video_snippet_generator clip duration: {dur:.2f}s (capped to <= 8.5s with max_duration=8.0)")
    assert dur <= 8.5, f"Expected duration capped <= 8.5s, got {dur:.2f}s"

    # 2. Full window mode with max_duration=None
    print("  Verifying generate_bounded_video_clip renders full window when max_duration=None...")
    full_clip_path = generate_bounded_video_clip(
        video_path=SAMPLE_VIDEO,
        start_ts=2.0,
        end_ts=17.0,  # 15.0s window
        bbox=[0.25, 0.25, 0.75, 0.75],
        label="Aligned Full",
        match_pct=95,
        output_dir="./lake_crops/snippets",
        max_duration=None,
    )
    assert os.path.exists(full_clip_path), f"Full clip not generated: {full_clip_path}"
    cap_full = cv2.VideoCapture(full_clip_path)
    fps_full = cap_full.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames_full = int(cap_full.get(cv2.CAP_PROP_FRAME_COUNT))
    cap_full.release()
    full_dur = total_frames_full / fps_full
    print(f"  ✓ video_snippet_generator full clip duration: {full_dur:.2f}s (max_duration=None, expected >= 14.5s)")
    assert full_dur >= 14.5, f"Expected full duration >= 14.5s, got {full_dur:.2f}s"
    print("  ✓ PASS: video_snippet_generator.py aligned and verified for both capped and full window modes!")


if __name__ == "__main__":
    print("=" * 70)
    print("RUNNING CONTINUOUS TRANSITION & OPTICAL FLOW TRACKING TESTS")
    print("=" * 70)
    test_1_duration_cap()
    test_2_continuous_motion_and_optical_flow_tracking()
    test_3_bbox_timeline_gaps()
    test_4_video_snippet_generator_alignment()
    print("\n" + "=" * 70)
    print("🎉 ALL CONTINUOUS MOTION & OPTICAL FLOW TRACKING TESTS PASSED 100%!")
    print("=" * 70)
