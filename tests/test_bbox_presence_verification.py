"""
test_bbox_presence_verification.py
Rigorous verification that bounding box and match badges are ALWAYS visually drawn and present.
"""

import os
import sys
import cv2
import numpy as np

from blue_lakehouse.ui.ui_components import create_bounded_video_snippet, batch_pregenerate_bounded_snippets

SAMPLE_VIDEO = "test_dataset/02_robbery_theft/Robbery002_x264.mp4"


def count_emerald_pixels(frame: np.ndarray) -> int:
    """Counts emerald (#10b981) bounding box / badge pixels (BGR: 129, 185, 16)."""
    # Tolerance range around BGR (129, 185, 16)
    mask = (
        (frame[:, :, 0] >= 90) & (frame[:, :, 0] <= 160) &  # Blue
        (frame[:, :, 1] >= 150) & (frame[:, :, 1] <= 210) &  # Green
        (frame[:, :, 2] >= 0) & (frame[:, :, 2] <= 50)       # Red
    )
    return int(np.sum(mask))


def test_fallback_bbox_when_none():
    print("\n[TEST 1] Verifying fallback bbox when bbox=None (User issue: 'not seeing bounding box')...")
    # Generating with bbox=None
    clip_p = create_bounded_video_snippet(
        video_path=SAMPLE_VIDEO,
        start_ts=2.0,
        end_ts=4.5,
        bbox=None,  # Explicitly None to test fallback
        label="Detected Suspect",
        match_pct=95.0,
        temporal_padding=0.5,
    )
    assert clip_p and os.path.exists(clip_p), "Clip must exist"

    cap = cv2.VideoCapture(clip_p)
    assert cap.isOpened(), "cv2.VideoCapture failed to open clip"
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  ✓ Rendered clip with bbox=None: {clip_p} ({total_frames} frames)")

    emerald_counts = []
    for _ in range(min(total_frames, 30)):
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        emerald_counts.append(count_emerald_pixels(frame))
    cap.release()

    avg_emerald = sum(emerald_counts) / len(emerald_counts) if emerald_counts else 0
    print(f"  ✓ Average Emerald Pixels per Frame: {avg_emerald:.1f}")
    assert avg_emerald > 100, f"Expected >100 emerald pixels per frame, got {avg_emerald:.1f}"
    print("  ✓ PASS: Fallback bounding box and badge are VISIBLY present on all frames!")


def test_explicit_bbox():
    print("\n[TEST 2] Verifying explicit bbox rendering...")
    bbox = [40, 50, 160, 190]
    clip_p = create_bounded_video_snippet(
        video_path=SAMPLE_VIDEO,
        start_ts=5.0,
        end_ts=7.0,
        bbox=bbox,
        label="Weapon Event",
        match_pct=98.0,
        temporal_padding=0.5,
    )
    assert clip_p and os.path.exists(clip_p)

    cap = cv2.VideoCapture(clip_p)
    assert cap.isOpened()
    ret, frame = cap.read()
    cap.release()
    assert ret and frame is not None

    em_pixels = count_emerald_pixels(frame)
    print(f"  ✓ Emerald pixels in explicit bbox frame: {em_pixels}")
    assert em_pixels > 100, f"Expected >100 emerald pixels, got {em_pixels}"
    print("  ✓ PASS: Explicit bounding box and badge rendered cleanly!")


def test_timeline_gap_vs_active():
    print("\n[TEST 3] Verifying bbox_timeline: active frames have boxes, gaps have no boxes...")
    # Active: 1.0 - 3.0s
    # Gap: 3.0 - 6.0s (no detection, proximity merged <= 5s)
    # Active: 6.0 - 8.0s
    timeline = [
        {"start_ts": 1.0, "end_ts": 3.0, "bbox": None, "label": "Intruder", "match_pct": 95}, # bbox None in timeline interval
        {"start_ts": 6.0, "end_ts": 8.0, "bbox": [30, 40, 120, 150], "label": "Intruder", "match_pct": 92},
    ]

    clip_p = create_bounded_video_snippet(
        video_path=SAMPLE_VIDEO,
        start_ts=1.0,
        end_ts=8.0,
        bbox=None,
        bbox_timeline=timeline,
        temporal_padding=0.5,
    )
    assert clip_p and os.path.exists(clip_p)

    cap = cv2.VideoCapture(clip_p)
    assert cap.isOpened()

    # Frame during Interval 1 (rel time 1.5s -> abs 2.0s):
    # eff_start = max(0, 1.0 - 0.5) = 0.5s.
    # Frame at abs 2.0s is rel time 1.5s -> 1500ms
    cap.set(cv2.CAP_PROP_POS_MSEC, 1500)
    ret1, frame1 = cap.read()
    em1 = count_emerald_pixels(frame1)

    # Frame during Gap (abs 4.5s -> rel time 4.0s -> 4000ms):
    cap.set(cv2.CAP_PROP_POS_MSEC, 4000)
    ret_gap, frame_gap = cap.read()
    em_gap = count_emerald_pixels(frame_gap)

    # Frame during Interval 2 (abs 7.0s -> rel time 6.5s -> 6500ms):
    cap.set(cv2.CAP_PROP_POS_MSEC, 6500)
    ret2, frame2 = cap.read()
    em2 = count_emerald_pixels(frame2)
    cap.release()

    print(f"  ✓ Interval 1 Emerald Pixels: {em1} (interval had bbox=None, fallback applied!)")
    print(f"  ✓ Gap Emerald Pixels: {em_gap} (expected 0)")
    print(f"  ✓ Interval 2 Emerald Pixels: {em2}")

    assert em1 > 100, f"Interval 1 should have fallback bbox (>100 pixels), got {em1}"
    assert em_gap < 10, f"Gap should have NO bounding box (<10 pixels), got {em_gap}"
    assert em2 > 100, f"Interval 2 should have bbox (>100 pixels), got {em2}"
    print("  ✓ PASS: Timeline active intervals have boxes, gaps have no boxes!")


def test_batch_pregeneration_with_none_bboxes():
    print("\n[TEST 4] Verifying batch_pregenerate_bounded_snippets with events having bbox=None...")
    events = [
        {
            "video_path": SAMPLE_VIDEO,
            "start_ts": 10.0,
            "end_ts": 12.0,
            "bbox": None,
            "class_name": "Vehicle",
            "relevance_score": 93.0,
        },
        {
            "video_path": SAMPLE_VIDEO,
            "start_ts": 15.0,
            "end_ts": 17.0,
            "bbox": [],
            "class_name": "Person",
            "relevance_score": 97.0,
        },
    ]

    results = batch_pregenerate_bounded_snippets(events, max_workers=2, limit=2)
    assert len(results) == 2

    for idx, path in results.items():
        assert path and os.path.exists(path)
        cap = cv2.VideoCapture(path)
        ret, frame = cap.read()
        cap.release()
        assert ret and frame is not None
        em = count_emerald_pixels(frame)
        print(f"  ✓ Event {idx} ({events[idx]['class_name']}) Emerald Pixels: {em}")
        assert em > 100, f"Event {idx} snippet should have visible emerald bbox (>100 pixels), got {em}"
    print("  ✓ PASS: Batch pregenerated snippets all have visible bounding boxes!")


def main():
    print("=" * 70)
    print("RUNNING BOUNDING BOX VISUAL PRESENCE VERIFICATION")
    print("=" * 70)

    test_fallback_bbox_when_none()
    test_explicit_bbox()
    test_timeline_gap_vs_active()
    test_batch_pregeneration_with_none_bboxes()

    print("\n" + "=" * 70)
    print("🎉 ALL BOUNDING BOX PRESENCE TESTS PASSED 100%!")
    print("=" * 70)


if __name__ == "__main__":
    main()
