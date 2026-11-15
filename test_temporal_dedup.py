#!/usr/bin/env python3
"""
Comprehensive verification for temporal deduplication and window merging in data_lake.py:
1. Subset window merging
2. Overlapping window merging
3. Proximity gap (<= 5.0s) merging
4. Distant gap (> 5.0s) separation
5. Multi-video isolation
6. bbox_timeline structure and gap preservation
"""

from data_lake import merge_and_deduplicate_temporal_windows

def test_subset_merging():
    print("[+] Test 1: Subset Window Merging")
    events = [
        {"video_path": "v1.mp4", "start_ts": 10.0, "end_ts": 20.0, "duration_sec": 10.0, "relevance_score": 80.0, "bbox": [1, 1, 10, 10], "class_name": "person"},
        {"video_path": "v1.mp4", "start_ts": 12.0, "end_ts": 18.0, "duration_sec": 6.0, "relevance_score": 92.0, "bbox": [2, 2, 12, 12], "class_name": "person"},
    ]
    merged = merge_and_deduplicate_temporal_windows(events, max_gap_sec=5.0)
    assert len(merged) == 1, f"Expected 1 merged event, got {len(merged)}"
    m = merged[0]
    assert m["start_ts"] == 10.0, f"Expected start_ts=10.0, got {m['start_ts']}"
    assert m["end_ts"] == 20.0, f"Expected end_ts=20.0, got {m['end_ts']}"
    assert m["duration_sec"] == 10.0, f"Expected duration_sec=10.0, got {m['duration_sec']}"
    assert m["relevance_score"] == 92.0, f"Expected relevance_score=92.0, got {m['relevance_score']}"
    assert len(m["bbox_timeline"]) == 2, f"Expected 2 timeline intervals, got {len(m['bbox_timeline'])}"
    print("    PASSED: Subset window merged cleanly into container window.")


def test_overlap_merging():
    print("[+] Test 2: Overlapping Window Merging")
    events = [
        {"video_path": "v1.mp4", "start_ts": 10.0, "end_ts": 20.0, "duration_sec": 10.0, "relevance_score": 85.0, "bbox": [1, 1, 10, 10], "class_name": "person"},
        {"video_path": "v1.mp4", "start_ts": 16.0, "end_ts": 26.0, "duration_sec": 10.0, "relevance_score": 89.0, "bbox": [3, 3, 15, 15], "class_name": "person"},
    ]
    merged = merge_and_deduplicate_temporal_windows(events, max_gap_sec=5.0)
    assert len(merged) == 1, f"Expected 1 merged event, got {len(merged)}"
    m = merged[0]
    assert m["start_ts"] == 10.0
    assert m["end_ts"] == 26.0
    assert m["duration_sec"] == 16.0
    assert m["relevance_score"] == 89.0
    print("    PASSED: Overlapping windows merged into [10.0, 26.0].")


def test_proximity_gap_merging_and_timeline():
    print("[+] Test 3: Proximity Gap (<= 5.0s) Merging and bbox_timeline Gap Behavior")
    events = [
        {"video_path": "v1.mp4", "start_ts": 5.0, "end_ts": 10.0, "duration_sec": 5.0, "relevance_score": 75.0, "bbox": [10, 10, 50, 50], "class_name": "person"},
        {"video_path": "v1.mp4", "start_ts": 14.0, "end_ts": 20.0, "duration_sec": 6.0, "relevance_score": 90.0, "bbox": [20, 20, 60, 60], "class_name": "person"},
    ]
    # Gap between 10.0s and 14.0s is 4.0s <= 5.0s -> should merge!
    merged = merge_and_deduplicate_temporal_windows(events, max_gap_sec=5.0)
    assert len(merged) == 1, f"Expected 1 merged event for gap <= 5.0s, got {len(merged)}"
    m = merged[0]
    assert m["start_ts"] == 5.0
    assert m["end_ts"] == 20.0
    assert m["duration_sec"] == 15.0
    assert m["relevance_score"] == 90.0

    # Check bbox_timeline: must contain the 2 active intervals, NOT the gap (10.0 to 14.0)
    tl = m["bbox_timeline"]
    assert len(tl) == 2, f"Expected exactly 2 detection intervals in bbox_timeline, got {len(tl)}"
    assert tl[0]["start_ts"] == 5.0 and tl[0]["end_ts"] == 10.0 and tl[0]["bbox"] == [10, 10, 50, 50]
    assert tl[1]["start_ts"] == 14.0 and tl[1]["end_ts"] == 20.0 and tl[1]["bbox"] == [20, 20, 60, 60]
    print(f"    Timeline intervals: {tl}")
    print("    PASSED: Windows with gap <= 5.0s merged into single window with explicit bbox_timeline intervals.")


def test_distant_gap_separation():
    print("[+] Test 4: Distant Gap (> 5.0s) Separation")
    events = [
        {"video_path": "v1.mp4", "start_ts": 5.0, "end_ts": 10.0, "duration_sec": 5.0, "relevance_score": 75.0, "bbox": [10, 10, 50, 50], "class_name": "person"},
        {"video_path": "v1.mp4", "start_ts": 16.0, "end_ts": 22.0, "duration_sec": 6.0, "relevance_score": 90.0, "bbox": [20, 20, 60, 60], "class_name": "person"},
    ]
    # Gap between 10.0s and 16.0s is 6.0s > 5.0s -> must NOT merge!
    merged = merge_and_deduplicate_temporal_windows(events, max_gap_sec=5.0)
    assert len(merged) == 2, f"Expected 2 separate events for gap > 5.0s, got {len(merged)}"
    assert merged[0]["relevance_score"] == 90.0 and merged[0]["start_ts"] == 16.0
    assert merged[1]["relevance_score"] == 75.0 and merged[1]["start_ts"] == 5.0
    print("    PASSED: Windows with gap > 5.0s remain distinct separate events.")


def test_multi_video_isolation():
    print("[+] Test 5: Multi-Video Isolation")
    events = [
        {"video_path": "cam1.mp4", "start_ts": 10.0, "end_ts": 20.0, "duration_sec": 10.0, "relevance_score": 95.0, "bbox": [1, 1, 5, 5], "class_name": "car"},
        {"video_path": "cam1.mp4", "start_ts": 12.0, "end_ts": 18.0, "duration_sec": 6.0, "relevance_score": 80.0, "bbox": [2, 2, 6, 6], "class_name": "car"},
        {"video_path": "cam2.mp4", "start_ts": 11.0, "end_ts": 19.0, "duration_sec": 8.0, "relevance_score": 88.0, "bbox": [3, 3, 7, 7], "class_name": "car"},
        {"video_path": "cam2.mp4", "start_ts": 22.0, "end_ts": 25.0, "duration_sec": 3.0, "relevance_score": 82.0, "bbox": [4, 4, 8, 8], "class_name": "car"},
    ]
    merged = merge_and_deduplicate_temporal_windows(events, max_gap_sec=5.0)
    assert len(merged) == 2, f"Expected 2 events (1 per video), got {len(merged)}"
    v1_ev = [m for m in merged if m["video_path"] == "cam1.mp4"][0]
    v2_ev = [m for m in merged if m["video_path"] == "cam2.mp4"][0]
    assert v1_ev["start_ts"] == 10.0 and v1_ev["end_ts"] == 20.0 and v1_ev["relevance_score"] == 95.0
    assert v2_ev["start_ts"] == 11.0 and v2_ev["end_ts"] == 25.0 and v2_ev["relevance_score"] == 88.0
    print("    PASSED: Multi-video events processed and merged per video.")


if __name__ == "__main__":
    test_subset_merging()
    test_overlap_merging()
    test_proximity_gap_merging_and_timeline()
    test_distant_gap_separation()
    test_multi_video_isolation()
    print("\n" + "=" * 65)
    print("🎉 ALL TEMPORAL MERGING & DEDUPLICATION TESTS PASSED (100%)")
    print("=" * 65)
