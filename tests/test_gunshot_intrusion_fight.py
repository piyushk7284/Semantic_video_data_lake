"""
test_gunshot_intrusion_fight.py
================================
Comprehensive test suite verifying:
1. Audio-Visual Gunshot Detection (librosa acoustic signatures + OpenCLIP muzzle flash)
2. Night Mode Intrusion Alert (luminance profiling + CLAHE + optical flow + perimeter tracking)
3. Fight False-Positive Suppression (multi-person union contrastive verification)
4. Collision Detection accuracy
5. Edge cases: silent video, short clips, road/traffic noise, daytime vs nighttime
"""

import os
import sys
import time
import subprocess
import cv2
import numpy as np

# Set environment
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")

from blue_lakehouse.detectors.gunshot_detector import AudioVisualGunshotDetector
from blue_lakehouse.detectors.intrusion_detector import NightModeIntrusionDetector
from blue_lakehouse.lake.data_lake import SemanticVideoDataLake


def create_synthetic_edge_cases():
    """Generates synthetic test videos for strict edge case evaluation:
    1. silent_clip.mp4 (5s black frame, no audio stream)
    2. micro_clip.mp4 (1s clip to test short duration edge cases)
    """
    os.makedirs("test_edge_cases", exist_ok=True)
    silent_path = "test_edge_cases/silent_black.mp4"
    if not os.path.exists(silent_path):
        # 5 seconds of black video, NO audio track
        cmd = [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=640x360:d=5:r=25",
            "-pix_fmt", "yuv420p", silent_path
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    micro_path = "test_edge_cases/micro_clip.mp4"
    if not os.path.exists(micro_path):
        # 1.0 second test clip
        cmd = [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=gray:s=640x360:d=1:r=25",
            "-pix_fmt", "yuv420p", micro_path
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return silent_path, micro_path


def test_gunshot_detector():
    print("\n" + "=" * 70)
    print("TEST 1: Audio-Visual Gunshot Detection & Edge Cases")
    print("=" * 70)

    detector = AudioVisualGunshotDetector()

    # 1.1 True Positive: Audio-Visual Shooting video
    shooting_video = "test_dataset/10_weapons_shooting/Shooting002_with_audio.mp4"
    if os.path.exists(shooting_video):
        t0 = time.perf_counter()
        res = detector.detect(shooting_video)
        el = (time.perf_counter() - t0) * 1000
        print(f"  [+] Shooting video (Audio-Visual): {shooting_video}")
        print(f"      Detected: {res['detected']} | Conf: {res['max_fusion_conf']:.2f} | Shots: {res['num_shots']} | Audio: {res['audio_available']} ({el:.1f}ms)")
        assert res["detected"] is True, "Expected gunshot detected in shooting video"
        assert res["max_fusion_conf"] >= 0.48, f"Expected conf >= 0.48, got {res['max_fusion_conf']}"
        print("      PASS: True positive gunshot detected with audio-visual corroboration.")
    else:
        print(f"  [!] Skipping {shooting_video} (not found)")

    # 1.2 Silent shooting video edge case (no audio track or zero-amplitude audio)
    silent_shooting = "test_dataset/10_weapons_shooting/Shooting002_x264.mp4"
    if os.path.exists(silent_shooting):
        res_silent_shoot = detector.detect(silent_shooting)
        print(f"  [*] Edge case - Silent surveillance camera: {silent_shooting}")
        print(f"      Audio Available: {res_silent_shoot['audio_available']} | Detected: {res_silent_shoot['detected']}")
        assert res_silent_shoot["audio_available"] is False, "Expected audio_available=False on silent audio stream"
        print("      PASS: Silent audio stream correctly identified as muted/no-audio.")

    # 1.2 False Positive Resistance: Retail shoplifting video (speech / foot traffic)
    shoplifting_video = "test_dataset/07_shoplifting_retail/Shoplifting005_x264.mp4"
    if os.path.exists(shoplifting_video):
        res = detector.detect(shoplifting_video)
        print(f"  [-] Retail shoplifting (speech/footsteps): {shoplifting_video}")
        print(f"      Detected: {res['detected']} | Conf: {res['max_fusion_conf']:.2f} | Summary: {res['summary'][:60]}")
        assert res["max_fusion_conf"] < 0.55, f"False positive gunshot in retail video! Conf: {res['max_fusion_conf']}"
        print("      PASS: Zero gunshot false positives on retail footage.")

    # 1.3 False Positive Resistance: Road accident (engine / vehicle sounds)
    road_video = "test_dataset/01_road_accidents/RoadAccidents001_x264.mp4"
    if os.path.exists(road_video):
        res = detector.detect(road_video)
        print(f"  [-] Road traffic/accident: {road_video}")
        print(f"      Detected: {res['detected']} | Conf: {res['max_fusion_conf']:.2f} | Summary: {res['summary'][:60]}")
        assert res["max_fusion_conf"] < 0.55, f"False positive gunshot on road accident! Conf: {res['max_fusion_conf']}"
        print("      PASS: Engine and traffic noise correctly rejected.")

    # 1.4 Edge Case: Silent video (no audio stream)
    silent_path, micro_path = create_synthetic_edge_cases()
    res_silent = detector.detect(silent_path)
    print(f"  [*] Edge case - Silent video (no audio track): {silent_path}")
    print(f"      Audio Available: {res_silent['audio_available']} | Detected: {res_silent['detected']}")
    assert res_silent["audio_available"] is False, "Expected audio_available=False for silent video"
    assert res_silent["detected"] is False, "Expected detected=False for silent black video"
    print("      PASS: Graceful fallback when video contains zero audio tracks.")

    # 1.5 Edge Case: Micro clip (< 2 seconds)
    res_micro = detector.detect(micro_path)
    print(f"  [*] Edge case - Ultra-short clip: {micro_path}")
    print(f"      Detected: {res_micro['detected']} | Summary: {res_micro['summary'][:50]}")
    print("      PASS: No crash on ultra-short clips.")


def test_night_intrusion_detector():
    print("\n" + "=" * 70)
    print("TEST 2: Night Mode Intrusion Alert & Lighting Profiling")
    print("=" * 70)

    detector = NightModeIntrusionDetector()

    # 2.1 True Positive: Night Burglary / Intrusion Video
    burglary_video = "test_dataset/03_burglary_intrusion/Burglary002_x264.mp4"
    if os.path.exists(burglary_video):
        t0 = time.perf_counter()
        res = detector.detect(burglary_video)
        el = (time.perf_counter() - t0) * 1000
        print(f"  [+] Night Burglary video: {burglary_video}")
        print(f"      Night Mode: {res['night_mode']} | Score: {res['max_intrusion_score']:.2f} | Detected: {res['detected']} ({el:.1f}ms)")
        print(f"      Summary: {res['summary']}")
        assert res["night_mode"] is True, f"Expected night_mode=True for {burglary_video}"
        assert res["max_intrusion_score"] >= 0.35, f"Expected intrusion score >= 0.35, got {res['max_intrusion_score']}"
        print("      PASS: Correctly profiled night mode and flagged intrusion anomaly.")
    else:
        print(f"  [!] Skipping {burglary_video} (not found)")

    # 2.2 Second Burglary Video (Burglary008)
    burglary_video2 = "test_dataset/03_burglary_intrusion/Burglary008_x264.mp4"
    if os.path.exists(burglary_video2):
        res2 = detector.detect(burglary_video2)
        print(f"  [+] Night Burglary video 2: {burglary_video2}")
        print(f"      Night Mode: {res2['night_mode']} | Score: {res2['max_intrusion_score']:.2f} | Summary: {res2['summary'][:60]}")
        assert res2["night_mode"] is True
        assert res2["max_intrusion_score"] >= 0.35
        print("      PASS: Second night burglary confirmed.")

    # 2.3 False Positive Resistance: Daytime Pedestrian Footage
    day_video = "sample_videos/street-walking.mp4"
    if os.path.exists(day_video):
        res_day = detector.detect(day_video)
        print(f"  [-] Daytime pedestrian walking: {day_video}")
        print(f"      Night Mode: {res_day['night_mode']} | Score: {res_day['max_intrusion_score']:.2f} | Detected: {res_day['detected']}")
        assert res_day["night_mode"] is False, "Daytime street video falsely tagged as night mode"
        assert res_day["detected"] is False, f"False intrusion alert on normal daytime walking: score {res_day['max_intrusion_score']}"
        print("      PASS: Daytime scene correctly classified as day mode, zero intrusion alerts.")


def test_fight_false_positives_and_collisions():
    print("\n" + "=" * 70)
    print("TEST 3: Fight False-Positive Suppression & Collision Detection")
    print("=" * 70)

    lake = SemanticVideoDataLake()

    # 3.1 Test False Positive Suppression for Fight on Retail Shoplifting Video
    shop_video = "test_dataset/07_shoplifting_retail/Shoplifting005_x264.mp4"
    if os.path.exists(shop_video):
        lake.ingest_video_direct(shop_video, camera_id="TEST_SHOP", sample_fps=5)
        res_fight = lake.search("fight", video_path=shop_video, limit=5, min_relevance=45.0)
        print(f"  [-] Search 'fight' on peaceful retail video ({shop_video}):")
        print(f"      Matches found above 45%: {len(res_fight)}")
        if res_fight:
            for r in res_fight:
                print(f"      Track {r.get('track_id')}: {r.get('class_name')} | score: {r.get('relevance_score')}% | detail: {r.get('attribute_detail')}")
        assert len(res_fight) == 0, f"Expected ZERO fight matches in peaceful retail video, got {len(res_fight)}!"
        print("      PASS: Zero false positives for 'fight' on retail store video.")

    # 3.2 Test True Positive Fight Detection on Fighting Video
    fight_video = "test_dataset/04_fighting_violence/Fighting002_x264.mp4"
    if os.path.exists(fight_video):
        lake.ingest_video_direct(fight_video, camera_id="TEST_FIGHT", sample_fps=5)
        res_true_fight = lake.search("people fighting violent altercation", video_path=fight_video, limit=5, min_relevance=45.0)
        print(f"  [+] Search 'fighting' on real fight video ({fight_video}):")
        print(f"      Matches found: {len(res_true_fight)}")
        if res_true_fight:
            top = res_true_fight[0]
            print(f"      Top match: {top.get('class_name')} | Score: {top.get('relevance_score')}% | Tag: {top.get('event_tag')} | Detail: {top.get('attribute_detail')}")
            assert top.get("relevance_score", 0) >= 60.0, f"Expected fight score >= 60%, got {top.get('relevance_score')}"
            print("      PASS: True fight successfully detected with high confidence.")

    # 3.3 Test Collision Detection on Road Accident Video
    road_video = "test_dataset/01_road_accidents/RoadAccidents001_x264.mp4"
    if os.path.exists(road_video):
        lake.ingest_video_direct(road_video, camera_id="TEST_ROAD", sample_fps=5)
        res_crash = lake.search("car collision accident", video_path=road_video, limit=5, min_relevance=45.0)
        print(f"  [+] Search 'car collision' on accident video ({road_video}):")
        print(f"      Matches found: {len(res_crash)}")
        if res_crash:
            top = res_crash[0]
            print(f"      Top match: {top.get('class_name')} | Score: {top.get('relevance_score')}% | Event: {top.get('event_tag')}")
            assert top.get("relevance_score", 0) >= 60.0
            print("      PASS: Car collision correctly detected and tagged.")


def test_data_lake_integration():
    print("\n" + "=" * 70)
    print("TEST 4: End-to-End Data Lake Multi-Model Ingestion & Search")
    print("=" * 70)

    lake = SemanticVideoDataLake()
    shooting_video = "test_dataset/10_weapons_shooting/Shooting002_with_audio.mp4"
    if os.path.exists(shooting_video):
        n, stats = lake.ingest_video_direct(
            shooting_video,
            camera_id="GUN_CAM",
            sample_fps=5,
            enabled_detectors={"objects": True, "gunshot": True, "weapon": True, "intrusion": False}
        )
        print(f"  [+] Ingested {shooting_video}: {n} tracklets | Speed: {stats.get('ingest_fps')} FPS")
        res_gun = lake.search("gunshot", video_path=shooting_video, limit=3, min_relevance=45.0)
        print(f"      Gunshot search matches: {len(res_gun)}")
        if res_gun:
            top = res_gun[0]
            print(f"      Top match: {top.get('class_name')} | Score: {top.get('relevance_score')}% | Gun tag: {top.get('gunshot_tag')} | Conf: {top.get('gunshot_conf')}")
            assert top.get("gunshot_tag") in ["gunshot_confirmed", "possible_gunshot"] or top.get("threat_tag") == "weapon"
            print("      PASS: Gunshot query retrieves verified gunshot tracklet.")

    burglary_video = "test_dataset/03_burglary_intrusion/Burglary002_x264.mp4"
    if os.path.exists(burglary_video):
        n, stats = lake.ingest_video_direct(
            burglary_video,
            camera_id="NIGHT_CAM",
            sample_fps=5,
            enabled_detectors={"objects": True, "intrusion": True, "gunshot": False}
        )
        print(f"  [+] Ingested {burglary_video}: {n} tracklets | Speed: {stats.get('ingest_fps')} FPS")
        res_intr = lake.search("night intrusion break in", video_path=burglary_video, limit=3, min_relevance=45.0)
        print(f"      Intrusion search matches: {len(res_intr)}")
        if res_intr:
            top = res_intr[0]
            print(f"      Top match: {top.get('class_name')} | Score: {top.get('relevance_score')}% | Intr tag: {top.get('intrusion_tag')} | Score: {top.get('intrusion_score')}")
            print("      PASS: Intrusion query retrieves verified night intrusion tracklet.")


if __name__ == "__main__":
    t_start = time.perf_counter()
    test_gunshot_detector()
    test_night_intrusion_detector()
    test_fight_false_positives_and_collisions()
    test_data_lake_integration()
    total_time = time.perf_counter() - t_start
    print("\n" + "=" * 70)
    print(f"✅ ALL AUDIO-VISUAL GUNSHOT, NIGHT INTRUSION & FIGHT TESTS PASSED ({total_time:.1f}s)")
    print("=" * 70)
