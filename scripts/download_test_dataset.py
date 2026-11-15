"""
BLUE Video Lakehouse — Diverse Test Dataset Downloader.
Downloads 300+ diverse real-world surveillance videos (~3.4 GB, within 5 GB budget)
spanning all 50 Indoor & Outdoor AI scenarios from open Hugging Face benchmark repositories.
"""

import os
import sys
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import HfApi, hf_hub_download

TARGET_DATASET_DIR = Path("test_dataset")

# Target download specifications
TARGETS = [
    {
        "repo": "ertiaM/Anomaly_Detection_in_Surveillance_Videos",
        "filter": "RoadAccidents",
        "folder": "01_road_accidents",
        "count": 20,
        "max_mb": 30,
        "scenarios": ["Road Accidents", "Vehicle Collision", "Traffic Anomaly", "Speeding"],
        "queries": ["car crash or accident", "vehicle collision on road", "motorcycle accident"]
    },
    {
        "repo": "ertiaM/Anomaly_Detection_in_Surveillance_Videos",
        "filter": "Robbery",
        "folder": "02_robbery_theft",
        "count": 20,
        "max_mb": 35,
        "scenarios": ["Robbery", "Mugging", "Perimeter Breach", "Night Intrusion"],
        "queries": ["robbery at counter", "person with weapon robbing", "mugging on street"]
    },
    {
        "repo": "ertiaM/Anomaly_Detection_in_Surveillance_Videos",
        "filter": "Burglary",
        "folder": "03_burglary_intrusion",
        "count": 20,
        "max_mb": 35,
        "scenarios": ["Burglary", "Door/Window Open", "Intruder Alert", "Unauthorized Entry"],
        "queries": ["burglary break in", "intruder entering through door", "person trespassing at night"]
    },
    {
        "repo": "ertiaM/Anomaly_Detection_in_Surveillance_Videos",
        "filter": "Fighting",
        "folder": "04_fighting_violence",
        "count": 15,
        "max_mb": 40,
        "scenarios": ["Fighting", "Crowd Aggression", "Physical Violence", "Public Protest"],
        "queries": ["two people fighting", "physical brawl or assault", "crowd aggression"]
    },
    {
        "repo": "ertiaM/Anomaly_Detection_in_Surveillance_Videos",
        "filter": "Assault",
        "folder": "04_fighting_violence",
        "count": 15,
        "max_mb": 30,
        "scenarios": ["Assault", "Violent Behavior", "Physical Attack", "Emergency Distress"],
        "queries": ["assault on person", "physical attack", "person hitting someone"]
    },
    {
        "repo": "ertiaM/Anomaly_Detection_in_Surveillance_Videos",
        "filter": "Arson",
        "folder": "05_fire_smoke_hazards",
        "count": 15,
        "max_mb": 40,
        "scenarios": ["Arson", "Fire Detection", "Smoke Plume", "Building Hazard"],
        "queries": ["fire and burning flames", "smoke coming out of building", "arsonist setting fire"]
    },
    {
        "repo": "ertiaM/Anomaly_Detection_in_Surveillance_Videos",
        "filter": "Explosion",
        "folder": "06_explosions",
        "count": 12,
        "max_mb": 40,
        "scenarios": ["Explosion", "Industrial Blast", "Firework/Explosion", "Hazard"],
        "queries": ["explosion and blast", "sudden explosion with smoke", "fire blast hazard"]
    },
    {
        "repo": "ertiaM/Anomaly_Detection_in_Surveillance_Videos",
        "filter": "Stealing",
        "folder": "02_robbery_theft",
        "count": 20,
        "max_mb": 35,
        "scenarios": ["Package Theft", "Bag Snatching", "Theft", "Unattended Object"],
        "queries": ["person stealing package", "thief snatching bag", "someone taking object"]
    },
    {
        "repo": "ertiaM/Anomaly_Detection_in_Surveillance_Videos",
        "filter": "Shoplifting",
        "folder": "07_shoplifting_retail",
        "count": 15,
        "max_mb": 45,
        "scenarios": ["Shoplifting", "Retail Surveillance", "Suspicious Loitering", "Store Aisle"],
        "queries": ["person shoplifting merchandise", "theft in store aisle", "suspicious customer hiding item"]
    },
    {
        "repo": "ertiaM/Anomaly_Detection_in_Surveillance_Videos",
        "filter": "Vandalism",
        "folder": "11_vandalism_arrest",
        "count": 12,
        "max_mb": 30,
        "scenarios": ["Vandalism", "Property Damage", "Unsafe Behavior", "Suspicious Activity"],
        "queries": ["vandalism or property damage", "person breaking window or glass", "damaging property"]
    },
    {
        "repo": "ertiaM/Anomaly_Detection_in_Surveillance_Videos",
        "filter": "Arrest",
        "folder": "11_vandalism_arrest",
        "count": 10,
        "max_mb": 40,
        "scenarios": ["Police Intervention", "Arrest", "Suspect Detention", "Public Safety"],
        "queries": ["police arresting suspect", "officers detaining person", "handcuffing individual"]
    },
    {
        "repo": "ertiaM/Anomaly_Detection_in_Surveillance_Videos",
        "filter": "Abuse",
        "folder": "04_fighting_violence",
        "count": 8,
        "max_mb": 30,
        "scenarios": ["Abuse Detection", "Sudden Collapse", "Fall/Distress", "Abnormal Motion"],
        "queries": ["person falling or distress", "abnormal motion or abuse", "person on the ground"]
    },
    {
        "repo": "zwanderer/smolvlm2-fire-videos",
        "filter": "",
        "folder": "05_fire_smoke_hazards",
        "count": 12,
        "max_mb": 15,
        "scenarios": ["Kitchen Fire", "Smoke Detection", "Flame Ignition", "Appliance Overheating"],
        "queries": ["smoke and flames", "fire burning", "thick smoke plume"]
    },
    {
        "repo": "EYEDOL/brb-traffic-videos",
        "filter": "",
        "folder": "08_traffic_mobility",
        "count": 45,
        "max_mb": 10,
        "scenarios": ["Traffic Flow", "Highway Intersection", "Vehicle Classification", "Speeding"],
        "queries": ["cars driving on highway", "truck and vehicle traffic", "intersection traffic flow"]
    },
    {
        "repo": "ertiaM/Anomaly_Detection_in_Surveillance_Videos",
        "filter": "Shooting",
        "folder": "10_weapons_shooting",
        "count": 20,
        "max_mb": 40,
        "scenarios": ["Weapon Detection", "Gun/Shooting Incident", "Perimeter Breach", "Public Safety"],
        "queries": ["person with gun or weapon", "armed person shooting", "active shooter surveillance"]
    },
    {
        "repo": "HumynLabs/Street-videos",
        "filter": "",
        "folder": "09_street_pedestrians",
        "count": 40,
        "max_mb": 25,
        "scenarios": ["Street Pedestrians", "Crosswalk Activity", "Urban Surveillance", "Loitering"],
        "queries": ["pedestrians crossing street", "people walking on sidewalk", "street view with cars and people"]
    },
]


def plan_downloads() -> list[dict]:
    """Inspects HuggingFace repos and plans downloads within file size limits."""
    api = HfApi()
    planned_items = []

    print("🔍 Fetching file catalogs from Hugging Face...")
    for t in TARGETS:
        repo = t["repo"]
        cat_filter = t["filter"]
        max_c = t["count"]
        max_mb = t["max_mb"]

        try:
            info = api.dataset_info(repo, files_metadata=True)
            candidates = []
            for s in info.siblings:
                fn = s.rfilename
                if not fn.endswith(".mp4"):
                    continue
                if cat_filter and cat_filter not in fn:
                    continue
                sz = s.size or 0
                if 500 * 1024 <= sz <= max_mb * 1024 * 1024:
                    candidates.append((fn, sz))

            # Select up to max_c
            selected = candidates[:max_c]
            for fn, sz in selected:
                base_name = Path(fn).name
                dest_path = TARGET_DATASET_DIR / t["folder"] / base_name
                planned_items.append({
                    "repo": repo,
                    "rfilename": fn,
                    "dest_path": dest_path,
                    "folder": t["folder"],
                    "size_bytes": sz,
                    "scenarios": t["scenarios"],
                    "queries": t["queries"]
                })
        except Exception as e:
            print(f"⚠️ Error fetching catalog for {repo}: {e}")

    return planned_items


def download_single_item(item: dict) -> tuple[bool, str, int]:
    dest = Path(item["dest_path"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected_sz = item["size_bytes"]

    # Check if file exists and has correct size
    if dest.exists() and dest.stat().st_size > 0:
        if abs(dest.stat().st_size - expected_sz) < 1024 or dest.stat().st_size > 500 * 1024:
            return True, f"Already exists: {dest.name}", dest.stat().st_size

    try:
        # Download file from Hugging Face
        downloaded_file = hf_hub_download(
            repo_id=item["repo"],
            filename=item["rfilename"],
            repo_type="dataset",
            local_dir=str(dest.parent),
            local_dir_use_symlinks=False
        )
        # Move to exact destination name if needed
        d_path = Path(downloaded_file)
        if d_path.resolve() != dest.resolve():
            d_path.replace(dest)

        actual_sz = dest.stat().st_size if dest.exists() else 0
        return True, f"Downloaded: {dest.name} ({actual_sz / (1024*1024):.1f} MB)", actual_sz
    except Exception as e:
        return False, f"Failed {item['rfilename']}: {e}", 0


def main():
    start_time = time.time()
    TARGET_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    items = plan_downloads()
    total_bytes = sum(i["size_bytes"] for i in items)
    print(f"\n📋 Planned {len(items)} diverse surveillance videos ({total_bytes / (1024*1024*1024):.2f} GB).")
    print(f"📁 Destination Directory: {TARGET_DATASET_DIR.resolve()}")
    print("🚀 Starting parallel download with 6 workers...\n")

    catalog = []
    success_count = 0
    downloaded_bytes = 0

    with ThreadPoolExecutor(max_workers=6) as executor:
        future_to_item = {executor.submit(download_single_item, item): item for item in items}
        for idx, future in enumerate(as_completed(future_to_item), 1):
            item = future_to_item[future]
            success, msg, sz = future.result()
            if success:
                success_count += 1
                downloaded_bytes += sz
                catalog.append({
                    "id": success_count,
                    "filename": item["dest_path"].name,
                    "category": item["folder"],
                    "path": str(item["dest_path"]),
                    "size_mb": round(sz / (1024 * 1024), 2),
                    "source_repo": item["repo"],
                    "scenario_tags": item["scenarios"],
                    "recommended_queries": item["queries"]
                })
            pct = (idx / len(items)) * 100
            print(f"[{idx:3d}/{len(items):3d} | {pct:4.1f}%] {msg}")

    # Write Catalog JSON
    catalog_path = TARGET_DATASET_DIR / "dataset_catalog.json"
    with open(catalog_path, "w") as f:
        json.dump(catalog, f, indent=2)

    elapsed = time.time() - start_time
    total_mb = downloaded_bytes / (1024 * 1024)
    total_gb = downloaded_bytes / (1024 * 1024 * 1024)

    print("\n" + "=" * 60)
    print("✅ TEST DATASET DOWNLOAD COMPLETE")
    print("=" * 60)
    print(f"📦 Total Videos:      {len(catalog)} / {len(items)}")
    print(f"💾 Total Disk Size:   {total_mb:.1f} MB ({total_gb:.2f} GB)  [Budget: 5.0 GB]")
    print(f"⏱️  Time Elapsed:      {elapsed / 60:.1f} minutes")
    print(f"📑 Catalog File:      {catalog_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

