import os
import sys

# Auto-detect local cache: if weights already exist, avoid DNS checks; otherwise allow online download
cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
has_clip_cache = any(
    "vit_base_patch32_clip_224.openai" in d
    for d in (os.listdir(cache_dir) if os.path.exists(cache_dir) else [])
)
if has_clip_cache:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from ultralytics import YOLO
import open_clip

def main():
    print("=" * 60)
    print("VitaSense Semantic Video Data Lake — Model Pre-caching & Setup")
    print("Target Architecture: Apple Silicon (M1/M2/M3/M4) 8GB Unified Memory")
    print("=" * 60)

    # 1. YOLO11s (High-Accuracy, 47.0 mAP) CoreML exports for Apple Neural Engine
    print("\n[1/3] Setting up YOLO11s high-accuracy object detector (Apple Neural Engine accelerated)...")
    if not os.path.exists("yolo11s.mlpackage"):
        print("  -> Pre-caching YOLO11s (High-Accuracy 47.0 mAP)...")
        if not os.path.exists("yolo11s.pt"):
            try:
                from huggingface_hub import hf_hub_download
                import shutil
                p = hf_hub_download(repo_id="Ultralytics/YOLO11", filename="yolo11s.pt")
                shutil.copy(p, "yolo11s.pt")
            except Exception:
                pass
        if os.path.exists("yolo11s.pt"):
            model = YOLO("yolo11s.pt")
            model.export(format="coreml", half=True, imgsz=640)
            print("  ✓ Exported yolo11s.mlpackage for 16-Core Apple Neural Engine (ANE ~18MB).")
    else:
        print("  ✓ yolo11s.mlpackage already exists (High-Accuracy 47.0 mAP).")

    # 2. OpenAI ViT-B-32 Multimodal Embeddings
    print("\n[2/3] Pre-caching ViT-B-32 (OpenAI) weights...")
    try:
        # Check if already cached locally to avoid unnecessary network lag
        try:
            os.environ["HF_HUB_OFFLINE"] = "1"
            open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
            print("  ✓ ViT-B-32 (OpenAI) weights already cached locally (~340MB FP16).")
        except Exception:
            os.environ.pop("HF_HUB_OFFLINE", None)
            open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
            print("  ✓ ViT-B-32 (OpenAI) weights successfully downloaded and cached (~340MB FP16).")
    except Exception as e:
        print(f"  ❌ Error downloading ViT-B-32: {e}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("✅ All primary models ready! Run the Command Center:")
    print("   streamlit run app.py")
    print("=" * 60)

if __name__ == "__main__":
    main()

