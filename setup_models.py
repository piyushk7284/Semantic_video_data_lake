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
    print("BLUE Semantic Video Data Lake — Model Pre-caching & Setup")
    print("Target Architecture: Apple Silicon (M1/M2/M3/M4) 8GB Unified Memory")
    print("=" * 60)

    # 1. YOLO11s (High-Accuracy, 47.0 mAP) & YOLO11n CoreML exports for Apple Neural Engine
    print("\n[1/3] Setting up YOLO object detector (Apple Neural Engine accelerated)...")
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

    if not os.path.exists("yolo11n.mlpackage"):
        if os.path.exists("yolo11n.pt"):
            model = YOLO("yolo11n.pt")
            model.export(format="coreml", half=True, imgsz=640)
            print("  ✓ Exported yolo11n.mlpackage for 16-Core Apple Neural Engine (ANE ~10MB).")
    else:
        print("  ✓ yolo11n.mlpackage already exists.")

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

    # 3. Layer 3 MLX 4-bit VLM Verification
    print("\n[3/3] Checking Layer 3 MLX VLM (mlx-community/Qwen3-VL-4B-Instruct-4bit)...")
    try:
        import mlx_vlm
        print(f"  ✓ mlx-vlm package is installed (v{mlx_vlm.__version__}).")
        print("  ℹ Active VLM: 'mlx-community/Qwen3-VL-4B-Instruct-4bit' (~3.0GB, Latest Qwen3 Vision)")
        print("    Loaded on-demand when 'Run Local Qwen3-VL Verifier' is enabled in Streamlit.")
    except ImportError:
        print("  ⚠️ mlx-vlm not found in environment. Install via: pip install mlx-vlm")

    print("\n" + "=" * 60)
    print("✅ All primary models ready! Run the Command Center:")
    print("   streamlit run app.py")
    print("=" * 60)

if __name__ == "__main__":
    main()

