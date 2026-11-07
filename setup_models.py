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

    # 1. YOLO11n CoreML INT8 export for Apple Neural Engine
    print("\n[1/3] Setting up YOLO11n object detector...")
    if not os.path.exists("yolo11n.mlpackage"):
        print("  -> Downloading yolo11n.pt and compiling to CoreML INT8 (.mlpackage)...")
        model = YOLO("yolo11n.pt")
        model.export(format="coreml", int8=True, imgsz=640)
        print("  ✓ Exported yolo11n.mlpackage for 16-Core Apple Neural Engine (ANE ~65MB).")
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
    print("\n[3/3] Checking Layer 3 MLX VLM (mlx-community/Qwen2.5-VL-3B-Instruct-4bit)...")
    try:
        import mlx_vlm
        print("  ✓ mlx-vlm package is installed.")
        print("  ℹ Model 'mlx-community/Qwen2.5-VL-3B-Instruct-4bit' (~2.1GB) will be loaded")
        print("    on-demand whenever 'Run MLX 4-bit VLM Verifier' is checked in Streamlit.")
    except ImportError:
        print("  ⚠️ mlx-vlm not found in environment. Install via: pip install mlx-vlm")

    print("\n" + "=" * 60)
    print("✅ All primary models ready! Run the Command Center:")
    print("   streamlit run app.py")
    print("=" * 60)

if __name__ == "__main__":
    main()

