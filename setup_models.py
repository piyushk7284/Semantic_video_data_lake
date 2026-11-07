import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from ultralytics import YOLO
import open_clip

def main():
    print("[1/2] Exporting YOLO11n to CoreML INT8 (.mlpackage) for M1 Neural Engine...")
    if not os.path.exists("yolo11n.mlpackage"):
        model = YOLO("yolo11n.pt")
        model.export(format="coreml", int8=True, imgsz=640)
    print("✓ yolo11n.mlpackage ready.")

    print("[2/2] Pre-caching ViT-B-32 (OpenAI) weights...")
    open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    print("✓ ViT-B-32 cached.")

if __name__ == "__main__":
    main()

