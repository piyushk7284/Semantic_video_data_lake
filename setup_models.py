import os
from ultralytics import YOLO
import open_clip

def main():
    print("[1/2] Exporting YOLO11n to CoreML INT8 (.mlpackage) for M1 Neural Engine...")
    if not os.path.exists("yolo11n.mlpackage"):
        model = YOLO("yolo11n.pt")
        model.export(format="coreml", int8=True, imgsz=640)
    print("✓ yolo11n.mlpackage ready.")

    print("[2/2] Pre-caching MobileCLIP-S1 weights...")
    open_clip.create_model_and_transforms("MobileCLIP-S1", pretrained="datacompdr")
    print("✓ MobileCLIP-S1 cached.")

if __name__ == "__main__":
    main()

