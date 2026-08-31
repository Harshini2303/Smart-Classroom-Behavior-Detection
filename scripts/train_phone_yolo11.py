"""
Train YOLOv11n on the phone-use dataset (single class: using_phone).
Mirrors train_yolo11.py's hyperparameters, with deliberate changes for
this board's memory constraints (two prior attempts at batch=8/workers=8
and batch=4/workers=2 both OOM-killed within the first epoch — see
logs/train_phone.log history):
  - batch=2, workers=0 — workers=0 runs the dataloader in the main
    process instead of forking subprocess workers, each of which held
    its own copy of the augmentation pipeline's image buffers.
  - imgsz=480 instead of 640 — mosaic augmentation stitches 4 full
    images into one imgsz x imgsz sample *before* batching, so the
    memory spike showed up within seconds, independent of batch size.
    Shrinking imgsz directly shrinks that mosaic canvas.
  - a separate runs/ project dir so this doesn't collide with the
    fighting model's training history.
"""

from pathlib import Path
import torch
from ultralytics import YOLO

DEVICE = 0 if torch.cuda.is_available() else "cpu"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_YAML = BASE_DIR / "datasets" / "phone" / "data.yaml"
OUTPUT_MODEL = BASE_DIR / "models" / "phone_model_yolo11n.pt"


def main():
    print("=" * 60)
    print("Training YOLOv11n on phone-use dataset")
    print(f"Dataset : {DATA_YAML}")
    print(f"Output  : {OUTPUT_MODEL}")
    print(f"Device  : {'GPU (CUDA)' if DEVICE == 0 else 'CPU'}")
    print("=" * 60)

    model = YOLO(str(BASE_DIR / "models" / "yolo11n.pt"))

    results = model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=480,
        batch=2,
        workers=0,
        device=DEVICE,
        project=str(BASE_DIR / "datasets" / "phone" / "runs" / "detect"),
        name="train_yolo11n",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        mosaic=1.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        close_mosaic=10,
        amp=True,
        seed=0,
        deterministic=True,
        verbose=True,
        plots=True,
    )

    best_pt = BASE_DIR / "datasets" / "phone" / "runs" / "detect" / "train_yolo11n" / "weights" / "best.pt"
    if best_pt.exists():
        import shutil
        shutil.copy(best_pt, OUTPUT_MODEL)
        print(f"\nBest model saved to: {OUTPUT_MODEL}")
    else:
        print("\nWarning: best.pt not found at expected path.")
        print(f"Check: {best_pt.parent}")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
