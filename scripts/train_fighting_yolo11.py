"""
Retrain YOLOv11n on the larger fighting dataset (datasets/fighting/,
5,123 train images vs. the original 258) to boost recall the same way
the phone-use model was built.

Same memory-safe settings proven on this board during phone-model
training (batch=2, workers=0, imgsz=480 - see train_phone_yolo11.py for
the full OOM history that led to these). epochs=25 instead of 50: this
dataset has 2.35x more images per epoch than the phone dataset, so 25
epochs here already gives slightly MORE total training exposure
(images x epochs) than the phone model's 50-epoch run.
"""

from pathlib import Path
import torch
from ultralytics import YOLO

DEVICE = 0 if torch.cuda.is_available() else "cpu"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_YAML = BASE_DIR / "datasets" / "fighting" / "data.yaml"
OUTPUT_MODEL = BASE_DIR / "models" / "fighting_model_yolo11n.pt"


def main():
    print("=" * 60)
    print("Retraining YOLOv11n on the larger fighting dataset")
    print(f"Dataset : {DATA_YAML}")
    print(f"Output  : {OUTPUT_MODEL}")
    print(f"Device  : {'GPU (CUDA)' if DEVICE == 0 else 'CPU'}")
    print("=" * 60)

    model = YOLO(str(BASE_DIR / "models" / "yolo11n.pt"))

    results = model.train(
        data=str(DATA_YAML),
        epochs=25,
        imgsz=480,
        batch=2,
        workers=0,
        device=DEVICE,
        project=str(BASE_DIR / "datasets" / "fighting" / "runs" / "detect"),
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

    best_pt = BASE_DIR / "datasets" / "fighting" / "runs" / "detect" / "train_yolo11n" / "weights" / "best.pt"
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
