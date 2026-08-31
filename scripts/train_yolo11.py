"""
Train YOLOv11n on the fighting dataset for comparison with YOLOv8n.
Uses identical hyperparameters to ensure a fair comparison.
"""

from pathlib import Path
import torch
from ultralytics import YOLO

DEVICE = 0 if torch.cuda.is_available() else "cpu"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_YAML = BASE_DIR / "datasets_fighting_legacy" / "data.yaml"
OUTPUT_MODEL = BASE_DIR / "models" / "fighting_model_yolo11n.pt"


def main():
    print("=" * 60)
    print("Training YOLOv11n on fighting dataset")
    print(f"Dataset : {DATA_YAML}")
    print(f"Output  : {OUTPUT_MODEL}")
    print(f"Device  : {'GPU (CUDA)' if DEVICE == 0 else 'CPU'}")
    print("=" * 60)

    model = YOLO(str(BASE_DIR / "models" / "yolo11n.pt"))

    results = model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=16,
        device=DEVICE,
        project=str(BASE_DIR / "datasets_fighting_legacy" / "runs" / "detect"),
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

    best_pt = BASE_DIR / "datasets_fighting_legacy" / "runs" / "detect" / "train_yolo11n" / "weights" / "best.pt"
    if best_pt.exists():
        import shutil
        shutil.copy(best_pt, OUTPUT_MODEL)
        print(f"\nBest model saved to: {OUTPUT_MODEL}")
    else:
        print("\nWarning: best.pt not found at expected path.")
        print(f"Check: {BASE_DIR / 'datasets_fighting_legacy' / 'runs' / 'detect' / 'train_yolo11n' / 'weights'}")

    print("\nTraining complete. Run compare_models.py to evaluate both models.")


if __name__ == "__main__":
    main()
