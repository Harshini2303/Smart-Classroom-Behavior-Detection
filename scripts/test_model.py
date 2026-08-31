"""
Fighting Detection Model - Validation Test
Produces metrics and annotated sample images as proof of testing.
"""

import os
import cv2
from pathlib import Path
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR   = SCRIPT_DIR.parent
MODEL_PATH = BASE_DIR / "models" / "fighting_model_yolo11n.pt"
VAL_IMAGES = BASE_DIR / "datasets_fighting_legacy" / "valid" / "images"
VAL_LABELS = BASE_DIR / "datasets_fighting_legacy" / "valid" / "labels"
OUTPUT_DIR = SCRIPT_DIR / "test_results"
OUTPUT_DIR.mkdir(exist_ok=True)


def run_validation(model):
    """Run formal YOLO validation and print metrics."""
    print("\n" + "="*60)
    print("STEP 1: Running formal validation on 65-image test set")
    print("="*60)

    # Write a temp data.yaml with absolute paths so YOLO resolves correctly
    data_yaml = OUTPUT_DIR / "data_test.yaml"
    data_yaml.write_text(
        f"train: {BASE_DIR / 'datasets_fighting_legacy' / 'train' / 'images'}\n"
        f"val: {VAL_IMAGES}\n"
        f"nc: 1\n"
        f"names: ['fighting']\n"
    )

    metrics = model.val(
        data=str(data_yaml),
        imgsz=640,
        conf=0.80,
        iou=0.50,
        save=True,
        plots=True,
        project=str(OUTPUT_DIR),
        name="validation_run",
    )

    print("\n--- Validation Metrics ---")
    print(f"  Precision : {metrics.box.mp:.4f}")
    print(f"  Recall    : {metrics.box.mr:.4f}")
    print(f"  mAP@0.50  : {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:95: {metrics.box.map:.4f}")
    return metrics


def run_sample_inference(model, n=10):
    """Run inference on n sample validation images and save annotated outputs."""
    print("\n" + "="*60)
    print(f"STEP 2: Running inference on {n} sample validation images")
    print("="*60)

    sample_dir = OUTPUT_DIR / "sample_predictions"
    sample_dir.mkdir(exist_ok=True)

    images = sorted(VAL_IMAGES.glob("*.jpg"))[:n]
    if not images:
        images = sorted(VAL_IMAGES.glob("*.png"))[:n]

    for img_path in images:
        results = model(str(img_path), conf=0.80, verbose=False)
        annotated = results[0].plot()

        # Overlay confidence scores as text
        for box in results[0].boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = f"fighting {conf:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(annotated, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        out_path = sample_dir / f"pred_{img_path.name}"
        cv2.imwrite(str(out_path), annotated)
        n_det = len(results[0].boxes)
        print(f"  {img_path.name} → {n_det} detection(s) saved")

    print(f"\nSample predictions saved to: {sample_dir}")


def main():
    print("Smart Classroom - Fighting Detection Model Test")
    print(f"Model : {MODEL_PATH}")
    print(f"Val   : {VAL_IMAGES} ({len(list(VAL_IMAGES.glob('*.jpg')))} images)")

    model = YOLO(str(MODEL_PATH))

    metrics = run_validation(model)
    run_sample_inference(model, n=10)

    print("\n" + "="*60)
    print("TEST COMPLETE")
    print(f"All outputs saved to: {OUTPUT_DIR}")
    print("  - validation_run/  : confusion matrix, PR curve, metrics")
    print("  - sample_predictions/ : annotated inference images")
    print("="*60)
    print("\nSummary for FYP Report:")
    print(f"  Model       : YOLO11n (custom-trained, 50 epochs)")
    print(f"  Test set    : 65 images (fighting class)")
    print(f"  Precision   : {metrics.box.mp:.4f}")
    print(f"  Recall      : {metrics.box.mr:.4f}")
    print(f"  mAP@0.50    : {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:95  : {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
