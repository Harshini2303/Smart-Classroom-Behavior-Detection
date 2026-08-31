"""
Phone-Use Detection Model - Validation Test
Mirrors test_model.py's structure for the fighting model, but evaluates
against the phone dataset's held-out test/ split (never seen during
training or per-epoch validation) to get a deployment-representative
read on precision/recall at a real confidence threshold.
"""

import cv2
from pathlib import Path
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR   = SCRIPT_DIR.parent
MODEL_PATH = BASE_DIR / "models" / "phone_model_yolo11n.pt"
TEST_IMAGES = BASE_DIR / "datasets" / "phone" / "test" / "images"
DATA_YAML   = BASE_DIR / "datasets" / "phone" / "data.yaml"
OUTPUT_DIR  = SCRIPT_DIR / "test_results_phone"
OUTPUT_DIR.mkdir(exist_ok=True)

CONF_LEVELS = [0.5, 0.6, 0.7]


def run_validation(model):
    """Run formal YOLO validation on the test split at a few confidence
    levels, so we can pick a real deployment threshold instead of guessing."""
    print("\n" + "=" * 60)
    print("STEP 1: Validation on held-out test set (311 images)")
    print("=" * 60)

    results = {}
    for conf in CONF_LEVELS:
        metrics = model.val(
            data=str(DATA_YAML),
            split="test",
            imgsz=480,
            conf=conf,
            iou=0.50,
            save=False,
            plots=(conf == CONF_LEVELS[-1]),
            project=str(OUTPUT_DIR),
            name=f"test_conf{conf}",
            verbose=False,
        )
        results[conf] = metrics
        print(f"\n  conf={conf}")
        print(f"    Precision : {metrics.box.mp:.4f}")
        print(f"    Recall    : {metrics.box.mr:.4f}")
        print(f"    mAP@0.50  : {metrics.box.map50:.4f}")
        print(f"    mAP@0.5:95: {metrics.box.map:.4f}")
    return results


def run_sample_inference(model, n=10, conf=0.6):
    """Run inference on n sample test images and save annotated outputs."""
    print("\n" + "=" * 60)
    print(f"STEP 2: Running inference on {n} sample test images (conf={conf})")
    print("=" * 60)

    sample_dir = OUTPUT_DIR / "sample_predictions"
    sample_dir.mkdir(exist_ok=True)

    images = sorted(TEST_IMAGES.glob("*.jpg"))[:n]
    if not images:
        images = sorted(TEST_IMAGES.glob("*.png"))[:n]

    for img_path in images:
        results = model(str(img_path), conf=conf, verbose=False)
        annotated = results[0].plot()

        for box in results[0].boxes:
            c = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = f"using_phone {c:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (58, 152, 250), 2)
            cv2.putText(annotated, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (58, 152, 250), 2)

        out_path = sample_dir / f"pred_{img_path.name}"
        cv2.imwrite(str(out_path), annotated)
        n_det = len(results[0].boxes)
        print(f"  {img_path.name} -> {n_det} detection(s) saved")

    print(f"\nSample predictions saved to: {sample_dir}")


def main():
    print("Smart Classroom - Phone-Use Detection Model Test")
    print(f"Model : {MODEL_PATH}")
    print(f"Test  : {TEST_IMAGES} ({len(list(TEST_IMAGES.glob('*.jpg')))} images)")

    model = YOLO(str(MODEL_PATH))

    results = run_validation(model)
    run_sample_inference(model, n=10, conf=0.6)

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print(f"All outputs saved to: {OUTPUT_DIR}")
    print("=" * 60)
    print("\nSummary across confidence levels:")
    for conf, metrics in results.items():
        print(f"  conf={conf}: P={metrics.box.mp:.4f} R={metrics.box.mr:.4f} "
              f"mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
