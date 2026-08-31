"""
Fighting Detection Model (boosted) - Validation Test
Mirrors test_phone_model.py's structure: evaluates against the larger
fighting dataset's held-out test/ split (never seen during training or
per-epoch validation) at a few confidence levels, to pick a real
deployment threshold instead of relying on training's own internal
validation pass.
"""

import cv2
from pathlib import Path
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR   = SCRIPT_DIR.parent
MODEL_PATH  = BASE_DIR / "models" / "fighting_model_yolo11n.pt"
TEST_IMAGES = BASE_DIR / "datasets" / "fighting" / "test" / "images"
DATA_YAML   = BASE_DIR / "datasets" / "fighting" / "data.yaml"
OUTPUT_DIR  = SCRIPT_DIR / "test_results_fighting"
OUTPUT_DIR.mkdir(exist_ok=True)

CONF_LEVELS = [0.5, 0.6, 0.7, 0.8]


def run_validation(model):
    """Run formal YOLO validation on the test split at a few confidence
    levels, so we can pick a real deployment threshold instead of guessing."""
    print("\n" + "=" * 60)
    print("STEP 1: Validation on held-out test set (468 images)")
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
        # metrics.box.mp/mr/map50/map are macro-averaged across both
        # classes (fighting + non_violence) - class_result(1) gives the
        # 'fighting' class specifically (index 1 in data.yaml).
        fight_p, fight_r, fight_map50, fight_map = metrics.box.class_result(1)
        print(f"\n  conf={conf}")
        print(f"    fighting class -> Precision : {fight_p:.4f}")
        print(f"    fighting class -> Recall    : {fight_r:.4f}")
        print(f"    fighting class -> mAP@0.50  : {fight_map50:.4f}")
        print(f"    fighting class -> mAP@0.5:95: {fight_map:.4f}")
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
        out_path = sample_dir / f"pred_{img_path.name}"
        cv2.imwrite(str(out_path), annotated)
        n_det = len(results[0].boxes)
        print(f"  {img_path.name} -> {n_det} detection(s) saved")

    print(f"\nSample predictions saved to: {sample_dir}")


def main():
    print("Smart Classroom - Boosted Fighting Detection Model Test")
    print(f"Model : {MODEL_PATH}")
    print(f"Test  : {TEST_IMAGES} ({len(list(TEST_IMAGES.glob('*.jpg')))} images)")

    model = YOLO(str(MODEL_PATH))

    results = run_validation(model)
    run_sample_inference(model, n=10, conf=0.6)

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print(f"All outputs saved to: {OUTPUT_DIR}")
    print("=" * 60)
    print("\n'fighting' class summary across confidence levels:")
    for conf, metrics in results.items():
        p, r, map50, map95 = metrics.box.class_result(1)
        print(f"  conf={conf}: P={p:.4f} R={r:.4f} mAP50={map50:.4f} mAP50-95={map95:.4f}")


if __name__ == "__main__":
    main()
