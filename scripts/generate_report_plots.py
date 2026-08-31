"""
Report-ready evaluation plots for both custom models.

Runs TWO validation passes per model on its held-out test/ split:
  1. "full_curve" — conf=0.001 (near-zero), so the PR curve, F1-confidence
     curve, P-confidence curve, and R-confidence curve all show the
     COMPLETE sweep across confidence thresholds. Running val() at a high
     conf (as the earlier exploratory sweep scripts did, e.g. 0.7/0.8)
     discards all lower-confidence predictions before the curve is even
     computed, truncating it to only the high-confidence tail.
  2. "deployed_threshold" — conf=0.40 (fighting) / 0.50 (phone-use), the
     actual thresholds used in production (see config.py's
     FIGHT_CONF_THRESHOLD / PHONE_MODEL_CONF_THRESHOLD). This is what the
     confusion matrix should be read at, since it reflects real deployed
     behavior rather than an arbitrary sweep point.

Outputs land in scripts/report_plots/<model>/<full_curve|deployed_threshold>/,
each containing (via Ultralytics' plots=True): BoxPR_curve.png,
BoxF1_curve.png, BoxP_curve.png, BoxR_curve.png, confusion_matrix.png,
confusion_matrix_normalized.png, plus a couple of validation-batch
label/prediction mosaics.
"""

from pathlib import Path
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR   = SCRIPT_DIR.parent
OUTPUT_DIR = SCRIPT_DIR / "report_plots"

MODELS = {
    "fighting": {
        "model_path":       BASE_DIR / "models" / "fighting_model_yolo11n.pt",
        "data_yaml":        BASE_DIR / "datasets" / "fighting" / "data.yaml",
        "deployed_conf":    0.40,
        "class_index":      1,  # 'fighting' is class 1 in data.yaml (0 = non_violence)
    },
    "phone": {
        "model_path":       BASE_DIR / "models" / "phone_model_yolo11n.pt",
        "data_yaml":        BASE_DIR / "datasets" / "phone" / "data.yaml",
        "deployed_conf":    0.50,
        "class_index":      0,  # single-class dataset ('using_phone')
    },
}


def _print_metrics(label: str, metrics, class_index: int) -> None:
    p, r, map50, map = metrics.box.class_result(class_index)
    print(f"  {label:<20} Precision={p:.4f}  Recall={r:.4f}  "
          f"mAP@0.50={map50:.4f}  mAP@0.5:0.95={map:.4f}")


def evaluate(name: str, cfg: dict) -> None:
    print("\n" + "=" * 70)
    print(f"{name.upper()} MODEL — {cfg['model_path'].name}")
    print("=" * 70)

    model = YOLO(str(cfg["model_path"]))
    out_dir = OUTPUT_DIR / name

    print("\n[1/2] Full-range curves (conf=0.001 — complete PR/F1/P/R sweep)")
    full_metrics = model.val(
        data=str(cfg["data_yaml"]),
        split="test",
        imgsz=480,
        conf=0.001,
        iou=0.50,
        save=False,
        plots=True,
        project=str(out_dir),
        name="full_curve",
        exist_ok=True,
        verbose=False,
    )
    _print_metrics("full-range (conf=0.001)", full_metrics, cfg["class_index"])

    print(f"\n[2/2] Deployed-threshold confusion matrix (conf={cfg['deployed_conf']})")
    deployed_metrics = model.val(
        data=str(cfg["data_yaml"]),
        split="test",
        imgsz=480,
        conf=cfg["deployed_conf"],
        iou=0.50,
        save=False,
        plots=True,
        project=str(out_dir),
        name="deployed_threshold",
        exist_ok=True,
        verbose=False,
    )
    _print_metrics(f"deployed (conf={cfg['deployed_conf']})", deployed_metrics, cfg["class_index"])

    print(f"\nSaved to: {out_dir}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    for name, cfg in MODELS.items():
        evaluate(name, cfg)

    print("\n" + "=" * 70)
    print("ALL DONE")
    print("=" * 70)
    print(f"Report-ready plots are in: {OUTPUT_DIR}")
    print("  <model>/full_curve/              -> BoxPR_curve.png, BoxF1_curve.png,")
    print("                                       BoxP_curve.png, BoxR_curve.png")
    print("  <model>/deployed_threshold/       -> confusion_matrix.png,")
    print("                                       confusion_matrix_normalized.png")


if __name__ == "__main__":
    main()
