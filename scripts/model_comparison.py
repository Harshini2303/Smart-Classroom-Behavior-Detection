"""
YOLOv8n vs YOLO11n — Fighting Detection Model Comparison
Prints individual evaluation report for each model + side-by-side summary.
Saves bar charts and per-model .txt reports for FYP documentation.
"""

import time
import cv2
import torch
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ── Config ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR   = SCRIPT_DIR.parent
VAL_IMAGES = BASE_DIR / "datasets_fighting_legacy" / "valid" / "images"
OUT_DIR    = SCRIPT_DIR / "model_comparison_results"
OUT_DIR.mkdir(exist_ok=True)

CONF   = 0.80
IOU    = 0.50
DEVICE = 0 if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == 0 else "CPU"

MODEL_CONFIGS = {
    "YOLOv8n": {
        "path":  BASE_DIR / "models" / "fighting_model.pt",
        "color": "#2196F3",
        "arch":  "YOLOv8 nano",
    },
    "YOLO11n": {
        "path":  BASE_DIR / "models" / "fighting_model_yolo11n.pt",
        "color": "#FF5722",
        "arch":  "YOLO11 nano",
    },
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def write_data_yaml() -> Path:
    p = OUT_DIR / "data.yaml"
    p.write_text(
        f"train: {BASE_DIR / 'datasets_fighting_legacy' / 'train' / 'images'}\n"
        f"val:   {VAL_IMAGES}\n"
        f"nc: 1\n"
        f"names: ['fighting']\n"
    )
    return p


def measure_speed(model: YOLO, images: list, warmup: int = 5) -> float:
    for p in images[:warmup]:
        model(str(p), conf=CONF, verbose=False)
    times = []
    for p in images:
        t0 = time.perf_counter()
        model(str(p), conf=CONF, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times))


def save_samples(model: YOLO, tag: str, images: list, n: int = 8):
    d = OUT_DIR / f"samples_{tag}"
    d.mkdir(exist_ok=True)
    for img_path in images[:n]:
        res = model(str(img_path), conf=CONF, verbose=False)
        cv2.imwrite(str(d / f"pred_{img_path.name}"), res[0].plot())


# ── Per-model evaluation + individual report ───────────────────────────────────

def evaluate(name: str, cfg: dict, data_yaml: Path, images: list) -> dict | None:
    model_path = cfg["path"]

    SEP = "=" * 60
    print(f"\n{SEP}")
    print(f"  MODEL : {name}  ({cfg['arch']})")
    print(f"  FILE  : {model_path.name}")
    print(f"  DEVICE: {GPU_NAME}")
    print(SEP)

    if not model_path.exists():
        print(f"  ERROR — weight file not found: {model_path}")
        return None

    model   = YOLO(str(model_path))
    n_params = sum(p.numel() for p in model.model.parameters())

    metrics = model.val(
        data=str(data_yaml),
        imgsz=640,
        conf=CONF,
        iou=IOU,
        device=DEVICE,
        save=False,
        plots=True,
        project=str(OUT_DIR),
        name=f"val_{name.lower()}",
        verbose=False,
    )

    precision  = metrics.box.mp
    recall     = metrics.box.mr
    map50      = metrics.box.map50
    map5095    = metrics.box.map
    avg_ms     = measure_speed(model, images)

    save_samples(model, name.lower(), images)

    # ── Print individual model report ──────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  EVALUATION RESULTS — {name}")
    print(f"{'─'*60}")
    print(f"  Architecture    : {cfg['arch']}")
    print(f"  Weights file    : {model_path.name}")
    print(f"  Parameters      : {n_params:,}  ({n_params/1e6:.2f} M)")
    print(f"  Val images      : {len(images)}")
    print(f"  Confidence thr. : {CONF}")
    print(f"  IoU threshold   : {IOU}")
    print(f"  Device          : {GPU_NAME}")
    print(f"{'─'*60}")
    print(f"  Precision       : {precision:.4f}  ({precision*100:.2f}%)")
    print(f"  Recall          : {recall:.4f}  ({recall*100:.2f}%)")
    print(f"  mAP @ 0.50      : {map50:.4f}  ({map50*100:.2f}%)")
    print(f"  mAP @ 0.5:0.95  : {map5095:.4f}  ({map5095*100:.2f}%)")
    print(f"  Avg inference   : {avg_ms:.1f} ms / image")
    print(f"{'─'*60}\n")

    # ── Save individual model report to .txt ───────────────────────────────────
    report_path = OUT_DIR / f"report_{name.lower()}.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"EVALUATION REPORT — {name}\n")
        f.write("=" * 60 + "\n")
        f.write(f"Architecture    : {cfg['arch']}\n")
        f.write(f"Weights file    : {model_path.name}\n")
        f.write(f"Parameters      : {n_params:,}  ({n_params/1e6:.2f} M)\n")
        f.write(f"Val images      : {len(images)}\n")
        f.write(f"Confidence thr. : {CONF}\n")
        f.write(f"IoU threshold   : {IOU}\n")
        f.write(f"Device          : {GPU_NAME}\n")
        f.write("=" * 60 + "\n")
        f.write(f"Precision       : {precision:.4f}  ({precision*100:.2f}%)\n")
        f.write(f"Recall          : {recall:.4f}  ({recall*100:.2f}%)\n")
        f.write(f"mAP @ 0.50      : {map50:.4f}  ({map50*100:.2f}%)\n")
        f.write(f"mAP @ 0.5:0.95  : {map5095:.4f}  ({map5095*100:.2f}%)\n")
        f.write(f"Avg inference   : {avg_ms:.1f} ms / image\n")
        f.write("=" * 60 + "\n")
    print(f"  Individual report saved → {report_path}")

    return {
        "Precision":    precision,
        "Recall":       recall,
        "mAP@0.50":     map50,
        "mAP@0.5:0.95": map5095,
        "Speed (ms)":   avg_ms,
        "Params (M)":   n_params / 1e6,
    }


# ── Side-by-side summary ───────────────────────────────────────────────────────

def print_summary(results: dict):
    metrics = ["Precision", "Recall", "mAP@0.50", "mAP@0.5:0.95", "Speed (ms)", "Params (M)"]
    names   = list(results.keys())
    col     = 18
    SEP     = "=" * (16 + col * len(names))
    DIV     = "─" * (16 + col * len(names))

    print(f"\n{SEP}")
    print(f"  SIDE-BY-SIDE SUMMARY — YOLOv8n vs YOLO11n")
    print(f"  Device : {GPU_NAME}   Conf : {CONF}   IoU : {IOU}")
    print(SEP)
    print(f"{'Metric':<16}" + "".join(f"{n:<{col}}" for n in names))
    print(DIV)

    for m in metrics:
        vals = [results[n][m] for n in names]
        row  = f"{m:<16}"
        for i, n in enumerate(names):
            v      = results[n][m]
            suffix = " ms" if "Speed" in m else (" M" if "Params" in m else "")
            better = (v == min(vals)) if m in ("Speed (ms)", "Params (M)") else (v == max(vals))
            marker = " *" if better else "  "
            row   += f"{v:.4f}{suffix}{marker:<{col - 6 - len(suffix)}}"
        print(row)

    print(DIV)
    print("* = better value\n")


# ── Charts ─────────────────────────────────────────────────────────────────────

def plot_metrics_chart(results: dict):
    metrics = ["Precision", "Recall", "mAP@0.50", "mAP@0.5:0.95"]
    names   = list(results.keys())
    colors  = [MODEL_CONFIGS[n]["color"] for n in names]
    x       = np.arange(len(metrics))
    width   = 0.30

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (name, color) in enumerate(zip(names, colors)):
        vals = [results[name][m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=name, color=color,
                      edgecolor="white", linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.007,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_title("YOLOv8n vs YOLO11n — Detection Metrics Comparison\n(Fighting Class, conf=0.80, IoU=0.50)",
                 fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Metric", fontsize=11)
    ax.set_ylabel("Score (0–1)", fontsize=11)
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim(0, 1.10)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    patches = [mpatches.Patch(color=c, label=n) for n, c in zip(names, colors)]
    ax.legend(handles=patches, fontsize=11, loc="lower right")

    plt.tight_layout()
    out = OUT_DIR / "chart_metrics.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Metrics chart saved → {out}")


def plot_speed_chart(results: dict):
    names  = list(results.keys())
    speeds = [results[n]["Speed (ms)"] for n in names]
    colors = [MODEL_CONFIGS[n]["color"] for n in names]

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(names, speeds, color=colors, edgecolor="white", width=0.4)
    for bar, val in zip(bars, speeds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f} ms", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_title("Inference Speed (ms / image)\nNVIDIA RTX 4050 Laptop GPU",
                 fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Time (ms)", fontsize=11)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(speeds) * 1.30)

    plt.tight_layout()
    out = OUT_DIR / "chart_speed.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Speed chart saved    → {out}")


# ── Combined summary report ────────────────────────────────────────────────────

def save_summary_report(results: dict):
    metrics = ["Precision", "Recall", "mAP@0.50", "mAP@0.5:0.95", "Speed (ms)", "Params (M)"]
    names   = list(results.keys())
    col     = 18
    path    = OUT_DIR / "report_summary.txt"

    with open(path, "w", encoding="utf-8") as f:
        f.write("SUMMARY — YOLOv8n vs YOLO11n Fighting Detection\n")
        f.write("=" * 60 + "\n")
        f.write(f"Device     : {GPU_NAME}\n")
        f.write(f"Conf thr.  : {CONF}    IoU : {IOU}    Val images : 65\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"{'Metric':<16}" + "".join(f"{n:<{col}}" for n in names) + "\n")
        f.write("─" * (16 + col * len(names)) + "\n")
        for m in metrics:
            vals = [results[n][m] for n in names]
            row  = f"{m:<16}"
            for n in names:
                v      = results[n][m]
                suffix = " ms" if "Speed" in m else (" M" if "Params" in m else "")
                better = (v == min(vals)) if m in ("Speed (ms)", "Params (M)") else (v == max(vals))
                marker = " *" if better else "  "
                row   += f"{v:.4f}{suffix}{marker:<{col - 6 - len(suffix)}}"
            f.write(row + "\n")
        f.write("─" * (16 + col * len(names)) + "\n")
        f.write("* = better value\n")

    print(f"Summary report saved → {path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  Smart Classroom — Fighting Detection Model Evaluation")
    print(f"  Device  : {GPU_NAME}")
    print(f"  Val set : {VAL_IMAGES}")
    print("=" * 60)

    images = sorted(VAL_IMAGES.glob("*.jpg")) or sorted(VAL_IMAGES.glob("*.png"))
    if not images:
        print("ERROR: No validation images found.")
        return

    data_yaml = write_data_yaml()
    results   = {}

    for name, cfg in MODEL_CONFIGS.items():
        r = evaluate(name, cfg, data_yaml, images)
        if r:
            results[name] = r

    if len(results) < 2:
        print("Need both models to compare.")
        return

    print_summary(results)
    plot_metrics_chart(results)
    plot_speed_chart(results)
    save_summary_report(results)

    print(f"\n{'='*60}")
    print(f"  All outputs saved to: {OUT_DIR}")
    print(f"  report_yolov8n.txt   — YOLOv8n individual results")
    print(f"  report_yolo11n.txt   — YOLO11n individual results")
    print(f"  report_summary.txt   — side-by-side comparison")
    print(f"  chart_metrics.png    — bar chart (precision/recall/mAP)")
    print(f"  chart_speed.png      — inference speed comparison")
    print(f"  samples_*/           — annotated prediction images")
    print("=" * 60)


if __name__ == "__main__":
    main()
