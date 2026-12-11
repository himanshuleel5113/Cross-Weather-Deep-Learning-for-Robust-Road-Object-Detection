"""
╔══════════════════════════════════════════════════════════════════════╗
║  Cross-Weather Deep Learning for Robust Road Object Detection      ║
║  LIVE DEMO SCRIPT                                                  ║
║                                                                    ║
║  Usage:  python demo.py                                            ║
║  What it does:                                                     ║
║    1. Loads the trained YOLO11-Nano best.pt weights                ║
║    2. Picks sample images from EACH weather (fog/rain/sand/snow)   ║
║    3. Runs inference and draws bounding boxes + confidence scores   ║
║    4. Shows side-by-side comparisons + saves output to demo_out/   ║
║    5. Prints a full metrics summary dashboard in the terminal      ║
║                                                                    ║
║  Author : Himanshu Leel                                            ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import csv
import random
import textwrap
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("TkAgg")          # interactive backend so windows pop up
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ── Paths ────────────────────────────────────────────────────────────
PROJECT = Path(__file__).resolve().parent
WEIGHTS = PROJECT / "cross_weather_outputs" / "baseline_mixed" / "weights" / "best.pt"
IMG_DIR = PROJECT / "dataset_yolo" / "images"
OUT_DIR = PROJECT / "demo_output"
RESULTS = PROJECT / "results.csv"

# Class names (same order used during training)
CLASS_NAMES = ["person", "bicycle", "car", "motorcycle", "bus", "train", "truck"]

# Colours per class (BGR for OpenCV, later converted to RGB for matplotlib)
CLASS_COLORS = [
    (0, 255, 0),    # person – green
    (255, 165, 0),  # bicycle – orange
    (0, 0, 255),    # car – red
    (255, 0, 255),  # motorcycle – magenta
    (0, 255, 255),  # bus – yellow
    (128, 0, 128),  # train – purple
    (255, 255, 0),  # truck – cyan
]

WEATHERS = ["fog", "rain", "sand", "snow"]
SAMPLES_PER_WEATHER = 3  # images picked from each weather


# ── Helpers ──────────────────────────────────────────────────────────
def banner(title: str):
    """Print a visible section banner."""
    w = 70
    print("\n" + "═" * w)
    print(f"  {title}")
    print("═" * w)


def pick_sample_images(img_dir: Path, prefix: str, n: int) -> list[Path]:
    """Pick n random images whose filename starts with `prefix`."""
    candidates = sorted(img_dir.glob(f"{prefix}_*.*"))
    if len(candidates) <= n:
        return candidates
    return random.sample(candidates, n)


def load_results(csv_path: Path) -> list[dict]:
    """Read results.csv into a list of dicts."""
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def draw_detections_cv2(img_bgr, results):
    """Draw YOLO detections on an OpenCV image (BGR). Returns annotated copy."""
    annotated = img_bgr.copy()
    if results and len(results) > 0 and results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            color  = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
            label  = f"{CLASS_NAMES[cls_id]} {conf:.2f}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            # label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return annotated


# ── Main ─────────────────────────────────────────────────────────────
def main():
    banner("CROSS-WEATHER DEEP LEARNING — LIVE DEMO")

    # ── 0. Validate paths ────────────────────────────────────────────
    if not WEIGHTS.exists():
        sys.exit(f"[ERROR] Model weights not found: {WEIGHTS}")
    if not IMG_DIR.exists():
        sys.exit(f"[ERROR] Image directory not found: {IMG_DIR}")

    OUT_DIR.mkdir(exist_ok=True)

    # ── 1. Load model ────────────────────────────────────────────────
    print(f"\n  Loading model from:\n    {WEIGHTS}\n")
    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS))
    print(f"  ✓ Model loaded — {sum(p.numel() for p in model.model.parameters()):,} parameters")
    print(f"  ✓ Classes: {CLASS_NAMES}")

    # ── 2. Run inference on sample images per weather ────────────────
    banner("RUNNING INFERENCE ON SAMPLE IMAGES")

    all_annotated = {}   # weather -> list[(filename, annotated_rgb)]
    all_det_counts = {}  # weather -> total detections

    for weather in WEATHERS:
        samples = pick_sample_images(IMG_DIR, weather, SAMPLES_PER_WEATHER)
        if not samples:
            print(f"  [WARN] No images found for weather: {weather}")
            continue

        print(f"\n  ▸ {weather.upper()} ({len(samples)} images)")
        annotated_list = []
        total_dets = 0

        for img_path in samples:
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            results = model(img_bgr, verbose=False)
            n_dets  = len(results[0].boxes) if results[0].boxes is not None else 0
            total_dets += n_dets

            annotated = draw_detections_cv2(img_bgr, results)
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            annotated_list.append((img_path.name, annotated_rgb))

            # Save individual
            out_path = OUT_DIR / f"{weather}_{img_path.name}"
            cv2.imwrite(str(out_path), annotated)
            print(f"    {img_path.name}: {n_dets} detections  →  saved {out_path.name}")

        all_annotated[weather] = annotated_list
        all_det_counts[weather] = total_dets

    # ── 3. Visualise: grid of detections (one row per weather) ───────
    banner("DETECTION RESULTS — VISUAL GRID")
    print("  Opening interactive matplotlib window …")

    n_weathers = len(all_annotated)
    n_cols     = SAMPLES_PER_WEATHER

    fig, axes = plt.subplots(n_weathers, n_cols, figsize=(5 * n_cols, 4.5 * n_weathers))
    fig.suptitle("Cross-Weather YOLO11-Nano Detections", fontsize=16, fontweight="bold", y=0.98)

    if n_weathers == 1:
        axes = [axes]
    for row, weather in enumerate(WEATHERS):
        if weather not in all_annotated:
            continue
        items = all_annotated[weather]
        for col in range(n_cols):
            ax = axes[row][col] if n_cols > 1 else axes[row]
            if col < len(items):
                fname, img_rgb = items[col]
                ax.imshow(img_rgb)
                ax.set_title(fname, fontsize=8)
            ax.axis("off")
        # Row label on the left
        first_ax = axes[row][0] if n_cols > 1 else axes[row]
        first_ax.set_ylabel(weather.upper(), fontsize=14, fontweight="bold",
                            rotation=0, labelpad=60, va="center")

    plt.tight_layout(rect=[0.05, 0, 1, 0.96])
    grid_path = OUT_DIR / "detection_grid.png"
    fig.savefig(str(grid_path), dpi=150, bbox_inches="tight")
    print(f"  ✓ Saved: {grid_path}")
    plt.show(block=False)
    plt.pause(0.5)

    # ── 4. Metrics dashboard ─────────────────────────────────────────
    banner("EXPERIMENT RESULTS DASHBOARD")

    rows = load_results(RESULTS)
    print()
    print(f"  {'Experiment':<22}  {'Val mAP@50':>12}  {'Test mAP@50':>12}  {'Test mAP@50-95':>15}")
    print("  " + "─" * 65)
    baseline_test = None
    for r in rows:
        name = r["experiment"]
        val50  = float(r["val_mAP50"])
        test50 = float(r["test_mAP50"])
        test95 = float(r["test_mAP50_95"])
        if name == "baseline_mixed":
            baseline_test = test50
        marker = " ◄ baseline" if name == "baseline_mixed" else ""
        print(f"  {name:<22}  {val50:>11.1%}  {test50:>11.1%}  {test95:>14.1%}{marker}")

    # Domain gap analysis
    if baseline_test:
        print("\n  ── Domain Gap (drop from baseline test mAP@50) ──")
        for r in rows:
            name = r["experiment"]
            if name == "baseline_mixed":
                continue
            test50 = float(r["test_mAP50"])
            gap = test50 - baseline_test
            direction = "▲" if gap > 0 else "▼"
            print(f"    {name:<22}  {gap:>+7.1%}  {direction}")

    # Augmentation recovery
    print("\n  ── Augmentation Recovery ──")
    for weather in WEATHERS:
        lowo     = next((r for r in rows if r["experiment"] == f"lowo_{weather}"), None)
        lowo_aug = next((r for r in rows if r["experiment"] == f"lowo_{weather}_aug"), None)
        if lowo and lowo_aug:
            base_val = float(lowo["test_mAP50"])
            aug_val  = float(lowo_aug["test_mAP50"])
            diff     = aug_val - base_val
            arrow    = "▲" if diff > 0 else "▼"
            print(f"    {weather:<8}  LOWO {base_val:.1%} → LOWO+Aug {aug_val:.1%}  ({diff:>+.1%}) {arrow}")

    # ── 5. Bar chart: LOWO vs LOWO+Aug ───────────────────────────────
    banner("COMPARISON CHART: LOWO vs LOWO+AUG")

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    x = np.arange(len(WEATHERS))
    width = 0.35

    lowo_vals = []
    aug_vals  = []
    for w in WEATHERS:
        lowo     = next((r for r in rows if r["experiment"] == f"lowo_{w}"), None)
        lowo_aug = next((r for r in rows if r["experiment"] == f"lowo_{w}_aug"), None)
        lowo_vals.append(float(lowo["test_mAP50"]) * 100 if lowo else 0)
        aug_vals.append(float(lowo_aug["test_mAP50"]) * 100 if lowo_aug else 0)

    baseline_pct = baseline_test * 100 if baseline_test else 0

    bars1 = ax2.bar(x - width / 2, lowo_vals, width, label="LOWO (no aug)", color="#e74c3c", alpha=0.85)
    bars2 = ax2.bar(x + width / 2, aug_vals,  width, label="LOWO + Aug",    color="#2ecc71", alpha=0.85)
    ax2.axhline(y=baseline_pct, color="#3498db", linestyle="--", linewidth=1.5,
                label=f"Baseline (mixed) = {baseline_pct:.1f}%")

    ax2.set_xlabel("Held-Out Weather", fontsize=12)
    ax2.set_ylabel("Test mAP@50 (%)", fontsize=12)
    ax2.set_title("Cross-Weather Domain Gap & Augmentation Recovery", fontsize=14, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([w.capitalize() for w in WEATHERS], fontsize=11)
    ax2.set_ylim(0, 70)
    ax2.legend(fontsize=10)

    # Value labels on bars
    for bar in bars1:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                 f"{bar.get_height():.1f}", ha="center", fontsize=9, fontweight="bold")
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                 f"{bar.get_height():.1f}", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    chart_path = OUT_DIR / "lowo_vs_aug_chart.png"
    fig2.savefig(str(chart_path), dpi=150, bbox_inches="tight")
    print(f"  ✓ Saved: {chart_path}")
    plt.show(block=False)
    plt.pause(0.5)

    # ── 6. Cross-model comparison: run same image through LOWO vs LOWO+Aug ──
    banner("SIDE-BY-SIDE: LOWO SNOW vs LOWO SNOW + AUG")

    snow_imgs = pick_sample_images(IMG_DIR, "snow", 1)
    if snow_imgs:
        snow_weights     = PROJECT / "cross_weather_outputs" / "lowo_snow"     / "weights" / "best.pt"
        snow_aug_weights = PROJECT / "cross_weather_outputs" / "lowo_snow_aug" / "weights" / "best.pt"

        if snow_weights.exists() and snow_aug_weights.exists():
            img_bgr = cv2.imread(str(snow_imgs[0]))
            model_no_aug = YOLO(str(snow_weights))
            model_aug    = YOLO(str(snow_aug_weights))

            res_no_aug = model_no_aug(img_bgr, verbose=False)
            res_aug    = model_aug(img_bgr, verbose=False)

            ann_no  = draw_detections_cv2(img_bgr, res_no_aug)
            ann_aug = draw_detections_cv2(img_bgr, res_aug)

            fig3, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14, 5))
            n1 = len(res_no_aug[0].boxes) if res_no_aug[0].boxes is not None else 0
            n2 = len(res_aug[0].boxes) if res_aug[0].boxes is not None else 0
            ax_l.imshow(cv2.cvtColor(ann_no, cv2.COLOR_BGR2RGB))
            ax_l.set_title(f"LOWO Snow (no aug) — {n1} detections", fontsize=12)
            ax_l.axis("off")
            ax_r.imshow(cv2.cvtColor(ann_aug, cv2.COLOR_BGR2RGB))
            ax_r.set_title(f"LOWO Snow + Aug — {n2} detections", fontsize=12)
            ax_r.axis("off")
            fig3.suptitle(f"Same snow image: {snow_imgs[0].name}", fontsize=13, fontweight="bold")
            plt.tight_layout()
            side_path = OUT_DIR / "snow_side_by_side.png"
            fig3.savefig(str(side_path), dpi=150, bbox_inches="tight")
            print(f"  ✓ Saved: {side_path}")
            plt.show(block=False)
            plt.pause(0.5)
        else:
            print("  [SKIP] LOWO snow weights not found — skipping side-by-side.")

    # ── 7. Done ──────────────────────────────────────────────────────
    banner("DEMO COMPLETE")
    print(textwrap.dedent(f"""
      All outputs saved to:  {OUT_DIR}

      What you just demonstrated:
        1. Loaded the trained YOLO11-Nano model (2.6M params)
        2. Ran live inference on fog / rain / sand / snow images
        3. Visualised detections with bounding boxes + confidence scores
        4. Displayed the full experiment metrics dashboard (9 runs)
        5. Compared LOWO vs LOWO+Aug on snow (side-by-side)

      To show the evaluator:
        •  Run this script:   python demo.py
        •  Open the IEEE paper (ieee_paper/ folder) in Overleaf/PDF
        •  Walk through the Colab notebook:  colab/train_cross_weather.ipynb
        •  Point to the saved charts in cross_weather_outputs/

      Press Enter or close the plot windows to exit.
    """))

    plt.show()  # block until user closes windows


if __name__ == "__main__":
    main()

