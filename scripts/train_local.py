"""
train_local.py
--------------
Runs all cross-weather experiments on your LOCAL machine (CPU).

Experiments:
  1) Baseline (mixed)              – all weathers, 70/15/15 split
  2) Leave-One-Weather-Out × 4    – train on 3 weathers, test on unseen 4th
  3) Augmented LOWO × 4           – same + Albumentations weather augmentation

CPU-tuned settings (no GPU required):
  - workers=0       (required on Windows to avoid multiprocessing errors)
  - batch=4         (small RAM footprint)
  - epochs=20       (reasonable for CPU; ~1-3 hrs per run depending on your CPU)
  - device='cpu'    (explicit)

Results -> results/summary.csv + results/cross_weather.png
All Ultralytics run artefacts (weights, plots, curves) -> runs/<name>/

Run:
    python scripts/train_local.py
    python scripts/train_local.py --epochs 10   # faster smoke-test
    python scripts/train_local.py --exp baseline  # single experiment
"""

import argparse
import os
import csv
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"
RESULTS_DIR = ROOT / "results"
DATASET = ROOT / "dataset_yolo"
IMAGES = DATASET / "images"
LABELS = DATASET / "labels"
SPLITS = DATASET / "splits"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20,
                   help="Epochs per run (default 20; use 5-10 for a quick smoke-test)")
    p.add_argument("--batch",  type=int, default=4,
                   help="Batch size (default 4, safe for 8 GB RAM)")
    p.add_argument("--imgsz",  type=int, default=640)
    p.add_argument("--model",  type=str, default="yolov8n.pt",
                   help="Base model weights (yolov8n.pt is downloaded automatically)")
    p.add_argument("--exp", type=str, default="all",
                   choices=["all","baseline","lowo","aug"],
                   help="Which experiments to run")
    return p.parse_args()


def run_experiment(cfg_yaml: str, name: str, args, results: list):
    """Train on cfg's train split, evaluate on val + test, append metrics."""
    from ultralytics import YOLO
    print(f"\n{'='*60}")
    print(f"  Experiment: {name}")
    print(f"  Config:     {cfg_yaml}")
    print(f"  Epochs:     {args.epochs}  Batch: {args.batch}")
    print(f"{'='*60}\n")

    t0 = time.time()
    YOLO(args.model).train(
        data=cfg_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="cpu",
        workers=0,           # MUST be 0 on Windows
        project=str(ROOT / "runs"),
        name=name,
        exist_ok=True,
        verbose=False,
        plots=True,
        seed=42,
    )
    train_mins = (time.time() - t0) / 60

    best_pt = ROOT / "runs" / name / "weights" / "best.pt"
    best = YOLO(str(best_pt))

    val_r  = best.val(data=cfg_yaml, split="val",  workers=0, verbose=False, plots=False)
    test_r = best.val(data=cfg_yaml, split="test", workers=0, verbose=False, plots=False)

    row = {
        "experiment":    name,
        "val_mAP50":     round(float(val_r.box.map50),  4),
        "test_mAP50":    round(float(test_r.box.map50), 4),
        "test_mAP50_95": round(float(test_r.box.map),   4),
        "train_min":     round(train_mins, 1),
    }
    results.append(row)
    print(f"\n  ✔ {name}: val_mAP50={row['val_mAP50']}  "
          f"test_mAP50={row['test_mAP50']}  ({row['train_min']} min)\n")
    return row


def build_aug_splits(args):
    """
    Create augmented training split files (train_aug.txt = originals + aug copies).
    Also generates the augmented images if they don't exist yet.
    Requires: pip install albumentations opencv-python
    """
    try:
        import albumentations as A
        import cv2
    except ImportError:
        print("[!] albumentations not installed – skipping augmentation experiment.")
        print("    Run: pip install albumentations opencv-python")
        return False

    weather_aug = A.Compose([
        A.OneOf([
            A.RandomFog(fog_coef_range=(0.2, 0.6), p=1.0),
            A.RandomRain(brightness_coefficient=0.9, drop_width=1, blur_value=3, p=1.0),
            A.RandomSnow(snow_point_range=(0.1, 0.3), p=1.0),
        ], p=0.9),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.6),
        A.Blur(blur_limit=3, p=0.2),
    ])

    print("\nGenerating augmented images (run once) ...")
    made = 0
    for img_path in sorted(IMAGES.glob("*.jpg")):
        stem = img_path.stem
        if stem.endswith("__aug0"):
            continue
        aug_img_path = IMAGES / f"{stem}__aug0.jpg"
        aug_lbl_path = LABELS / f"{stem}__aug0.txt"
        if aug_img_path.exists():
            continue
        import cv2
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        aug = weather_aug(image=im)["image"]
        cv2.imwrite(str(aug_img_path), aug)
        shutil.copy(str(LABELS / f"{stem}.txt"), str(aug_lbl_path))
        made += 1

    print(f"  Created {made} augmented images.")

    # Build augmented split files + yamls for each held-out weather
    import yaml
    for held in ["fog", "rain", "sand", "snow"]:
        base = f"lowo_test-{held}"
        train_orig = (SPLITS / f"{base}_train.txt").read_text().splitlines()
        train_aug  = train_orig + [l.replace(".jpg", "__aug0.jpg") for l in train_orig if l.strip()]
        aug_train_txt = SPLITS / f"{base}_train_aug.txt"
        aug_train_txt.write_text("\n".join(train_aug) + "\n")

        cfg_path = CONFIGS / f"{base}.yaml"
        cfg = yaml.safe_load(cfg_path.read_text())
        cfg["train"] = f"splits/{base}_train_aug.txt"
        # path must point to local dataset_yolo (override Colab path)
        cfg["path"] = str(DATASET).replace("\\", "/")
        aug_yaml = CONFIGS / f"{base}_aug.yaml"
        aug_yaml.write_text(yaml.dump(cfg, sort_keys=False))

    return True


def fix_yaml_paths():
    """Rewrite yaml 'path' field to point at local dataset_yolo (not /content)."""
    import yaml
    for f in CONFIGS.glob("*.yaml"):
        if f.name.endswith("_aug.yaml"):
            continue  # built in build_aug_splits
        cfg = yaml.safe_load(f.read_text())
        cfg["path"] = str(DATASET).replace("\\", "/")
        f.write_text(yaml.dump(cfg, sort_keys=False))
    print("Updated yaml paths to local dataset_yolo path.")


def save_results(results: list):
    RESULTS_DIR.mkdir(exist_ok=True)
    csv_path = RESULTS_DIR / "summary.csv"
    if results:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nResults saved -> {csv_path}")

    # Summary table in console
    print(f"\n{'='*70}")
    print(f"  {'Experiment':<30} {'val_mAP50':>10} {'test_mAP50':>11} {'mins':>6}")
    print(f"  {'-'*30}  {'-'*9}  {'-'*10}  {'-'*5}")
    for r in results:
        print(f"  {r['experiment']:<30} {r['val_mAP50']:>10} {r['test_mAP50']:>11} {r['train_min']:>6}")
    print(f"{'='*70}\n")


def plot_results(results: list):
    """Bar chart comparing LOWO baseline vs augmented on unseen weather."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use("Agg")  # headless (safe on all systems)
    except ImportError:
        print("[!] matplotlib not installed – skipping chart.")
        return

    weathers = ["fog", "rain", "sand", "snow"]
    def find(exp): return next((r["test_mAP50"] for r in results if r["experiment"]==exp), 0)

    base = [find(f"lowo_{w}") for w in weathers]
    augd = [find(f"lowo_{w}_aug") for w in weathers]

    x = range(len(weathers)); wb = 0.38
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar([i-wb/2 for i in x], base, wb, label="LOWO (no aug)", color="#5B8FF9")
    b2 = ax.bar([i+wb/2 for i in x], augd, wb, label="LOWO + weather aug", color="#F6BD16")
    ax.set_xticks(list(x))
    ax.set_xticklabels([w.capitalize() for w in weathers], fontsize=12)
    ax.set_ylabel("mAP@50 on unseen weather", fontsize=11)
    ax.set_title("Cross-Weather Generalization\n(test = held-out weather, model never saw it during training)",
                 fontsize=12)
    ax.legend(fontsize=11); ax.grid(axis="y", alpha=0.3)

    # annotate bars
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x()+bar.get_width()/2, h+0.003, f"{h:.3f}",
                        ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    out = RESULTS_DIR / "cross_weather.png"
    plt.savefig(str(out), dpi=140)
    print(f"Chart saved -> {out}")


def main():
    args = parse_args()

    print("\n" + "="*60)
    print("  Cross-Weather Robust Road Object Detection")
    print("  Training on LOCAL CPU")
    print("="*60)
    print(f"  Model:   {args.model}")
    print(f"  Epochs:  {args.epochs}")
    print(f"  Batch:   {args.batch}")
    print(f"  Exp:     {args.exp}")

    # Fix yaml paths first (they were written for Colab /content/...)
    fix_yaml_paths()

    results = []
    RESULTS_DIR.mkdir(exist_ok=True)

    # ---- Experiment 1: Baseline ----
    if args.exp in ("all", "baseline"):
        run_experiment(str(CONFIGS / "mixed.yaml"), "baseline_mixed", args, results)
        save_results(results)

    # ---- Experiment 2: LOWO ----
    if args.exp in ("all", "lowo"):
        for held in ["fog", "rain", "sand", "snow"]:
            run_experiment(str(CONFIGS / f"lowo_test-{held}.yaml"),
                           f"lowo_{held}", args, results)
            save_results(results)

    # ---- Experiment 3: Augmented LOWO ----
    if args.exp in ("all", "aug"):
        ok = build_aug_splits(args)
        if ok:
            for held in ["fog", "rain", "sand", "snow"]:
                run_experiment(str(CONFIGS / f"lowo_test-{held}_aug.yaml"),
                               f"lowo_{held}_aug", args, results)
                save_results(results)

    save_results(results)
    if len(results) > 1:
        plot_results(results)

    print("\n✅  All done. Check results/ folder and runs/ folder for outputs.")


if __name__ == "__main__":
    main()
