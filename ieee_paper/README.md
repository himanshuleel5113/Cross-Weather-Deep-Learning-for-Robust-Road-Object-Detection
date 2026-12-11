# IEEE Research Paper — Cross-Weather Robust Road Object Detection

Complete IEEE conference paper with **all figures, result tables, confusion matrices, and flow diagrams embedded**. Everything needed is inside this folder — nothing else to upload.

```
ieee_paper/
├── main.tex              <- the paper (LaTeX, IEEE two-column format)
├── figures/              <- all 13 images used by the paper
└── README.md             <- this file
```

## How to get the PDF (Overleaf — recommended, 2 minutes)

1. **Zip this whole `ieee_paper` folder** (right-click → Send to → Compressed/zip folder).
2. Go to [overleaf.com](https://www.overleaf.com) → sign in → **New Project → Upload Project**.
3. Upload the zip. Overleaf keeps the `figures/` folder, so all images load automatically.
4. Open `main.tex`, set compiler to **pdfLaTeX** (Menu → Compiler), click **Recompile**.

That's it — the PDF builds with every figure in place. You will **not** be asked to upload images one by one, because they are already bundled in `figures/`.

> Tip: if you instead copy only the text of `main.tex` into a blank Overleaf project, the images will be missing. Upload the **whole folder/zip** so `figures/` comes along.

## Local compile (if you have MiKTeX / TeX Live)

```bash
cd ieee_paper
pdflatex main.tex
pdflatex main.tex   # run twice so figure/table references resolve
```

## Figures included (all from your Colab training outputs)

| File | Used for |
|------|----------|
| `pipeline.png`               | Fig. 1 — overall methodology flow diagram |
| `weather_dist.png`           | Weather distribution (images/boxes) |
| `class_dist.png`             | Class distribution (car = 82.3%) |
| `data_prep.png`              | Data preparation flow diagram |
| `yolo_arch.png`              | YOLO11-Nano architecture diagram |
| `experiments.png`            | Experimental design (9 runs) flow diagram |
| `baseline_results.png`       | Training curves over 40 epochs (loss + mAP) |
| `baseline_pr_curve.png`      | Precision-Recall curve |
| `baseline_confusion.png`     | Baseline normalized confusion matrix |
| `baseline_predictions.jpg`   | Qualitative detection results |
| `cross_weather_comparison.png` | LOWO vs LOWO+Aug test mAP@50 bar chart |
| `lowo_snow_confusion.png`    | Snow confusion matrix (no augmentation) |
| `lowo_snow_aug_confusion.png`| Snow confusion matrix (with augmentation) |

## Paper contents

- **Abstract + 8 keywords**
- **I. Introduction** — motivation, 4 contributions
- **II. Related Work** — adverse-weather detection, datasets, domain generalization, YOLO
- **III. Methodology** — DAWN dataset, YOLO11-Nano, LOWO protocol (with equation), augmentation
- **IV. Results** — 6 result tables + 7 figures: all 9 experiments, domain gap, augmentation effect
- **V. Discussion** — weather difficulty hierarchy, when augmentation helps/hurts, limitations
- **VI. Conclusion**
- **13 references** (IEEE style)

All numbers come directly from your `results.csv` and per-experiment Colab outputs.
