# Cross-Weather Deep Learning for Robust Road Object Detection

A controlled **Leave-One-Weather-Out (LOWO)** domain generalization study evaluating **YOLO11-Nano** across adverse driving conditions (**Fog, Rain, Sand, Snow**) on the **DAWN** dataset, paired with an interactive Flask inference studio UI, CLI demo, Google Colab training notebook, and IEEE conference paper.

![Cross-Weather Generalization Comparison](cross_weather.png)

---

## Key Research Question & Findings

Object detectors trained on clear or familiar weather suffer severe **domain shift** when deployed under unseen weather conditions. Rather than only training a single mixed model, this project measures out-of-domain generalization across 9 experiments:

1. **Baseline (Mixed):** Train and evaluate on a stratified 70/15/15 split across all four weather domains (`test mAP@50 = 0.5852`).
2. **Leave-One-Weather-Out (LOWO × 4):** Train on 3 weather conditions, validate in-domain, and evaluate zero-shot on the **unseen 4th weather**.
3. **Weather Augmentation (LOWO + Aug × 4):** Augment training splits with Albumentations synthetic weather effects (`RandomFog`, `RandomRain`, `RandomSnow`, brightness/contrast, blur) while keeping unseen test splits completely untouched.

### Experimental Results (`results.csv`)

All 9 runs trained with **YOLO11-Nano** (`yolo11n.pt`, 40 epochs, `imgsz=640`, `batch=16`, `seed=42`).

| Experiment | Val mAP@50 | Test mAP@50 | Test mAP@50-95 |
|---|---:|---:|---:|
| `baseline_mixed` | 0.5719 | **0.5852** | **0.3756** |
| `lowo_fog` | 0.7100 | 0.5135 | 0.3009 |
| `lowo_fog_aug` | 0.6708 | 0.4828 | 0.2892 |
| `lowo_rain` | 0.6586 | 0.5708 | 0.3196 |
| `lowo_rain_aug` | 0.6304 | 0.5157 | 0.2953 |
| `lowo_sand` | 0.7257 | 0.4072 | 0.2504 |
| `lowo_sand_aug` | 0.7513 | 0.4126 | 0.2565 |
| `lowo_snow` | 0.6966 | 0.3538 | 0.2243 |
| `lowo_snow_aug` | 0.6787 | **0.4523** | **0.3130** |

**Key takeaways:**
- **Snow causes the largest domain gap:** Zero-shot accuracy drops **39.5%** relative to baseline (`0.5852 → 0.3538`).
- **Synthetic weather augmentation strongly helps snow:** `lowo_snow_aug` recovers test mAP@50 from `0.3538` to `0.4523` (**+27.8% relative gain**).
- **In-domain validation can mislead:** LOWO models achieve `0.66–0.75` validation mAP@50 on seen weathers while dropping sharply on unseen domains.

---

## Dataset Overview (DAWN)

The **DAWN** (Detection in Adverse Weather Nature) dataset contains **1,027** real adverse-weather road images and **7,846** annotated bounding boxes:

| Weather | Images | Boxes |
|---|---:|---:|
| Fog | 300 | 1,951 |
| Rain | 200 | 1,588 |
| Sand | 323 | 2,235 |
| Snow | 204 | 2,072 |
| **Total** | **1,027** | **7,846** |

**7 Classes** (mapped from PASCAL VOC XMLs + YOLO Darknet labels via `scripts/derive_classes.py`):
`person` (477), `bicycle` (26), `car` (6,454), `motorcycle` (81), `bus` (161), `train` (1), `truck` (646).

---

## Repository Structure

```text
├── run_ui.py                    # Launcher for the Cross-Weather Object Detection Studio web app
├── start_ui.bat                 # Windows double-click launcher for the Studio UI
├── demo.py                      # Visual + CLI inference demo and metrics summary
├── results.csv                  # Consolidated metrics across all 9 experiments
├── cross_weather.png            # LOWO vs. LOWO+Aug comparison bar chart
├── requirements.txt             # Python dependencies
├── colab/
│   └── train_cross_weather.ipynb # End-to-end Google Colab T4 GPU training notebook
├── configs/
│   ├── classes.json             # Recovered class mapping and dataset statistics
│   ├── mixed.yaml               # Mixed baseline YOLO data config
│   └── lowo_test-*.yaml         # Leave-One-Weather-Out YOLO data configs
├── scripts/
│   ├── derive_classes.py        # Recovers class names from DAWN PASCAL-VOC XML annotations
│   ├── build_dataset.py         # Builds unified YOLO pool, splits, and data YAMLs
│   ├── fix_splits.py            # Rewrites split paths to absolute paths for local training
│   └── train_local.py           # Optional CPU training script for local experiments
├── ui/
│   ├── app.py                   # Flask backend (inference, A/B compare, weather simulator, artifacts)
│   ├── templates/index.html     # Studio frontend interface
│   └── static/                  # CSS and JS assets
├── cross_weather_outputs/       # Trained YOLO11-Nano best.pt weights and Ultralytics eval charts (9 runs)
├── demo_output/                 # Sample annotated detections, grid, and comparison visuals
└── ieee_paper/
    ├── main.tex                 # IEEE conference paper (LaTeX)
    ├── figures/                 # Paper figures
    └── README.md                # Compilation guide (Overleaf / pdflatex)
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the Web Studio UI

All 9 trained `best.pt` checkpoints and evaluation curves are included in `cross_weather_outputs/`, so you can start the web UI immediately and test predictions on uploaded road images or inspect training curves:

```bash
python run_ui.py
```

Or on Windows, double-click `start_ui.bat`, then open `http://127.0.0.1:5000`.

### 3. Prepare the DAWN Dataset (Optional — for Driving Clips, `demo.py`, or Re-training)

Raw DAWN dataset images (`Fog/`, `Rain/`, `Sand/`, `Snow/`) and generated `dataset_yolo/` files are excluded from Git to keep the repository lightweight. To enable DAWN sample browsing, driving clip playback in the UI, or `demo.py`:

1. Download the DAWN dataset and place `Fog/`, `Rain/`, `Sand/`, and `Snow/` folders in the repository root.
2. Build the unified YOLO dataset and split configurations:
   ```bash
   python scripts/derive_classes.py
   python scripts/build_dataset.py
   ```
3. Run the CLI visual demo:
   ```bash
   python demo.py
   ```

### 4. Re-train on Google Colab (T4 GPU)

1. Zip `dataset_yolo/` and `configs/` into `dataset_yolo.zip` and upload to Google Drive.
2. Open `colab/train_cross_weather.ipynb` in Google Colab with a **T4 GPU** runtime and run all cells.

### 5. Compile the IEEE Paper

See [`ieee_paper/README.md`](ieee_paper/README.md) for instructions on building `ieee_paper/main.tex` with Overleaf or local `pdflatex`.
