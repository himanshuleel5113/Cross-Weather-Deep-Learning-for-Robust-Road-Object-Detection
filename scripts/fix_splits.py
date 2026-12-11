"""
fix_splits.py
-------------
Rewrites all split .txt files to use ABSOLUTE paths (required by Ultralytics
when train:/val:/test: point to a .txt file rather than a folder).
Also rebuilds the 5 data.yaml files to match.

Run once:  python scripts/fix_splits.py
"""
from pathlib import Path
import yaml

ROOT   = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset_yolo"
SPLITS  = DATASET / "splits"
CONFIGS = ROOT / "configs"

def fix():
    txt_files = list(SPLITS.glob("*.txt"))
    print(f"Fixing {len(txt_files)} split files ...")
    for txt in txt_files:
        lines = txt.read_text().splitlines()
        abs_lines = []
        for l in lines:
            l = l.strip()
            if not l:
                continue
            # e.g. "images/fog_foggy-001.jpg"  →  full absolute path
            abs_path = (DATASET / l).resolve()
            abs_lines.append(str(abs_path))
        txt.write_text("\n".join(abs_lines) + "\n")
        missing = sum(1 for p in abs_lines if not Path(p).exists())
        print(f"  {txt.name}: {len(abs_lines)} lines, {missing} missing")

    # Rebuild YAMLs: path stays as dataset root, train/val/test now absolute .txt paths
    yaml_files = list(CONFIGS.glob("*.yaml"))
    print(f"\nRebuilding {len(yaml_files)} yaml configs ...")
    for yf in yaml_files:
        cfg = yaml.safe_load(yf.read_text())
        cfg["path"] = str(DATASET).replace("\\", "/")
        # train/val/test: make them absolute paths to the .txt files
        for key in ("train", "val", "test"):
            rel = cfg.get(key, "")
            abs_txt = str((DATASET / rel).resolve()).replace("\\", "/")
            cfg[key] = abs_txt
        yf.write_text(yaml.dump(cfg, sort_keys=False, allow_unicode=True))
        print(f"  {yf.name}: OK")

    print("\nDone. Re-run: python scripts/train_local.py --epochs 5 --exp baseline")

if __name__ == "__main__":
    fix()
