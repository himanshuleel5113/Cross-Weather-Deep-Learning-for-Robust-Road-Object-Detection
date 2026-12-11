"""
derive_classes.py
------------------
The DAWN YOLO labels use numeric class IDs (0..N) but ship WITHOUT a classes/
names file, so we don't know which ID means 'car', 'person', etc.

Luckily every image also has a PASCAL VOC .xml whose <object><name> strings are
the human-readable classes, listed in the SAME ORDER as the lines in the YOLO
.txt. So we can recover the mapping by pairing them line-by-line across the
whole dataset.

Output:
  configs/classes.json   -> {"names": {id: name, ...}, "stats": {...}}

Run:  python scripts/derive_classes.py
"""

import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEATHERS = ["Fog", "Rain", "Sand", "Snow"]


def voc_names_in_order(xml_path: Path):
    """Return the list of <object><name> strings in file order."""
    root = ET.parse(xml_path).getroot()
    return [obj.findtext("name", default="").strip() for obj in root.findall("object")]


def yolo_ids_in_order(txt_path: Path):
    """Return the list of class IDs (first column) in file order."""
    ids = []
    for line in txt_path.read_text().splitlines():
        line = line.strip()
        if line:
            ids.append(int(float(line.split()[0])))
    return ids


def main():
    # id -> Counter(name -> times seen); lets us detect inconsistent mappings
    id_to_names = defaultdict(Counter)
    per_weather_boxes = defaultdict(int)
    per_weather_imgs = defaultdict(int)
    mismatches = []

    for w in WEATHERS:
        voc_dir = ROOT / w / f"{w}_PASCAL_VOC"
        yolo_dir = ROOT / w / f"{w}_YOLO_darknet"
        if not voc_dir.is_dir() or not yolo_dir.is_dir():
            print(f"  [skip] {w}: missing VOC or YOLO folder")
            continue

        for xml_path in sorted(voc_dir.glob("*.xml")):
            txt_path = yolo_dir / f"{xml_path.stem}.txt"
            if not txt_path.exists():
                continue
            names = voc_names_in_order(xml_path)
            ids = yolo_ids_in_order(txt_path)
            per_weather_imgs[w] += 1
            per_weather_boxes[w] += len(ids)

            if len(names) != len(ids):
                mismatches.append((w, xml_path.name, len(names), len(ids)))
                continue  # can't safely pair this one
            for cid, name in zip(ids, names):
                id_to_names[cid][name] += 1

    # Resolve each id to its most common name (should be unambiguous)
    names_map = {}
    ambiguous = {}
    for cid, counter in sorted(id_to_names.items()):
        best_name, best_n = counter.most_common(1)[0]
        names_map[cid] = best_name
        if len(counter) > 1:
            ambiguous[cid] = dict(counter)

    total_boxes = sum(sum(c.values()) for c in id_to_names.values())

    # ---- Report ----
    print("\n================  CLASS MAPPING (derived)  ================")
    for cid in sorted(names_map):
        n = sum(id_to_names[cid].values())
        pct = 100 * n / total_boxes if total_boxes else 0
        print(f"  id {cid:>2} -> {names_map[cid]:<12}  {n:>5} boxes ({pct:4.1f}%)")

    print("\n================  PER-WEATHER  ================")
    for w in WEATHERS:
        print(f"  {w:<5}: {per_weather_imgs[w]:>4} images, {per_weather_boxes[w]:>5} boxes")

    if ambiguous:
        print("\n[!] Ambiguous ids (an id mapped to >1 name):")
        for cid, d in ambiguous.items():
            print(f"    id {cid}: {d}")
    if mismatches:
        print(f"\n[!] {len(mismatches)} files where VOC object count != YOLO line count (skipped):")
        for m in mismatches[:10]:
            print(f"    {m}")

    # ---- Save ----
    # Build a contiguous 0..K-1 remap so training has no gaps (ids 0 and 5 are unused).
    sorted_ids = sorted(names_map)
    contiguous = {old: new for new, old in enumerate(sorted_ids)}
    out = {
        "raw_names": {str(k): v for k, v in names_map.items()},
        "raw_to_contiguous": {str(k): v for k, v in contiguous.items()},
        "names": [names_map[old] for old in sorted_ids],  # index = new contiguous id
        "counts_raw": {str(k): sum(id_to_names[k].values()) for k in sorted_ids},
        "per_weather_images": dict(per_weather_imgs),
        "per_weather_boxes": dict(per_weather_boxes),
        "total_boxes": total_boxes,
    }
    out_path = ROOT / "configs" / "classes.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path.relative_to(ROOT)}")
    print(f"Final class list ({len(out['names'])}): {out['names']}")


if __name__ == "__main__":
    main()
