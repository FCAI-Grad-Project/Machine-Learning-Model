#!/usr/bin/env python3
"""
Merge New_data classes into final_dataset.

For each new class:
  - Pool all images+labels from train/valid/test subfolders
  - Filter empty/invalid labels
  - Sample up to 100 valid pairs (random, reproducible)
  - Rename images as ClassName_N.jpg (N=1..100)
  - Convert polygon labels to bounding boxes if needed
  - Remap class indices to new combined class indices (39-44)
  - Split 70/20/10 and copy to final_dataset
  - Update data.yaml with new class names
"""

import shutil
import random
from pathlib import Path

BASE_DIR = Path(r"D:\FCAI\Fourth Year\Graduation Project\Egyptian-Food-Detector\Data")
NEW_DATA_DIR = BASE_DIR / "New_data"
DATASET_DIR = BASE_DIR / "final_dataset"
YAML_FILE = DATASET_DIR / "data.yaml"
RANDOM_SEED = 42
MAX_IMAGES = 100

# folder_name -> (clean_name_for_files, new_class_index)
# Existing 39 classes occupy indices 0-38
NEW_CLASSES = [
    ("Boiled eggs",   "Boiled_Eggs",   39),
    ("Cucumber",      "Cucumber",      40),
    ("Fried Chicken", "Fried_Chicken", 41),
    ("Fried Egg",     "Fried_Egg",     42),
    ("Rice",          "Rice",          43),
    ("Tomato",        "Tomato",        44),
]


def polygon_to_bbox(coords_floats):
    """Convert flat list of polygon vertices [x0,y0,x1,y1,...] to cx,cy,w,h."""
    xs = coords_floats[0::2]
    ys = coords_floats[1::2]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    cx = (xmin + xmax) / 2
    cy = (ymin + ymax) / 2
    w = xmax - xmin
    h = ymax - ymin
    return cx, cy, w, h


def process_label(label_path, new_class_idx, merge_all_classes=False):
    """
    Read a label file, remap class index, convert polygon to bbox if needed.
    Returns updated label string, or None if label is empty/invalid.
    merge_all_classes=True maps any class index in the file to new_class_idx (for Cucumber).
    """
    try:
        content = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None
    if not content:
        return None

    out_lines = []
    for raw in content.splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue

        # Polygon segmentation -> bounding box
        if len(parts) > 5:
            coords = list(map(float, parts[1:]))
            if len(coords) % 2 != 0:
                coords = coords[:-1]  # drop trailing odd value
            if len(coords) < 4:
                continue
            cx, cy, w, h = polygon_to_bbox(coords)
        else:
            cx, cy, w, h = map(float, parts[1:5])

        cx = max(0.001, min(0.999, cx))
        cy = max(0.001, min(0.999, cy))
        w  = max(0.001, min(0.998, w))
        h  = max(0.001, min(0.998, h))

        out_lines.append(f"{new_class_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    return "\n".join(out_lines) if out_lines else None


def collect_pairs(cls_folder):
    """Return list of (image_path, label_path) for all splits combined."""
    pairs = []
    for split in ("train", "valid", "test"):
        img_dir = cls_folder / split / "images"
        lbl_dir = cls_folder / split / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            continue
        imgs = {p.stem: p for p in img_dir.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
        lbls = {p.stem: p for p in lbl_dir.iterdir() if p.suffix == ".txt"}
        for stem in set(imgs) & set(lbls):
            pairs.append((imgs[stem], lbls[stem]))
    return pairs


def update_yaml(yaml_path, new_class_names):
    """Append new class names to data.yaml preserving original formatting."""
    backup = yaml_path.parent / "data_backup.yaml"
    if not backup.exists():
        shutil.copy2(yaml_path, backup)
        print(f"  Backed up data.yaml -> data_backup.yaml")

    text = yaml_path.read_text()

    # Update nc count
    existing_nc = int(
        [l for l in text.splitlines() if l.strip().startswith("nc:")][0]
        .split(":")[1]
    )
    new_nc = existing_nc + len(new_class_names)
    text = text.replace(f"nc: {existing_nc}", f"nc: {new_nc}")

    # Append new class names after existing list
    extra = "\n".join(f"  - {name}" for name in new_class_names)
    text = text.rstrip() + "\n" + extra + "\n"

    yaml_path.write_text(text)
    print(f"  data.yaml updated: {existing_nc} -> {new_nc} classes")


def main():
    rng = random.Random(RANDOM_SEED)
    added_names = []

    for folder_name, clean_name, new_idx in NEW_CLASSES:
        cls_folder = NEW_DATA_DIR / folder_name
        if not cls_folder.exists():
            print(f"[SKIP] {folder_name} -- folder not found")
            continue

        print(f"\n{'='*55}")
        print(f"Processing: {folder_name}  ->  {clean_name}  (class {new_idx})")

        merge_all = (folder_name == "Cucumber")

        # Collect and filter valid pairs
        raw_pairs = collect_pairs(cls_folder)
        valid = []
        for img_path, lbl_path in raw_pairs:
            label_str = process_label(lbl_path, new_idx, merge_all_classes=merge_all)
            if label_str is not None:
                valid.append((img_path, label_str))

        print(f"  Pooled: {len(raw_pairs)} pairs  |  valid after filtering: {len(valid)}")

        if not valid:
            print("  [SKIP] No valid pairs found.")
            continue

        # Sample up to MAX_IMAGES
        if len(valid) > MAX_IMAGES:
            valid = rng.sample(valid, MAX_IMAGES)

        rng.shuffle(valid)
        n = len(valid)

        # 70/20/10 split
        n_train = round(n * 0.70)
        n_valid = round(n * 0.20)
        n_test  = n - n_train - n_valid

        print(f"  Split -> train:{n_train}  valid:{n_valid}  test:{n_test}  (total:{n})")

        split_items = (
            [("train", pair) for pair in valid[:n_train]] +
            [("valid", pair) for pair in valid[n_train:n_train + n_valid]] +
            [("test",  pair) for pair in valid[n_train + n_valid:]]
        )

        for global_i, (split, (img_path, label_str)) in enumerate(split_items, start=1):
            new_stem = f"{clean_name}_{global_i}"
            dst_img = DATASET_DIR / split / "images" / f"{new_stem}.jpg"
            dst_lbl = DATASET_DIR / split / "labels" / f"{new_stem}.txt"

            dst_img.parent.mkdir(parents=True, exist_ok=True)
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)

            shutil.copy2(img_path, dst_img)
            dst_lbl.write_text(label_str + "\n")

        print(f"  Done -- {clean_name}_1.jpg ... {clean_name}_{n}.jpg")
        added_names.append(clean_name)

    if added_names:
        print(f"\n{'='*55}")
        update_yaml(YAML_FILE, added_names)
        print(f"\nAll done. Added classes: {added_names}")
    else:
        print("\nNo classes were merged.")


if __name__ == "__main__":
    main()