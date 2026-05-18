import os
import shutil
import random
from pathlib import Path

# ── CONFIG ──────────────────────────────────────────────
BASE = Path(r"D:\FCAI\Fourth Year\Graduation Project\Egyptian-Food-Detector\Data\labeled")
OUTPUT = Path(r"D:\FCAI\Fourth Year\Graduation Project\Egyptian-Food-Detector\Data\final_dataset")

BATCHES = [
    {"train": BASE / "train1", "yaml_classes": ['Bechamel', 'Eish_Baladi', 'Fattah', 'Kofta', 'Konafa', 'Molokhia', 'Qatayef', 'Roz_Bel_Laban', 'Taameya']},
    {"train": BASE / "train2", "yaml_classes": ['0', 'Baba_Ghanoush', 'Bamia', 'Basbousa', 'Batates_Frise', 'Bissara', 'Fasolya_Baida', 'Fasolya_Khudra', 'Fattoush', 'Feseekh', 'Fool', 'Gazar', 'Goulash', 'Hawawshi', 'Kebda', 'Koshary', 'Shakshuka', 'Umm_Ali']},
    {"train": BASE / "train3", "yaml_classes": ['Hamam', 'Kaware3', 'Kibbeh', 'Koromb', 'Kusa', 'Lahma', 'Mombar', 'Potato_Stew', 'Sabanekh', 'Sayadeya', 'Sogo2', 'Taboula', 'Tarb']},
]

# Fix typos + remove '0' class
CLASS_FIXES = {
    '0':          None,           # remove this class
    'Bassbousa':  'Basbousa',
    'Patato_Stew':'Potato_Stew',
    'Sabanegh':   'Sabanekh',
    'Taamia':     'Taameya',
}

SPLIT = {'train': 0.8, 'valid': 0.1, 'test': 0.1}
# ────────────────────────────────────────────────────────

# Build master class list (sorted alphabetically)
all_classes = set()
for batch in BATCHES:
    for cls in batch["yaml_classes"]:
        fixed = CLASS_FIXES.get(cls, cls)
        if fixed is not None:
            all_classes.add(fixed)

ALL_CLASSES = sorted(all_classes)
CLASS_TO_ID = {cls: i for i, cls in enumerate(ALL_CLASSES)}

print(f"Total classes: {len(ALL_CLASSES)}")
for i, cls in enumerate(ALL_CLASSES):
    print(f"  {i}: {cls}")

# Create output folders
for split in ['train', 'valid', 'test']:
    (OUTPUT / split / 'images').mkdir(parents=True, exist_ok=True)
    (OUTPUT / split / 'labels').mkdir(parents=True, exist_ok=True)

# Process each batch
total_saved = 0
total_skipped = 0

for batch_idx, batch in enumerate(BATCHES):
    train_img_dir = batch["train"] / "images"
    train_lbl_dir = batch["train"] / "labels"
    batch_classes  = batch["yaml_classes"]

    # Build old_id → new_id mapping for this batch
    id_map = {}
    for old_id, cls_name in enumerate(batch_classes):
        fixed_name = CLASS_FIXES.get(cls_name, cls_name)
        if fixed_name is None:
            id_map[old_id] = None  # skip this class
        else:
            id_map[old_id] = CLASS_TO_ID[fixed_name]

    print(f"\nBatch {batch_idx + 1}: {train_img_dir}")

    images = list(train_img_dir.glob("*.jpg")) + list(train_img_dir.glob("*.png"))
    random.shuffle(images)

    n = len(images)
    n_train = int(n * SPLIT['train'])
    n_valid = int(n * SPLIT['valid'])

    splits = (
        [('train', img) for img in images[:n_train]] +
        [('valid', img) for img in images[n_train:n_train + n_valid]] +
        [('test',  img) for img in images[n_train + n_valid:]]
    )

    for split, img_path in splits:
        lbl_path = train_lbl_dir / (img_path.stem + ".txt")

        if not lbl_path.exists():
            total_skipped += 1
            continue

        # Read and fix label
        new_lines = []
        with open(lbl_path) as f:
            lines = f.readlines()

        skip_image = False
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            old_id = int(parts[0])
            new_id = id_map.get(old_id)

            if new_id is None:
                skip_image = True
                break

            new_lines.append(f"{new_id} " + " ".join(parts[1:]))

        if skip_image or not new_lines:
            total_skipped += 1
            continue

        # Copy image
        dst_img = OUTPUT / split / "images" / img_path.name
        shutil.copy(img_path, dst_img)

        # Save fixed label
        dst_lbl = OUTPUT / split / "labels" / (img_path.stem + ".txt")
        with open(dst_lbl, "w") as f:
            f.write("\n".join(new_lines))

        total_saved += 1

print(f"\nDone! Saved: {total_saved} | Skipped: {total_skipped}")

# Count per split
for split in ['train', 'valid', 'test']:
    count = len(list((OUTPUT / split / 'images').glob("*")))
    print(f"  {split}: {count} images")

# Write data.yaml
yaml_content = f"""train: {OUTPUT}/train/images
val:   {OUTPUT}/valid/images
test:  {OUTPUT}/test/images

nc: {len(ALL_CLASSES)}

names:
"""
for cls in ALL_CLASSES:
    yaml_content += f"  - {cls}\n"

with open(OUTPUT / "data.yaml", "w") as f:
    f.write(yaml_content)

print(f"\ndata.yaml written with {len(ALL_CLASSES)} classes")
print(f"Dataset ready at: {OUTPUT}")