import os
from pathlib import Path

# Set to your main dataset folder
DATASET_ROOT = r"D:\FCAI\Fourth Year\Graduation Project\Egyptian-Food-Detector\Data\processed\new_15_cleaned"

renamed = 0

for class_folder in Path(DATASET_ROOT).iterdir():
    if not class_folder.is_dir():
        continue

    class_name = class_folder.name  # e.g. "Baba_Ghanoush"
    images_folder = class_folder / "images"

    # Handle both with and without /images subfolder
    target_folder = images_folder if images_folder.exists() else class_folder

    images = sorted([
        f for f in target_folder.iterdir()
        if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.jfif')
    ])


    for seq_num, img_path in enumerate(images, start=1):
        # Extract id (last number before extension)
        # e.g. Baba_Ghanoush_001_1.jpg → id = 1
        parts = img_path.stem.split("_")
        img_id = parts[0]  # last part = id

        # New name: id_classname_sequentialnumber.jpg
        new_name = f"{img_id}_{class_name}_{seq_num:03d}.jpg"
        new_path = target_folder / new_name

        img_path.rename(new_path)
        renamed += 1
        print(f"{img_path.name} → {new_name}")

    print(f"✅ {class_name}: {len(images)} files renamed\n")

print(f"Total renamed: {renamed}")