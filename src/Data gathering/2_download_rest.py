"""
Organize manually downloaded images and create labels
Place your downloaded images in: downloads/Bechamel/, downloads/Fattah/, etc.
"""

import shutil
from pathlib import Path
import random

# Your 15 new classes
CLASSES = {
    5: 'Bechamel', 6: 'Fattah', 7: 'Hawawshi', 8: 'Kebda', 9: 'Waraket_Lahma',
    10: 'Fool', 11: 'Baba_Ghanoush', 12: 'Hummus', 13: 'Shakshuka',
    14: 'Konafa', 15: 'Umm_Ali', 16: 'Basbousa', 17: 'Qatayef',
    18: 'Eish_Baladi', 19: 'Roz_Bel_Laban'
}

SOURCE_DIR = Path('downloads')  # Where you saved browser downloads
OUTPUT_DIR = Path('../Data/processed/new_15')


def organize_class(class_id, class_name):
    """Organize one class: keep 100 images, create labels"""
    print(f"\n[{class_id}] {class_name}")

    src = SOURCE_DIR / class_name
    dst_img = OUTPUT_DIR / class_name / 'images'
    dst_lbl = OUTPUT_DIR / class_name / 'labels'

    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    # Get all images
    images = list(src.glob('*.jpg')) + list(src.glob('*.png')) + list(src.glob('*.jpeg'))
    print(f"  Found: {len(images)} images")

    if len(images) == 0:
        print(f"  ⚠ No images! Download to: downloads/{class_name}/")
        return 0

    # Select 100 (or all if less)
    if len(images) > 100:
        images = random.sample(images, 100)
        print(f"  Selected: 100")
    else:
        print(f"  Keeping all: {len(images)}")

    # Copy and rename
    for i, img in enumerate(images):
        new_name = f"{class_name}_{i:03d}.jpg"
        shutil.copy(img, dst_img / new_name)

        # Create label
        with open(dst_lbl / f"{class_name}_{i:03d}.txt", 'w') as f:
            f.write(f"{class_id} 0.5 0.5 0.9 0.9\n")

    return len(images)


def main():
    print("=" * 60)
    print("ORGANIZE DOWNLOADED IMAGES")
    print("=" * 60)
    print("1. Download images using browser to: downloads/ClassName/")
    print("2. Run this script to organize and create labels")
    print("=" * 60)

    total = 0
    for class_id, class_name in CLASSES.items():
        count = organize_class(class_id, class_name)
        total += count

    print(f"\n{'=' * 60}")
    print(f"Total organized: {total} images")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()