#!/usr/bin/env python3
"""
Fix duplicated TWO-WORD class names
Changes: 35_Batates_Frise_Batates_Frise_001.jpg → 35_Batates_Frise_001.jpg
"""

import os
from pathlib import Path

DATASET_DIR = Path("D:/FCAI/Fourth Year/Graduation Project/Egyptian-Food-Detector/Data/processed/Egyption_Dataset")

def fix_two_word_filename(filename):
    """
    Fix duplicated two-word class names
    Examples:
        35_Batates_Frise_Batates_Frise_001.jpg → 35_Batates_Frise_001.jpg
        36_Potato_Stew_Potato_Stew_003.jpg → 36_Potato_Stew_003.jpg
        37_Fasolya_Baida_Fasolya_Baida_014.jpg → 37_Fasolya_Baida_014.jpg
    """
    if not filename.endswith('.jpg'):
        return filename

    # Remove .jpg and split by underscore
    name_part = filename[:-4]  # Remove .jpg
    parts = name_part.split('_')

    # For two-word names: ID + Word1 + Word2 + Word1 + Word2 + counter
    # Pattern: [ID, Word1, Word2, Word1, Word2, counter]
    if len(parts) >= 6:
        # Check if first word matches (parts[1] == parts[3])
        # AND second word matches (parts[2] == parts[4])
        if parts[1] == parts[3] and parts[2] == parts[4]:
            # Reconstruct: ID + Word1 + Word2 + counter
            new_name = f"{parts[0]}_{parts[1]}_{parts[2]}_{parts[5]}.jpg"
            return new_name

    # Also check for single-word duplication (fallback)
    if len(parts) >= 4:
        if parts[1] == parts[2]:
            new_name = f"{parts[0]}_{parts[1]}_{parts[3]}.jpg"
            return new_name

    return filename

def process_split(split_name):
    """Process one split folder"""
    print(f"\n{'='*70}")
    print(f"📂 Processing: {split_name}")
    print(f"{'='*70}")

    img_dir = DATASET_DIR / split_name / 'images'
    lbl_dir = DATASET_DIR / split_name / 'labels'

    if not img_dir.exists():
        print(f"⚠️  Folder not found")
        return 0

    images = list(img_dir.glob('*.jpg'))
    print(f"Found {len(images)} images")

    renamed = 0
    examples = []

    for img_path in sorted(images):
        old_name = img_path.name
        new_name = fix_two_word_filename(old_name)

        if old_name == new_name:
            continue

        # Collect examples
        if len(examples) < 5:
            examples.append(f"{old_name} → {new_name}")

        # Rename image
        new_img_path = img_dir / new_name
        img_path.rename(new_img_path)

        # Rename label
        old_lbl = lbl_dir / f"{old_name[:-4]}.txt"
        new_lbl = lbl_dir / f"{new_name[:-4]}.txt"

        if old_lbl.exists():
            old_lbl.rename(new_lbl)

        renamed += 1

    # Show examples
    if examples:
        print("\n📝 Examples:")
        for ex in examples:
            print(f"   {ex}")

    print(f"\n✅ Renamed: {renamed} files")
    return renamed

def main():
    print("=" * 70)
    print("🔄 FIXING TWO-WORD CLASS NAMES")
    print("=" * 70)
    print(f"\nDataset: {DATASET_DIR}")
    print(f"Pattern: ID_Word1_Word2_Word1_Word2_counter → ID_Word1_Word2_counter")

    if not DATASET_DIR.exists():
        print(f"\n❌ ERROR: Dataset not found")
        return

    total = 0
    for split in ['train', 'valid', 'test']:
        total += process_split(split)

    print("\n" + "=" * 70)
    print("🎉 COMPLETE!")
    print("=" * 70)
    print(f"\nTotal renamed: {total} files")
    print(f"\n✅ All files now have clean names!")

if __name__ == '__main__':
    main()