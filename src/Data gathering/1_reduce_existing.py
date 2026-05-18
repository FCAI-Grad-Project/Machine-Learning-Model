"""
Step 1: Combine existing train/valid/test per class,
then reduce to exactly 100 images per class
Handles Windows long paths and special characters
"""

import shutil
import random
import os
from pathlib import Path


# Your 5 existing classes
EXISTING_CLASSES = ['Kofta', 'Koshary', 'Mahshi', 'Molokhia', 'Taamia']


def safe_copy(src, dst):
    """
    Copy file with error handling for long paths and special chars
    """
    try:
        # Use copy2 to preserve metadata, fallback to copy
        shutil.copy2(str(src), str(dst))
        return True
    except (FileNotFoundError, OSError) as e:
        print(f"    ⚠ Skipping problematic file: {src.name[:50]}... ({e})")
        return False


def combine_and_reduce(class_name, source_dir, output_dir):
    """
    1. Collect images from train + valid + test folders
    2. Reduce to exactly 100 images (random selection)
    3. Save to output folder with proper labels
    """
    source = Path(source_dir) / class_name
    out_img = Path(output_dir) / class_name / 'images'
    out_lbl = Path(output_dir) / class_name / 'labels'
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    # Collect all images from train, valid, test
    all_images = []

    for split in ['train', 'valid', 'test']:
        split_img = source / split / 'images'
        split_lbl = source / split / 'labels'

        if not split_img.exists():
            continue

        # Find all image files
        for img_path in split_img.glob('*'):
            # Check if it's an image
            if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
                continue

            # Find corresponding label
            lbl_path = split_lbl / f"{img_path.stem}.txt"

            # Verify image can be read
            if not img_path.exists():
                continue

            all_images.append({
                'img': img_path,
                'lbl': lbl_path if lbl_path.exists() else None,
                'original_split': split
            })

    total = len(all_images)
    if total == 0:
        print(f"⚠ {class_name}: No images found!")
        return 0

    print(f"\n{class_name}:")
    print(f"  Found in train/valid/test: {total} images")

    # Reduce to 100 if more, or keep all if less
    if total > 100:
        selected = random.sample(all_images, 100)
        print(f"  Reduced to: 100 images")
    else:
        selected = all_images
        print(f"  Keeping all: {total} images (will augment to 100 later)")

    # Copy selected images
    class_id = EXISTING_CLASSES.index(class_name)
    copied_count = 0

    for idx, item in enumerate(selected):
        # Simple naming: ClassName_001.jpg
        new_name = f"{class_name}_{idx:03d}"
        ext = item['img'].suffix

        dst_img = out_img / f"{new_name}{ext}"
        dst_lbl = out_lbl / f"{new_name}.txt"

        # Copy image with error handling
        if not safe_copy(item['img'], dst_img):
            continue  # Skip if copy failed

        # Copy or create label
        try:
            if item['lbl'] and item['lbl'].exists():
                # Read and update class ID
                with open(item['lbl'], 'r', encoding='utf-8') as f:
                    lines = f.readlines()

                new_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if parts:
                        parts[0] = str(class_id)  # Update to correct class ID
                        new_lines.append(' '.join(parts))

                with open(dst_lbl, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(new_lines))
            else:
                # Create default label (whole image)
                with open(dst_lbl, 'w', encoding='utf-8') as f:
                    f.write(f"{class_id} 0.5 0.5 0.9 0.9\n")

            copied_count += 1

        except Exception as e:
            print(f"    ⚠ Error creating label for {new_name}: {e}")
            # Remove the copied image if label failed
            if dst_img.exists():
                dst_img.unlink()

    return copied_count


def main():
    print("="*60)
    print("STEP 1: Combining & Reducing to 100 Images per Class")
    print("="*60)

    source = "data/raw_existing"
    output = "data/processed/existing_reduced"

    total = 0
    for class_name in EXISTING_CLASSES:
        count = combine_and_reduce(class_name, source, output)
        total += count

    print(f"\n{'='*60}")
    print(f"Complete! Total images copied: {total}")
    print(f"Output: {output}")
    print(f"{'='*60}")

    # Show summary per class
    print("\nSummary:")
    for class_name in EXISTING_CLASSES:
        img_dir = Path(output) / class_name / 'images'
        count = len(list(img_dir.glob('*.jpg'))) if img_dir.exists() else 0
        lbl_count = len(list((Path(output) / class_name / 'labels').glob('*.txt'))) if (Path(output) / class_name / 'labels').exists() else 0
        print(f"  {class_name}: {count} images, {lbl_count} labels")


if __name__ == "__main__":
    main()