"""
Step 1: Remove noise, bad images, and duplicates
Input: Data/processed/new_15/CLASS_NAME/images/
Output: Cleaned dataset with duplicates removed
"""

import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import shutil
import hashlib

BASE_DIR = Path('Data/processed/new_15')
OUTPUT_DIR = Path('Data/processed/new_15_cleaned')


def get_image_hash(image_path):
    """Get perceptual hash of image for duplicate detection"""
    try:
        with Image.open(image_path) as img:
            # Resize to small size for hash comparison
            img = img.convert('L').resize((16, 16), Image.Resampling.LANCZOS)
            pixels = list(img.getdata())
            avg = sum(pixels) / len(pixels)
            bits = ''.join('1' if p > avg else '0' for p in pixels)
            return hex(int(bits, 2))[2:]
    except:
        return None


def is_duplicate(img_path, existing_hashes, threshold=5):
    """Check if image is similar to existing ones"""
    img_hash = get_image_hash(img_path)
    if not img_hash:
        return True

    for existing_hash in existing_hashes:
        # Hamming distance
        diff = sum(c1 != c2 for c1, c2 in zip(img_hash, existing_hash))
        if diff <= threshold:
            return True

    return False


def clean_class(class_name):
    """Clean one class: remove bad images and duplicates"""
    print(f"\n[{class_name}] Cleaning...")

    src_img = BASE_DIR / class_name / 'images'
    src_lbl = BASE_DIR / class_name / 'labels'
    dst_img = OUTPUT_DIR / class_name / 'images'
    dst_lbl = OUTPUT_DIR / class_name / 'labels'

    if not src_img.exists():
        print(f"  ⚠ Source not found")
        return 0

    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    images = list(src_img.glob('*.jpg')) + list(src_img.glob('*.png'))
    print(f"  Found: {len(images)} images")

    # Step 1: Remove bad images (corrupted, too small)
    good_images = []
    for img_path in images:
        try:
            # Check with PIL
            with Image.open(img_path) as img:
                w, h = img.size
                if w < 200 or h < 200:
                    continue
                if w / h > 4 or h / w > 4:  # Extreme aspect ratio
                    continue

            # Check with OpenCV
            img_cv = cv2.imread(str(img_path))
            if img_cv is None:
                continue

            good_images.append(img_path)

        except Exception as e:
            continue

    print(f"  After quality check: {len(good_images)}")

    # Step 2: Remove duplicates
    unique_images = []
    hashes = []

    for img_path in good_images:
        if not is_duplicate(img_path, hashes):
            unique_images.append(img_path)
            img_hash = get_image_hash(img_path)
            if img_hash:
                hashes.append(img_hash)

    print(f"  After deduplication: {len(unique_images)}")

    # Copy unique images and their labels
    for i, img_path in enumerate(unique_images):
        new_name = f"{class_name}_{i:03d}.jpg"

        # Convert to jpg if needed
        with Image.open(img_path) as img:
            img = img.convert('RGB')
            img.save(dst_img / new_name, 'JPEG')

        # Copy label
        lbl_src = src_lbl / f"{img_path.stem}.txt"
        lbl_dst = dst_lbl / f"{new_name.replace('.jpg', '.txt')}"

        if lbl_src.exists():
            shutil.copy(lbl_src, lbl_dst)
        else:
            # Create default label
            class_id = int(class_name.split('_')[0]) if '_' in class_name else 0
            with open(lbl_dst, 'w') as f:
                f.write(f"{class_id} 0.5 0.5 0.9 0.9\n")

    return len(unique_images)


def main():
    print("=" * 70)
    print("STEP 1: Cleaning and Deduplicating")
    print("=" * 70)

    total = 0

    # Process all classes
    for class_dir in sorted(BASE_DIR.iterdir()):
        if class_dir.is_dir():
            count = clean_class(class_dir.name)
            total += count

    print(f"\n{'=' * 70}")
    print(f"Complete! Total unique images: {total}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()