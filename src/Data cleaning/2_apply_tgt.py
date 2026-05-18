"""
Step 2: Apply TGT (Targeted Geometric Transformations)
Balance all classes to exactly 100 images
"""

import cv2
import numpy as np
import random
from pathlib import Path
from PIL import Image

INPUT_DIR = Path('Data/processed/new_15_cleaned')
OUTPUT_DIR = Path('Data/processed/new_15_balanced')
TARGET = 100


def apply_transform(image, intensity):
    """Apply geometric transformation based on intensity"""
    h, w = image.shape[:2]

    if intensity == 'light':
        # Horizontal flip only
        if random.random() > 0.5:
            return cv2.flip(image, 1)
        return image

    elif intensity == 'medium':
        # Flip + rotation
        transforms = [
            lambda img: cv2.flip(img, 1),
            lambda img: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
            lambda img: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
        ]
        return random.choice(transforms)(image)

    else:  # heavy
        # All transformations
        transforms = [
            lambda img: cv2.flip(img, 1),
            lambda img: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
            lambda img: cv2.rotate(img, cv2.ROTATE_180),
            lambda img: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
        ]

        # Apply 1-2 transforms
        result = image.copy()
        for _ in range(random.randint(1, 2)):
            result = random.choice(transforms)(result)

        # Add brightness variation
        factor = random.uniform(0.8, 1.2)
        result = np.clip(result * factor, 0, 255).astype(np.uint8)

        return result


def balance_class(class_name, class_id):
    """Balance one class to TARGET images using TGT"""
    print(f"\n[{class_name}]")

    src_img = INPUT_DIR / class_name / 'images'
    src_lbl = INPUT_DIR / class_name / 'labels'
    dst_img = OUTPUT_DIR / class_name / 'images'
    dst_lbl = OUTPUT_DIR / class_name / 'labels'

    if not src_img.exists():
        print(f"  ⚠ Not found")
        return 0

    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    # Copy original images first
    images = list(src_img.glob('*.jpg'))
    current = len(images)

    print(f"  Original: {current}")

    # Copy all originals
    for i, img_path in enumerate(images):
        new_name = f"{class_id}_{class_name}_{i:03d}.jpg"
        img = cv2.imread(str(img_path))
        cv2.imwrite(str(dst_img / new_name), img)

        lbl_src = src_lbl / f"{img_path.stem}.txt"
        lbl_dst = dst_lbl / f"{class_id}_{class_name}_{i:03d}.txt"

        if lbl_src.exists():
            with open(lbl_src, 'r') as f: content = f.read()
            with open(lbl_dst, 'w') as f: f.write(content)
        else:
            with open(lbl_dst, 'w') as f:
                f.write(f"0 0.5 0.5 0.9 0.9\n")

    # Determine intensity based on shortage
    if current >= TARGET:
        # Remove excess
        if current > TARGET:
            all_images = list(dst_img.glob('*.jpg'))
            to_remove = random.sample(all_images, len(all_images) - TARGET)
            for img in to_remove:
                img.unlink()
                (dst_lbl / f"{img.stem}.txt").unlink(missing_ok=True)
        print(f"  ✓ Reduced to {TARGET}")
        return TARGET

    # Need augmentation
    needed = TARGET - current
    ratio = current / TARGET

    if ratio > 0.7:
        intensity = 'light'
    elif ratio > 0.4:
        intensity = 'medium'
    else:
        intensity = 'heavy'

    print(f"  Need {needed} more (intensity: {intensity})")

    # Generate augmented images
    generated = 0
    attempts = 0
    max_attempts = needed * 5

    while generated < needed and attempts < max_attempts:
        src_path = random.choice(images)
        img = cv2.imread(str(src_path))
        if img is None:
            attempts += 1
            continue
        try:
            aug_img = apply_transform(img, intensity)
            idx = current + generated
            new_name = f"{class_id}_{class_name}_{idx:03d}.jpg"
            cv2.imwrite(str(dst_img / new_name), aug_img)

            lbl_src = src_lbl / f"{src_path.stem}.txt"
            lbl_dst = dst_lbl / f"{class_id}_{class_name}_{idx:03d}.txt"

            if lbl_src.exists():
                with open(lbl_src, 'r') as f:
                    content = f.read()
                with open(lbl_dst, 'w') as f:
                    f.write(content)
            else:
                with open(lbl_dst, 'w') as f:
                    f.write(f"0 0.5 0.5 0.9 0.9\n")

            generated += 1
        except:
            pass
        attempts += 1

    final = len(list(dst_img.glob('*.jpg')))
    print(f"  ✓ Final: {final} ({generated} augmented)")
    return final


def main():
    print("=" * 70)
    print("STEP 2: TGT Balancing (Target: 100 images per class)")
    print("=" * 70)

    total = 0

    for class_id, class_dir in enumerate(sorted(INPUT_DIR.iterdir())):
        if class_dir.is_dir():
            count = balance_class(class_dir.name, class_id)  # pass class_id
            total += count

    print(f"\n{'=' * 70}")
    print(f"Complete! Total: {total} images")
    print(f"Output: {OUTPUT_DIR}")
    print(f"{'=' * 70}")

    # Summary
    print("\nSummary:")
    for class_dir in sorted(OUTPUT_DIR.iterdir()):
        if class_dir.is_dir():
            count = len(list((class_dir / 'images').glob('*.jpg')))
            status = "✓" if count == TARGET else "⚠"
            print(f"  {class_dir.name}: {count}/100 {status}")


if __name__ == '__main__':
    main()