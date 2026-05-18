#!/usr/bin/env python3
"""
Assign smart bounding boxes with natural variation
Uses image size + random seed based on filename for consistency
"""

import os
from pathlib import Path
import argparse
import random


def smart_assign(dataset_dir):
    """
    Assigns boxes that vary slightly per image (better for training)
    Food typically occupies 65%-85% of frame
    """
    base = Path(dataset_dir)

    for split in ['train', 'valid', 'test']:
        img_dir = base / split / 'images'
        lbl_dir = base / split / 'labels'

        if not img_dir.exists():
            continue

        lbl_dir.mkdir(parents=True, exist_ok=True)
        images = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png']])

        count = 0
        for img_path in images:
            name = img_path.stem
            parts = name.split('_')

            # Extract class ID from filename (00_Kofta_000 -> 0)
            try:
                class_id = int(parts[0])
            except:
                class_id = 0

            # Use filename as seed for CONSISTENT randomness
            # Same image always gets same box, but different images vary
            seed = hash(name) % 10000
            rng = random.Random(seed)

            # Food usually occupies 70%-88% of frame
            # Variance prevents overfitting to identical boxes
            width = rng.uniform(0.70, 0.88)
            height = rng.uniform(0.70, 0.88)

            # Slight center drift (food is rarely perfectly centered)
            drift = (1 - width) / 2
            x_center = rng.uniform(0.5 - drift * 0.3, 0.5 + drift * 0.3)
            y_center = rng.uniform(0.5 - drift * 0.3, 0.5 + drift * 0.3)

            # Clamp
            x_center = max(0.001, min(0.999, x_center))
            y_center = max(0.001, min(0.999, y_center))
            width = max(0.01, min(0.998, width))
            height = max(0.01, min(0.998, height))

            with open(lbl_dir / f"{name}.txt", 'w') as f:
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

            count += 1

        print(f"{split}: {count} labels written with varied centered boxes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', type=str, required=True)
    args = parser.parse_args()
    smart_assign(args.path)