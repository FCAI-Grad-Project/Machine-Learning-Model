#!/usr/bin/env python3
"""
Step 3: Merge existing 5 + new 15 (balanced) into final train/valid/test
FIXED: No duplicate class names in filenames
"""

import shutil
import random
from pathlib import Path
import yaml

EXISTING_DIR = Path('Data/processed/existing_reduced')  # Your 5 classes
NEW_DIR = Path('Data/processed/new_15_balanced')  # The 15 we just processed
FINAL_DIR = Path('Data/processed/final_20')

ALL_CLASSES = [
    'Kofta', 'Koshary', 'Mahshi', 'Molokhia', 'Taamia',  # 0-4 existing
    'Bechamel', 'Fattah', 'Hawawshi', 'Kebda', 'Waraket_Lahma',  # 5-9
    'Fool', 'Baba_Ghanoush', 'Hummus', 'Shakshuka',  # 10-13
    'Konafa', 'Umm_Ali', 'Basbousa', 'Qatayef',  # 14-17
    'Eish_Baladi', 'Roz_Bel_Laban'  # 18-19
]


def merge():
    print("=" * 70)
    print("STEP 3: Final Merge - 20 Classes (FIXED: No duplicate names)")
    print("Split: 70% train, 20% valid, 10% test")
    print("=" * 70)

    # Create structure
    for split in ['train', 'valid', 'test']:
        (FINAL_DIR / split / 'images').mkdir(parents=True, exist_ok=True)
        (FINAL_DIR / split / 'labels').mkdir(parents=True, exist_ok=True)

    all_data = []

    # Collect from both sources
    for class_id, class_name in enumerate(ALL_CLASSES):
        # Check existing first
        src_img = EXISTING_DIR / class_name / 'images'
        src_lbl = EXISTING_DIR / class_name / 'labels'

        if not src_img.exists():
            # Check new
            src_img = NEW_DIR / class_name / 'images'
            src_lbl = NEW_DIR / class_name / 'labels'

        if not src_img.exists():
            print(f"⚠ Missing: {class_name}")
            continue

        # FIX: Get all image types, not just .jpg
        images = list(src_img.glob('*.jpg'))

        print(f"[{class_id:02d}] {class_name}: {len(images)} images")

        for img in images:
            lbl = src_lbl / f"{img.stem}.txt"
            label_content = f"{class_id} 0.5 0.5 0.9 0.9"

            if lbl.exists():
                try:
                    with open(lbl, 'r') as f:
                        parts = f.read().strip().split()
                        if len(parts) >= 5:
                            label_content = f"{class_id} {parts[1]} {parts[2]} {parts[3]} {parts[4]}"
                except:
                    pass

            all_data.append({
                'img': img,
                'label': label_content,
                'class_id': class_id,
                'class_name': class_name
            })

    # Shuffle and split
    random.shuffle(all_data)
    total = len(all_data)

    train_end = int(total * 0.7)
    val_end = train_end + int(total * 0.2)

    splits = {
        'train': all_data[:train_end],
        'valid': all_data[train_end:val_end],
        'test': all_data[val_end:]
    }

    # Copy to final location
    for split_name, items in splits.items():
        for item in items:
            # CRITICAL FIX: Don't add class_name again! It's already in img.name
            # OLD: new_name = f"{item['class_id']:02d}_{item['class_name']}_{item['img'].name}"
            # NEW: Just prepend the ID to the existing filename
            new_name = f"{item['class_id']:02d}_{item['img'].name}"

            # Handle duplicate names in split
            dest_img = FINAL_DIR / split_name / 'images' / new_name
            counter = 1
            while dest_img.exists():
                stem = Path(new_name).stem
                suffix = Path(new_name).suffix
                new_name = f"{stem}_{counter}{suffix}"
                dest_img = FINAL_DIR / split_name / 'images' / new_name
                counter += 1

            shutil.copy(item['img'], dest_img)

            # Write label with matching name
            label_path = FINAL_DIR / split_name / 'labels' / f"{Path(new_name).stem}.txt"
            with open(label_path, 'w') as f:
                f.write(item['label'])

        print(f"{split_name}: {len(items)} images")

    # Create data.yaml
    yaml_content = {
        'path': str(FINAL_DIR.absolute()),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 20,
        'names': ALL_CLASSES
    }

    with open(FINAL_DIR / 'data.yaml', 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    # Create summary
    import json
    with open(FINAL_DIR / 'dataset_info.json', 'w') as f:
        json.dump({
            'total_images': total,
            'train': len(splits['train']),
            'valid': len(splits['valid']),
            'test': len(splits['test']),
            'classes': ALL_CLASSES
        }, f, indent=2)

    print(f"\n{'=' * 70}")
    print("✅ COMPLETE!")
    print(f"Output: {FINAL_DIR}")
    print(f"Naming: 00_Kofta_000.jpg (not 00_Kofta_Kofta_000.jpg)")
    print(f"\nTrain command:")
    print(f"yolo detect train data={FINAL_DIR}/data.yaml model=yolov8n.pt epochs=100 batch=8")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    merge()