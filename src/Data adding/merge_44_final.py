#!/usr/bin/env python3
"""
Merge final_20 (20 classes) + final_24 (24 classes) = 44 classes
Updated: Batates_Mehawar → Potato_Stew
"""

import shutil
import random
from pathlib import Path
import yaml

FINAL_20 = Path('D:/FCAI/Fourth Year/Graduation Project/Egyptian-Food-Detector/Data/processed/final_20')
FINAL_24 = Path('D:/FCAI/Fourth Year/Graduation Project/Egyptian-Food-Detector/Data/processed/final_24_ready/final')
OUTPUT = Path('D:/FCAI/Fourth Year/Graduation Project/Egyptian-Food-Detector/Data/processed/Egyption_Dataset')

CLASSES_20 = [
    'Kofta', 'Koshary', 'Mahshi', 'Molokhia', 'Taamia',
    'Bechamel', 'Fattah', 'Hawawshi', 'Kebda', 'Waraket_Lahma',
    'Fool', 'Baba_Ghanoush', 'Hummus', 'Shakshuka', 'Konafa',
    'Umm_Ali', 'Basbousa', 'Qatayef', 'Eish_Baladi', 'Roz_Bel_Laban'
]

# UPDATED: Batates_Mehawar → Potato_Stew
CLASSES_24 = [
    'Bissara', 'Goulash', 'Fattoush', 'Taboula', 'Kibbeh',
    'Sogo2', 'Tarb', 'Hamam', 'Kaware3', 'Feseekh',
    'Lahma', 'Mombar', 'Sayadeya', 'Bamia', 'Shawarma',
    'Batates_Frise', 'Potato_Stew', 'Fasolya_Baida', 'Fasolya_Khudra',  # ← CHANGED
    'Kusa', 'Sabanekh', 'Gazar', 'Koromb', 'Shalgham'
]

ALL_CLASSES = CLASSES_20 + CLASSES_24

def main():
    print("=" * 70)
    print("🔄 MERGE: final_20 + final_24 → Egyption_Dataset (44 classes)")
    print("=" * 70)

    for split in ['train', 'valid', 'test']:
        (OUTPUT / split / 'images').mkdir(parents=True, exist_ok=True)
        (OUTPUT / split / 'labels').mkdir(parents=True, exist_ok=True)

    total_20 = 0

    # Copy final_20
    print("\n📂 Copying final_20 (20 classes, IDs 0-19)...")
    for split in ['train', 'valid', 'test']:
        src_img = FINAL_20 / split / 'images'
        src_lbl = FINAL_20 / split / 'labels'

        if not src_img.exists():
            continue

        for img in src_img.glob('*.jpg'):
            shutil.copy2(img, OUTPUT / split / 'images' / img.name)
            lbl = src_lbl / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy2(lbl, OUTPUT / split / 'labels' / lbl.name)
            total_20 += 1

    print(f"   ✅ Copied {total_20} images from final_20")

    # Process final_24
    print("\n📂 Processing final_24 (24 classes, IDs 20-43)...")

    all_data = []
    for idx, class_name in enumerate(CLASSES_24, start=20):
        class_dir = FINAL_24 / class_name
        if not class_dir.exists():
            print(f"   ⚠️  {class_name}: Not found")
            continue

        images = list((class_dir / 'images').glob('*.jpg'))
        print(f"   {class_name} (ID {idx}): {len(images)} images")

        for img in images:
            lbl_path = class_dir / 'labels' / f"{img.stem}.txt"
            label_content = f"{idx} 0.5 0.5 0.9 0.9"
            if lbl_path.exists():
                try:
                    with open(lbl_path) as f:
                        parts = f.read().strip().split()
                        if len(parts) >= 5:
                            label_content = f"{idx} {parts[1]} {parts[2]} {parts[3]} {parts[4]}"
                except:
                    pass

            all_data.append({
                'img': img,
                'label': label_content,
                'name': f"{idx:02d}_{class_name}_{img.name}"
            })

    # Split 70/20/10
    random.shuffle(all_data)
    n = len(all_data)
    train_end = int(n * 0.7)
    val_end = train_end + int(n * 0.2)

    splits = {
        'train': all_data[:train_end],
        'valid': all_data[train_end:val_end],
        'test': all_data[val_end:]
    }

    total_24 = 0
    for split_name, items in splits.items():
        for item in items:
            shutil.copy2(item['img'], OUTPUT / split_name / 'images' / item['name'])
            with open(OUTPUT / split_name / 'labels' / f"{Path(item['name']).stem}.txt", 'w') as f:
                f.write(item['label'] + '\n')
        total_24 += len(items)
        print(f"   {split_name}: {len(items)} images")

    # Create YAML
    yaml_content = {
        'path': str(OUTPUT.absolute()),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 44,
        'names': ALL_CLASSES
    }

    with open(OUTPUT / 'data.yaml', 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    print("\n" + "=" * 70)
    print("🎉 MERGE COMPLETE!")
    print("=" * 70)
    print(f"📊 Total: {total_20 + total_24} images across 44 classes")
    print(f"📁 Location: {OUTPUT}")
    print(f"\n🍽️  24 New Classes include: Potato_Stew (instead of Batates_Mehawar)")
    print(f"\n🚀 Train with:")
    print(f"   yolo detect train data={OUTPUT}/data.yaml model=yolov8n.pt epochs=100 batch=8")

if __name__ == '__main__':
    main()