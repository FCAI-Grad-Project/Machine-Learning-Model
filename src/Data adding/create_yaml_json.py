#!/usr/bin/env python3
"""
Create data.yaml and dataset_info.json for Egyptian Dataset (44 classes)
Run this after merging final_20 + final_24
"""

from pathlib import Path
import yaml
import json

# Paths
DATASET_DIR = Path("D:/FCAI/Fourth Year/Graduation Project/Egyptian-Food-Detector/Data/processed/Egyption_Dataset")

# 44 Egyptian Classes
CLASSES_20 = [
    'Kofta', 'Koshary', 'Mahshi', 'Molokhia', 'Taamia',
    'Bechamel', 'Fattah', 'Hawawshi', 'Kebda', 'Waraket_Lahma',
    'Fool', 'Baba_Ghanoush', 'Hummus', 'Shakshuka', 'Konafa',
    'Umm_Ali', 'Basbousa', 'Qatayef', 'Eish_Baladi', 'Roz_Bel_Laban'
]

CLASSES_24 = [
    'Bissara', 'Goulash', 'Fattoush', 'Taboula', 'Kibbeh',
    'Sogo2', 'Tarb', 'Hamam', 'Kaware3', 'Feseekh',
    'Lahma', 'Mombar', 'Sayadeya', 'Bamia', 'Shawarma',
    'Batates_Frise', 'Potato_Stew', 'Fasolya_Baida', 'Fasolya_Khudra',
    'Kusa', 'Sabanekh', 'Gazar', 'Koromb', 'Shalgham'
]

ALL_CLASSES = CLASSES_20 + CLASSES_24

def count_images(split_dir):
    """Count images in a split folder"""
    img_dir = split_dir / 'images'
    if not img_dir.exists():
        return 0
    return len(list(img_dir.glob('*.jpg')))

def create_yaml():
    """Create data.yaml for YOLO training"""

    yaml_content = {
        'path': str(DATASET_DIR.absolute()),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 44,
        'names': ALL_CLASSES,
        'description': 'Egyptian Food Dataset: 44 classes (20 original + 24 new with tabe5)'
    }

    output_path = DATASET_DIR / 'data.yaml'
    with open(output_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)

    print(f"✅ Created: {output_path}")
    return output_path

def create_json():
    """Create dataset_info.json with statistics"""

    # Count images in each split
    train_count = count_images(DATASET_DIR / 'train')
    val_count = count_images(DATASET_DIR / 'valid')
    test_count = count_images(DATASET_DIR / 'test')
    total = train_count + val_count + test_count

    info = {
        'dataset_name': 'Egyption_Dataset',
        'total_classes': 44,
        'original_classes': 20,
        'new_classes': 24,
        'total_images': total,
        'splits': {
            'train': train_count,
            'valid': val_count,
            'test': test_count
        },
        'split_percentages': {
            'train': f"{train_count/total*100:.1f}%" if total > 0 else "0%",
            'valid': f"{val_count/total*100:.1f}%" if total > 0 else "0%",
            'test': f"{test_count/total*100:.1f}%" if total > 0 else "0%"
        },
        'classes': ALL_CLASSES,
        'class_mapping': {
            '0-19': 'Original 20 classes',
            '20-43': 'New 24 classes (including tabe5)'
        },
        'training_command': f"yolo detect train data={DATASET_DIR}/data.yaml model=yolov8n.pt epochs=100 batch=8"
    }

    output_path = DATASET_DIR / 'dataset_info.json'
    with open(output_path, 'w') as f:
        json.dump(info, f, indent=2)

    print(f"✅ Created: {output_path}")
    return output_path

def main():
    print("=" * 70)
    print("📝 CREATING data.yaml and dataset_info.json")
    print("=" * 70)

    if not DATASET_DIR.exists():
        print(f"\n❌ ERROR: Dataset folder not found: {DATASET_DIR}")
        print("Please run the merge script first!")
        return

    # Create files
    yaml_path = create_yaml()
    json_path = create_json()

    # Display summary
    print("\n" + "=" * 70)
    print("📊 SUMMARY")
    print("=" * 70)
    print(f"\nDataset: {DATASET_DIR}")
    print(f"Classes: 44 (20 original + 24 new)")
    print(f"\nFiles created:")
    print(f"   📄 {yaml_path.name}")
    print(f"   📄 {json_path.name}")
    print(f"\n✅ Ready for training!")

if __name__ == '__main__':
    main()