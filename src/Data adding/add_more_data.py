#!/usr/bin/env python3
"""
COMPLETE PIPELINE for 24 Egyptian Classes
Updated: Batates_Mehawar → Potato_Stew
"""

import os
import glob
import shutil
from pathlib import Path
from PIL import Image, ImageOps, ImageFilter

# CONFIGURATION
INPUT_DIR = Path("C:/Users/dell/Downloads")  # Change this to your path
OUTPUT_DIR = Path("D:/FCAI/Fourth Year/Graduation Project/Egyptian-Food-Detector/Data/processed/final_24_ready")
TARGET_IMAGES = 100

# UPDATED Name mapping: Raw folder name → Standardized name
NAME_MAPPING = {
    "Bissara": "Bissara",
    "Goulash_bel_la7ma": "Goulash",
    "Fattoush": "Fattoush",
    "Taboula": "Taboula",
    "Kibbeh": "Kibbeh",
    "Sogo2": "Sogo2",
    "Tarb": "Tarb",
    "Hamam": "Hamam",
    "Kaware3": "Kaware3",
    "Feseekh": "Feseekh",
    "Lahma": "Lahma",
    "Mombar": "Mombar",
    "Sayadeya": "Sayadeya",
    "Bamia": "Bamia",
    "Shawarma": "Shawarma",
    "Batates_Frise": "Batates_Frise",
    "Potato stew": "Potato_Stew",        # ← CHANGED: Batates_Mehawar → Potato_Stew
    "Fasolia Bayda": "Fasolya_Baida",
    "Fasolia Khadra": "Fasolya_Khudra",
    "Kusa": "Kusa",
    "Sabanekh": "Sabanekh",
    "Gazar": "Gazar",
    "Koromb": "Koromb",
    "Shalgham": "Shalgham"
}

RAW_FOLDERS = list(NAME_MAPPING.keys())

def get_image_hash(image_path):
    try:
        with Image.open(image_path) as img:
            img = img.convert('L').resize((8, 8), Image.Resampling.LANCZOS)
            pixels = list(img.getdata())
            avg = sum(pixels) / len(pixels)
            bits = ''.join('1' if p > avg else '0' for p in pixels)
            return hex(int(bits, 2))[2:].zfill(16)
    except:
        return None

def step1_clean():
    print("=" * 70)
    print("STEP 1: CLEAN - Remove Duplicates")
    print("=" * 70)

    cleaned_dir = OUTPUT_DIR / "step1_cleaned"
    cleaned_dir.mkdir(parents=True, exist_ok=True)

    for raw_name in RAW_FOLDERS:
        input_folder = INPUT_DIR / raw_name
        std_name = NAME_MAPPING[raw_name]
        output_folder = cleaned_dir / std_name / "images"
        output_folder.mkdir(parents=True, exist_ok=True)

        if not input_folder.exists():
            print(f"\n❌ {raw_name}: Folder not found!")
            continue

        images = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.webp', '*.JPG', '*.jfif']:
            images.extend(glob.glob(str(input_folder / ext)))

        if not images:
            print(f"\n⚠️  {raw_name}: No images found")
            continue

        print(f"\n📁 {raw_name} → {std_name}: {len(images)} raw images")

        seen_hashes = set()
        kept = 0
        for img_path in images:
            img_hash = get_image_hash(img_path)
            if img_hash and img_hash not in seen_hashes:
                seen_hashes.add(img_hash)
                try:
                    with Image.open(img_path) as img:
                        img = img.convert('RGB')
                        img.save(output_folder / f"clean_{kept:03d}.jpg", quality=95)
                        kept += 1
                except:
                    pass

        print(f"   ✅ Kept {kept} unique images")

    return cleaned_dir

def step2_balance(cleaned_dir):
    print("\n" + "=" * 70)
    print("STEP 2: BALANCE - Apply TGT to reach 100 images")
    print("=" * 70)

    balanced_dir = OUTPUT_DIR / "step2_balanced"
    balanced_dir.mkdir(parents=True, exist_ok=True)

    for std_name in NAME_MAPPING.values():
        input_folder = cleaned_dir / std_name / "images"

        if not input_folder.exists():
            continue

        output_images = balanced_dir / std_name / "images"
        output_labels = balanced_dir / std_name / "labels"
        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)

        images = list(input_folder.glob("*.jpg"))
        current = len(images)

        print(f"\n📁 {std_name}: {current} → {TARGET_IMAGES}")

        if current == 0:
            continue

        # Copy originals
        for idx, img_path in enumerate(images):
            new_name = f"{std_name}_{idx:03d}.jpg"
            shutil.copy2(img_path, output_images / new_name)
            with open(output_labels / f"{std_name}_{idx:03d}.txt", 'w') as f:
                f.write(f"0 0.5 0.5 0.9 0.9\n")

        # Augment if needed
        needed = TARGET_IMAGES - current
        if needed > 0:
            aug_ops = [
                lambda img: img.transpose(Image.FLIP_LEFT_RIGHT),
                lambda img: img.transpose(Image.FLIP_TOP_BOTTOM),
                lambda img: img.rotate(90, expand=True),
                lambda img: img.rotate(180, expand=True),
                lambda img: ImageOps.autocontrast(img),
            ]

            aug_count = 0
            op_idx = 0
            while aug_count < needed:
                for img_path in images:
                    if aug_count >= needed:
                        break
                    try:
                        with Image.open(img_path) as img:
                            img = img.convert('RGB')
                            aug_img = aug_ops[op_idx % len(aug_ops)](img)
                            new_idx = current + aug_count
                            aug_img.save(output_images / f"{std_name}_{new_idx:03d}.jpg", quality=95)
                            with open(output_labels / f"{std_name}_{new_idx:03d}.txt", 'w') as f:
                                f.write(f"0 0.5 0.5 0.9 0.9\n")
                            aug_count += 1
                            op_idx += 1
                    except:
                        continue

        final = len(list(output_images.glob("*.jpg")))
        print(f"   ✅ Balanced: {final} images")

    return balanced_dir

def step3_structure(balanced_dir):
    print("\n" + "=" * 70)
    print("STEP 3: FINAL STRUCTURE")
    print("=" * 70)

    final_dir = OUTPUT_DIR / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    total_images = 0

    for std_name in sorted(set(NAME_MAPPING.values())):
        src_images = balanced_dir / std_name / "images"
        src_labels = balanced_dir / std_name / "labels"

        if not src_images.exists():
            continue

        dst_images = final_dir / std_name / "images"
        dst_labels = final_dir / std_name / "labels"
        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        images = list(src_images.glob("*.jpg"))

        for img in images:
            shutil.copy2(img, dst_images / img.name)
            lbl = src_labels / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy2(lbl, dst_labels / lbl.name)

        total_images += len(images)
        print(f"   ✅ {std_name}: {len(images)} images")

    print(f"\n📊 Total: {24} classes, {total_images} images")
    return final_dir

def step4_yaml(final_dir):
    print("\n" + "=" * 70)
    print("STEP 4: CREATE YAML")
    print("=" * 70)

    import yaml

    classes = sorted(set(NAME_MAPPING.values()))

    yaml_content = {
        'path': str(final_dir.absolute()),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 24,
        'names': classes
    }

    with open(final_dir / 'data.yaml', 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    print(f"✅ Created: {final_dir / 'data.yaml'}")
    print(f"\n📋 24 Classes (with Potato_Stew):")
    for i, c in enumerate(classes):
        print(f"   {i:2d}. {c}")

def main():
    print("=" * 70)
    print("🔄 COMPLETE PIPELINE: 24 Egyptian Classes")
    print("=" * 70)
    print(f"Input: {INPUT_DIR}")
    print(f"Output: {OUTPUT_DIR}")

    if not INPUT_DIR.exists():
        print(f"\n❌ ERROR: Input folder not found: {INPUT_DIR}")
        return

    cleaned = step1_clean()
    balanced = step2_balance(cleaned)
    final = step3_structure(balanced)
    step4_yaml(final)

    print("\n" + "=" * 70)
    print("🎉 COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Final location: {final}")
    print(f"\n✅ Ready to merge with final_20!")
    print(f"   Use: merge_44_final.py")

if __name__ == "__main__":
    main()