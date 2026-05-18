import json
from pathlib import Path

# ====== SET YOUR DATASET PATH HERE ======
# Example: Path(r"D:\FCAI\Graduation Project\Egyptian-Food-Detector\dataset")
DATASET_DIR = Path(r"D:\FCAI\Fourth Year\Graduation Project\Egyptian-Food-Detector\Data\processed\Egyption_Dataset")
# ========================================

class_map = {}

for split in ['train', 'valid', 'test']:
    img_dir = DATASET_DIR / split / 'images'
    if not img_dir.exists():
        continue
    for img in img_dir.glob('*.jpg'):
        # Filename format: 00_Kofta_000.jpg or 36_PotatoStew_005.jpg
        parts = img.stem.split('_')
        if len(parts) >= 2 and parts[0].isdigit():
            cid = parts[0]  # e.g. "36"
            cname = parts[1]  # e.g. "PotatoStew"
            if cid in class_map and class_map[cid] != cname:
                print(f"WARNING: Class {cid} has conflicting names: {class_map[cid]} vs {cname}")
            class_map[cid] = cname

if not class_map:
    print("No images found! Check your DATASET_DIR path.")
else:
    # Fill any gaps to prevent "Class_XX" placeholders
    max_id = max(int(k) for k in class_map.keys())
    for i in range(max_id + 1):
        sid = str(i)
        if sid not in class_map:
            class_map[sid] = f"Unknown_{i}"
            print(f"WARNING: No images found for class ID {i}, using 'Unknown_{i}'")

    output_path = DATASET_DIR.parent / "class_names.json"
    with open(output_path, 'w') as f:
        json.dump(dict(sorted(class_map.items(), key=lambda x: int(x[0]))), f, indent=2)

    print(f"\nFixed class_names.json saved to: {output_path}")
    print(f"Total classes: {len(class_map)}")
    for k, v in sorted(class_map.items(), key=lambda x: int(x[0])):
        print(f"  {k}: {v}")