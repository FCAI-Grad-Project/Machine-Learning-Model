"""
Merge three Roboflow food datasets into a single unified training set
for the international food model.

Output: datasets/international_merged/
  train/images, train/labels
  valid/images,  valid/labels
  test/images,   test/labels
  data_international.yaml

Run from the project root:
  python src/merge_international.py
"""

import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

RANDOM_SEED   = 42
TRAIN_RATIO   = 0.70
VALID_RATIO   = 0.20
# test gets the rest

ROOT          = Path(__file__).resolve().parent.parent
DATASETS_ROOT = ROOT / "datasets"
OUTPUT_DIR    = DATASETS_ROOT / "international_merged"

# ---------------------------------------------------------------------------
# Class maps: source_class_name -> unified_target_name  (None = skip)
# ---------------------------------------------------------------------------

FOOD_DETECTION_MAP = {
    "Apple":                    "apple",
    "Apple pie":                None,
    "Bagel":                    None,
    "Banana":                   "banana",
    "Bell pepper":              None,
    "Bread":                    "bread",
    "Broccoli":                 "broccoli",
    "Cake":                     "cake",
    "Candy":                    None,
    "Carrot":                   "carrot",
    "Cereal bar packaged":      None,
    "Cereal bar":               None,
    "Cheese":                   "cheese",
    "Chicken nugget":           "chicken_nugget",
    "Chicken roast":            "chicken_roast",
    "Chips packaged":           None,
    "Chips":                    "chips",
    "Chocolate bar packaged":   None,
    "Chocolate bar":            None,
    "Coconut":                  None,
    "Coke":                     None,
    "Cookie":                   "cookie",
    "Cracker packaged":         None,
    "Cracker":                  None,
    "Croissant":                "croissant",
    "Cucumber":                 "cucumber",
    "Deep fried chicken wing":  "fried_chicken",
    "Donuts":                   "donut",
    "Fanta":                    None,
    "French fries":             "french_fries",
    "Frutta secca":             None,
    "Gallette di riso packaged":None,
    "Gallette di riso":         None,
    "Grissini":                 None,
    "Hamburger":                "hamburger",
    "Hot dog":                  "hot_dog",
    "Ice cream":                "ice_cream",
    "Juice":                    None,
    "Lasagna":                  None,
    "Lemon":                    "lemon",
    "Macaron":                  None,
    "Mango":                    "mango",
    "Merendine packaged":       None,
    "Merendine":                None,
    "Milk":                     "milk",
    "Muffin":                   "muffin",
    "Mushroom":                 "mushroom",
    "Oil pasta":                "pasta",
    "Orange":                   "orange",
    "Pancake":                  "pancake",
    "Pasta al ragu":            "pasta",
    "Pasta with carbonara sauce":"pasta",
    "Peach":                    None,
    "Pear":                     None,
    "Pineapple":                None,
    "Pizza":                    "pizza",
    "Popcorn":                  None,
    "Potato":                   "potato",
    "Pumpkin":                  None,
    "Rare cheese cake":         None,
    "Risotto":                  None,
    "Ritz cracker packaged":    None,
    "Ritz cracker":             None,
    "Salad":                    "salad",
    "Salatini packaged":        None,
    "Salatini":                 None,
    "Sandwich":                 "sandwich",
    "Spread":                   None,
    "Steak":                    "steak",
    "Strawberry":               "strawberry",
    "Taralli":                  None,
    "Tiramisu":                 None,
    "Tomato":                   "tomato",
    "Tortellini in broth":      None,
    "Waffle":                   "waffle",
    "Watermelon":               "watermelon",
    "Zucchini":                 None,
}

AHMAD_NABIL_MAP = {
    "cake":          "cake",
    "chicken curry": "chicken_curry",
    "croissant":     "croissant",
    "french fries":  "french_fries",
    "fried chicken": "fried_chicken",
    "fried rice":    "fried_rice",
    "hamburger":     "hamburger",
    "noodles":       "noodles",
    "pasta":         "pasta",
    "pizza":         "pizza",
    "roast chicken": "chicken_roast",
    "waffle":        "waffle",
}

FOOD_IMAGE_MAP = {
    "-":                       None,
    "Apple":                   None,   # covered by Food Detection
    "Apple -Green-":           None,
    "Apple -Red-":             None,
    "Artichoke":               None,
    "Asparagus":               None,
    "Avocado":                 None,
    "Banana":                  None,   # covered
    "Beans":                   None,
    "Bell Pepper":             None,
    "Blackberries":            None,
    "Blueberries":             None,
    "Book":                    None,
    "Boxed Food":              None,
    "Bread":                   None,   # covered
    "Broccoli":                None,   # covered
    "Brussel Sprouts":         None,
    "Butter":                  None,
    "Cabbage":                 None,
    "Canned Fish":             None,
    "Canned Food":             None,
    "Cantaloupe":              None,
    "Carrots":                 None,   # covered as "Carrot"
    "Cauliflower":             None,
    "Cereal":                  None,
    "Cerealbox":               None,
    "Cheese":                  None,   # covered
    "Clementine":              None,
    "Coffee":                  None,
    "Condiment":               None,
    "Corn":                    None,
    "Creamer":                 None,
    "Cucumber":                None,   # covered
    "Detergent":               None,
    "Drinks":                  None,
    "Egg":                     "egg",
    "Eggplant":                None,
    "Eggs":                    "egg",  # merged with Egg
    "Fish":                    None,
    "Galia":                   None,
    "Garlic":                  None,
    "Grains":                  None,
    "Grapes":                  None,
    "Honeydew":                None,
    "Jar":                     None,
    "Juice":                   None,
    "Kiwi":                    None,
    "Lemon":                   None,   # covered
    "Lettuce":                 None,
    "Meat":                    "meat",
    "Meat -Red-":              "meat", # merged with Meat
    "Milk":                    None,   # covered
    "Mushroom":                None,   # covered
    "Mushrooms":               None,
    "Nectarine":               None,
    "Noodles":                 None,   # covered by Ahmad Nabil
    "Oats":                    None,
    "Orange":                  None,   # covered
    "Oranges":                 None,
    "Peach":                   None,
    "Peanut Butter":           None,
    "Pear":                    None,
    "Pickled Food -Jar-":      None,
    "Pineapple":               None,
    "Plum":                    None,
    "Pomegranate":             None,
    "Popcorn":                 None,
    "Potatoes -Package-":      None,
    "Raspberries":             None,
    "Rice":                    "rice",
    "Salad":                   None,   # covered
    "Sauce":                   None,
    "Seasoning -Thin Package-":None,
    "Snack":                   None,
    "Soda":                    None,
    "Spinach":                 None,
    "Squash":                  None,
    "Strawberries":            None,
    "Strawberry":              None,   # covered
    "Tofu":                    None,
    "Tomatoes":                None,   # covered as "Tomato"
    "Water":                   None,
    "Watermelon":              None,   # covered
    "Yogurt":                  None,
    "Zucchini":                None,
}

SOURCES = [
    {
        "dir":       DATASETS_ROOT / "Food Detection Dataset.v1i.yolov8",
        "class_map": FOOD_DETECTION_MAP,
        "prefix":    "fd",
    },
    {
        "dir":       DATASETS_ROOT / "food detection for YOLO training.v2i.yolov8",
        "class_map": AHMAD_NABIL_MAP,
        "prefix":    "an",
    },
    {
        "dir":       DATASETS_ROOT / "Food Imgae - YOLO.v2i.yolov8",
        "class_map": FOOD_IMAGE_MAP,
        "prefix":    "fi",
    },
]

SPLITS = ["train", "valid", "test"]


def load_yaml_classes(dataset_dir: Path) -> list[str]:
    yaml_path = dataset_dir / "data.yaml"
    with open(yaml_path) as f:
        data = yaml.safe_load(f)
    return data["names"]


def collect_samples(sources: list[dict]) -> dict[str, list]:
    """
    Returns {target_class_name: [(src_img_path, unique_stem, boxes), ...]}
    where boxes = [(target_class_name, bbox_str), ...]
    """
    # unique_stem -> (src_img_path, boxes)
    image_registry: dict[str, tuple[Path, list[tuple[str, str]]]] = {}

    for src in sources:
        dataset_dir: Path = src["dir"]
        class_map: dict[str, str | None] = src["class_map"]
        prefix: str = src["prefix"]

        src_classes = load_yaml_classes(dataset_dir)
        id_to_target: dict[int, str | None] = {
            idx: class_map.get(name) for idx, name in enumerate(src_classes)
        }

        for split in SPLITS:
            img_dir   = dataset_dir / split / "images"
            label_dir = dataset_dir / split / "labels"
            if not img_dir.exists():
                continue

            for img_path in sorted(img_dir.iterdir()):
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                label_path = label_dir / (img_path.stem + ".txt")
                if not label_path.exists():
                    continue

                kept_boxes: list[tuple[str, str]] = []
                with open(label_path) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split()
                        if len(parts) < 5:
                            continue
                        cls_id = int(parts[0])
                        bbox   = " ".join(parts[1:5])
                        target = id_to_target.get(cls_id)
                        if target is not None:
                            kept_boxes.append((target, bbox))

                if not kept_boxes:
                    continue

                unique_stem = f"{prefix}_{img_path.stem}"
                if unique_stem not in image_registry:
                    image_registry[unique_stem] = (img_path, kept_boxes)
                else:
                    image_registry[unique_stem][1].extend(kept_boxes)

    # Group by primary class (first box) for stratified splitting
    class_to_images: dict[str, list] = defaultdict(list)
    for unique_stem, (img_path, boxes) in image_registry.items():
        primary = boxes[0][0]
        class_to_images[primary].append((img_path, unique_stem, boxes))

    return class_to_images


def write_output(class_to_images: dict, target_classes: list[str], output_dir: Path) -> None:
    random.seed(RANDOM_SEED)

    for split in SPLITS:
        (output_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    class_id_map = {name: idx for idx, name in enumerate(target_classes)}

    total = {"train": 0, "valid": 0, "test": 0}

    for cls_name, items in sorted(class_to_images.items()):
        random.shuffle(items)
        n = len(items)
        n_train = max(1, int(n * TRAIN_RATIO))
        n_valid = max(1, int(n * VALID_RATIO))

        split_items = {
            "train": items[:n_train],
            "valid": items[n_train:n_train + n_valid],
            "test":  items[n_train + n_valid:],
        }

        for split, split_list in split_items.items():
            for src_img, unique_stem, boxes in split_list:
                dst_img = output_dir / split / "images" / (unique_stem + src_img.suffix)
                dst_lbl = output_dir / split / "labels" / (unique_stem + ".txt")

                shutil.copy2(src_img, dst_img)

                with open(dst_lbl, "w") as f:
                    for target, bbox in boxes:
                        f.write(f"{class_id_map[target]} {bbox}\n")

                total[split] += 1

    print(f"Written -> train:{total['train']}  valid:{total['valid']}  test:{total['test']}")


def write_yaml(target_classes: list[str], output_dir: Path) -> None:
    yaml_path = output_dir / "data_international.yaml"
    content = {
        "path":  str(output_dir.resolve()),
        "train": "train/images",
        "val":   "valid/images",
        "test":  "test/images",
        "nc":    len(target_classes),
        "names": target_classes,
    }
    with open(yaml_path, "w") as f:
        yaml.dump(content, f, default_flow_style=False, allow_unicode=True)
    print(f"YAML written -> {yaml_path}")


def print_class_stats(class_to_images: dict) -> None:
    print(f"\n{'Class':<25} {'Images':>7}")
    print("-" * 34)
    total = 0
    for cls in sorted(class_to_images):
        n = len(class_to_images[cls])
        print(f"{cls:<25} {n:>7}")
        total += n
    print("-" * 34)
    print(f"{'TOTAL':<25} {total:>7}\n")


def main() -> None:
    print("Collecting samples from all sources…")
    class_to_images = collect_samples(SOURCES)

    target_classes = sorted(class_to_images.keys())
    print(f"Found {len(target_classes)} unified classes across all sources.")
    print_class_stats(class_to_images)

    if OUTPUT_DIR.exists():
        print(f"Removing existing output dir: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    print(f"Writing merged dataset to {OUTPUT_DIR} …")
    write_output(class_to_images, target_classes, OUTPUT_DIR)
    write_yaml(target_classes, OUTPUT_DIR)

    print("\nDone! Next step — run training:")
    print(
        f"  yolo detect train "
        f"data=\"{OUTPUT_DIR / 'data_international.yaml'}\" "
        f"model=yolov8n.pt epochs=100 batch=16 "
        f"name=international_food project=runs/detect"
    )
    print("\nThen copy the weights:")
    print(r"  copy runs\detect\international_food\weights\best.pt App\models\best_international.pt")


if __name__ == "__main__":
    main()
