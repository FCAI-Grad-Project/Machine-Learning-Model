import os
import cv2
import numpy as np
from ultralytics import YOLO

# ----------------------------------------------------------------------
# Food database
#
# mode: 'weight'  — bulk/stew foods, estimated in grams
#   cal              : kcal per 100 g
#   avg_portion_g    : realistic average serving weight in grams
#   typical_area_pct : fraction of image area that avg_portion occupies (0–1)
#
# mode: 'count'   — discrete items (eggs, bread, skewers …)
#   cal              : kcal per 100 g  (used to derive cal_per_unit)
#   unit             : display label shown to user
#   unit_weight_g    : weight of one unit in grams
#   typical_count    : how many units appear in a normal serving photo
#   typical_area_pct : fraction of image area those typical_count units occupy
# ----------------------------------------------------------------------
FOOD_DB = {
    # ── weight-based ────────────────────────────────────────────────────
    'Baba_Ghanoush':  {'mode': 'weight', 'cal': 90,  'avg_portion_g': 150, 'typical_area_pct': 0.20},
    'Bamia':          {'mode': 'weight', 'cal': 80,  'avg_portion_g': 350, 'typical_area_pct': 0.40},
    'Batates_Frise':  {'mode': 'weight', 'cal': 280, 'avg_portion_g': 200, 'typical_area_pct': 0.35},
    'Bechamel':       {'mode': 'weight', 'cal': 200, 'avg_portion_g': 300, 'typical_area_pct': 0.40},
    'Bissara':        {'mode': 'weight', 'cal': 120, 'avg_portion_g': 250, 'typical_area_pct': 0.30},
    'Fasolya_Baida':  {'mode': 'weight', 'cal': 90,  'avg_portion_g': 300, 'typical_area_pct': 0.35},
    'Fasolya_Khudra': {'mode': 'weight', 'cal': 85,  'avg_portion_g': 300, 'typical_area_pct': 0.35},
    'Fattah':         {'mode': 'weight', 'cal': 220, 'avg_portion_g': 400, 'typical_area_pct': 0.50},
    'Fattoush':       {'mode': 'weight', 'cal': 45,  'avg_portion_g': 200, 'typical_area_pct': 0.35},
    'Fool':           {'mode': 'weight', 'cal': 130, 'avg_portion_g': 300, 'typical_area_pct': 0.35},
    'Gazar':          {'mode': 'weight', 'cal': 35,  'avg_portion_g': 100, 'typical_area_pct': 0.20},
    'Kaware3':        {'mode': 'weight', 'cal': 150, 'avg_portion_g': 350, 'typical_area_pct': 0.40},
    'Kebda':          {'mode': 'weight', 'cal': 180, 'avg_portion_g': 200, 'typical_area_pct': 0.25},
    'Koshary':        {'mode': 'weight', 'cal': 220, 'avg_portion_g': 450, 'typical_area_pct': 0.55},
    'Kusa':           {'mode': 'weight', 'cal': 60,  'avg_portion_g': 280, 'typical_area_pct': 0.35},
    'Lahma':          {'mode': 'weight', 'cal': 250, 'avg_portion_g': 200, 'typical_area_pct': 0.25},
    'Molokhia':       {'mode': 'weight', 'cal': 50,  'avg_portion_g': 400, 'typical_area_pct': 0.45},
    'Potato_Stew':    {'mode': 'weight', 'cal': 120, 'avg_portion_g': 350, 'typical_area_pct': 0.40},
    'Roz_Bel_Laban':  {'mode': 'weight', 'cal': 180, 'avg_portion_g': 250, 'typical_area_pct': 0.35},
    'Sabanekh':       {'mode': 'weight', 'cal': 40,  'avg_portion_g': 250, 'typical_area_pct': 0.35},
    'Sayadeya':       {'mode': 'weight', 'cal': 200, 'avg_portion_g': 400, 'typical_area_pct': 0.50},
    'Shakshuka':      {'mode': 'weight', 'cal': 140, 'avg_portion_g': 300, 'typical_area_pct': 0.40},
    'Taboula':        {'mode': 'weight', 'cal': 35,  'avg_portion_g': 150, 'typical_area_pct': 0.20},
    'Umm_Ali':        {'mode': 'weight', 'cal': 320, 'avg_portion_g': 300, 'typical_area_pct': 0.40},
    'Rice':           {'mode': 'weight', 'cal': 130, 'avg_portion_g': 200, 'typical_area_pct': 0.30},
    'Cucumber':       {'mode': 'weight', 'cal': 15,  'avg_portion_g': 100, 'typical_area_pct': 0.20},
    'Tomato':         {'mode': 'weight', 'cal': 18,  'avg_portion_g': 100, 'typical_area_pct': 0.15},

    # ── count-based ─────────────────────────────────────────────────────
    'Basbousa':   {'mode': 'count', 'cal': 350, 'unit': 'piece',  'unit_weight_g': 100, 'typical_count': 2, 'typical_area_pct': 0.20},
    'Eish_Baladi':{'mode': 'count', 'cal': 250, 'unit': 'bread',  'unit_weight_g': 80,  'typical_count': 1, 'typical_area_pct': 0.25},
    'Feseekh':    {'mode': 'count', 'cal': 180, 'unit': 'piece',  'unit_weight_g': 120, 'typical_count': 1, 'typical_area_pct': 0.20},
    'Goulash':    {'mode': 'count', 'cal': 280, 'unit': 'piece',  'unit_weight_g': 150, 'typical_count': 1, 'typical_area_pct': 0.25},
    'Hamam':      {'mode': 'count', 'cal': 200, 'unit': 'pigeon', 'unit_weight_g': 250, 'typical_count': 1, 'typical_area_pct': 0.35},
    'Hawawshi':   {'mode': 'count', 'cal': 320, 'unit': 'piece',  'unit_weight_g': 200, 'typical_count': 1, 'typical_area_pct': 0.30},
    'Kibbeh':     {'mode': 'count', 'cal': 250, 'unit': 'piece',  'unit_weight_g': 80,  'typical_count': 3, 'typical_area_pct': 0.25},
    'Kofta':      {'mode': 'count', 'cal': 280, 'unit': 'skewer', 'unit_weight_g': 80,  'typical_count': 2, 'typical_area_pct': 0.25},
    'Konafa':     {'mode': 'count', 'cal': 380, 'unit': 'piece',  'unit_weight_g': 150, 'typical_count': 1, 'typical_area_pct': 0.25},
    'Koromb':     {'mode': 'count', 'cal': 70,  'unit': 'roll',   'unit_weight_g': 80,  'typical_count': 3, 'typical_area_pct': 0.30},
    'Mombar':     {'mode': 'count', 'cal': 200, 'unit': 'piece',  'unit_weight_g': 100, 'typical_count': 2, 'typical_area_pct': 0.25},
    'Qatayef':    {'mode': 'count', 'cal': 300, 'unit': 'piece',  'unit_weight_g': 70,  'typical_count': 3, 'typical_area_pct': 0.25},
    'Sogo2':      {'mode': 'count', 'cal': 220, 'unit': 'piece',  'unit_weight_g': 60,  'typical_count': 3, 'typical_area_pct': 0.20},
    'Taameya':    {'mode': 'count', 'cal': 250, 'unit': 'piece',  'unit_weight_g': 40,  'typical_count': 4, 'typical_area_pct': 0.20},
    'Tarb':       {'mode': 'count', 'cal': 280, 'unit': 'piece',  'unit_weight_g': 100, 'typical_count': 2, 'typical_area_pct': 0.25},
    'Boiled_Eggs':{'mode': 'count', 'cal': 155, 'unit': 'egg',    'unit_weight_g': 50,  'typical_count': 2, 'typical_area_pct': 0.10},
    'Fried_Egg':  {'mode': 'count', 'cal': 190, 'unit': 'egg',    'unit_weight_g': 55,  'typical_count': 2, 'typical_area_pct': 0.15},
    'Fried_Chicken':{'mode':'count','cal': 260, 'unit': 'piece',  'unit_weight_g': 200, 'typical_count': 1, 'typical_area_pct': 0.30},

    # ── International foods (detected by best_international.pt) ────────────
    'apple':          {'mode': 'weight', 'cal': 52,  'avg_portion_g': 182, 'typical_area_pct': 0.20},
    'banana':         {'mode': 'weight', 'cal': 89,  'avg_portion_g': 118, 'typical_area_pct': 0.18},
    'bread':          {'mode': 'count',  'cal': 265, 'unit': 'slice',   'unit_weight_g': 30,  'typical_count': 2, 'typical_area_pct': 0.20},
    'broccoli':       {'mode': 'weight', 'cal': 34,  'avg_portion_g': 150, 'typical_area_pct': 0.25},
    'cake':           {'mode': 'count',  'cal': 350, 'unit': 'slice',   'unit_weight_g': 100, 'typical_count': 1, 'typical_area_pct': 0.25},
    'carrot':         {'mode': 'weight', 'cal': 41,  'avg_portion_g': 100, 'typical_area_pct': 0.15},
    'cheese':         {'mode': 'weight', 'cal': 400, 'avg_portion_g': 50,  'typical_area_pct': 0.10},
    'chicken_curry':  {'mode': 'weight', 'cal': 150, 'avg_portion_g': 350, 'typical_area_pct': 0.45},
    'chicken_nugget': {'mode': 'count',  'cal': 250, 'unit': 'piece',   'unit_weight_g': 20,  'typical_count': 6, 'typical_area_pct': 0.30},
    'chicken_roast':  {'mode': 'weight', 'cal': 215, 'avg_portion_g': 200, 'typical_area_pct': 0.30},
    'chips':          {'mode': 'weight', 'cal': 536, 'avg_portion_g': 50,  'typical_area_pct': 0.20},
    'cookie':         {'mode': 'count',  'cal': 480, 'unit': 'piece',   'unit_weight_g': 30,  'typical_count': 3, 'typical_area_pct': 0.20},
    'croissant':      {'mode': 'count',  'cal': 406, 'unit': 'piece',   'unit_weight_g': 60,  'typical_count': 1, 'typical_area_pct': 0.20},
    'donut':          {'mode': 'count',  'cal': 452, 'unit': 'piece',   'unit_weight_g': 60,  'typical_count': 1, 'typical_area_pct': 0.20},
    'egg':            {'mode': 'count',  'cal': 155, 'unit': 'egg',     'unit_weight_g': 50,  'typical_count': 2, 'typical_area_pct': 0.15},
    'french_fries':   {'mode': 'weight', 'cal': 312, 'avg_portion_g': 150, 'typical_area_pct': 0.35},
    'fried_chicken':  {'mode': 'count',  'cal': 260, 'unit': 'piece',   'unit_weight_g': 200, 'typical_count': 1, 'typical_area_pct': 0.30},
    'fried_rice':     {'mode': 'weight', 'cal': 163, 'avg_portion_g': 250, 'typical_area_pct': 0.40},
    'hamburger':      {'mode': 'count',  'cal': 295, 'unit': 'burger',  'unit_weight_g': 150, 'typical_count': 1, 'typical_area_pct': 0.30},
    'hot_dog':        {'mode': 'count',  'cal': 290, 'unit': 'piece',   'unit_weight_g': 100, 'typical_count': 1, 'typical_area_pct': 0.20},
    'ice_cream':      {'mode': 'weight', 'cal': 207, 'avg_portion_g': 100, 'typical_area_pct': 0.20},
    'lemon':          {'mode': 'weight', 'cal': 29,  'avg_portion_g': 58,  'typical_area_pct': 0.08},
    'mango':          {'mode': 'weight', 'cal': 60,  'avg_portion_g': 200, 'typical_area_pct': 0.25},
    'meat':           {'mode': 'weight', 'cal': 250, 'avg_portion_g': 200, 'typical_area_pct': 0.25},
    'milk':           {'mode': 'weight', 'cal': 61,  'avg_portion_g': 240, 'typical_area_pct': 0.20},
    'muffin':         {'mode': 'count',  'cal': 370, 'unit': 'piece',   'unit_weight_g': 90,  'typical_count': 1, 'typical_area_pct': 0.20},
    'mushroom':       {'mode': 'weight', 'cal': 22,  'avg_portion_g': 100, 'typical_area_pct': 0.20},
    'noodles':        {'mode': 'weight', 'cal': 138, 'avg_portion_g': 250, 'typical_area_pct': 0.40},
    'orange':         {'mode': 'count',  'cal': 47,  'unit': 'orange',  'unit_weight_g': 131, 'typical_count': 1, 'typical_area_pct': 0.20},
    'pancake':        {'mode': 'count',  'cal': 227, 'unit': 'piece',   'unit_weight_g': 77,  'typical_count': 2, 'typical_area_pct': 0.25},
    'pasta':          {'mode': 'weight', 'cal': 158, 'avg_portion_g': 280, 'typical_area_pct': 0.45},
    'pizza':          {'mode': 'count',  'cal': 266, 'unit': 'slice',   'unit_weight_g': 107, 'typical_count': 2, 'typical_area_pct': 0.35},
    'potato':         {'mode': 'weight', 'cal': 77,  'avg_portion_g': 150, 'typical_area_pct': 0.20},
    'rice':           {'mode': 'weight', 'cal': 130, 'avg_portion_g': 200, 'typical_area_pct': 0.30},
    'salad':          {'mode': 'weight', 'cal': 20,  'avg_portion_g': 200, 'typical_area_pct': 0.35},
    'sandwich':       {'mode': 'count',  'cal': 250, 'unit': 'sandwich','unit_weight_g': 150, 'typical_count': 1, 'typical_area_pct': 0.30},
    'steak':          {'mode': 'weight', 'cal': 271, 'avg_portion_g': 225, 'typical_area_pct': 0.30},
    'strawberry':     {'mode': 'weight', 'cal': 32,  'avg_portion_g': 150, 'typical_area_pct': 0.20},
    'tomato':         {'mode': 'weight', 'cal': 18,  'avg_portion_g': 100, 'typical_area_pct': 0.15},
    'waffle':         {'mode': 'count',  'cal': 291, 'unit': 'piece',   'unit_weight_g': 75,  'typical_count': 1, 'typical_area_pct': 0.25},
    'watermelon':     {'mode': 'weight', 'cal': 30,  'avg_portion_g': 300, 'typical_area_pct': 0.35},

    # ── Produce (detected by best_produce.pt / FoodVision) ─────────────────
    'asparagus':    {'mode': 'weight', 'cal': 20,  'avg_portion_g': 150, 'typical_area_pct': 0.25},
    'avocado':      {'mode': 'count',  'cal': 160, 'unit': 'piece',   'unit_weight_g': 150, 'typical_count': 1, 'typical_area_pct': 0.20},
    'beetroot':     {'mode': 'weight', 'cal': 43,  'avg_portion_g': 100, 'typical_area_pct': 0.15},
    'blackberry':   {'mode': 'weight', 'cal': 43,  'avg_portion_g': 100, 'typical_area_pct': 0.15},
    'blueberry':    {'mode': 'weight', 'cal': 57,  'avg_portion_g': 100, 'typical_area_pct': 0.15},
    'cabbage':      {'mode': 'weight', 'cal': 25,  'avg_portion_g': 150, 'typical_area_pct': 0.25},
    'capsicum':     {'mode': 'count',  'cal': 31,  'unit': 'piece',   'unit_weight_g': 120, 'typical_count': 1, 'typical_area_pct': 0.20},
    'cauliflower':  {'mode': 'weight', 'cal': 25,  'avg_portion_g': 150, 'typical_area_pct': 0.25},
    'celery':       {'mode': 'weight', 'cal': 16,  'avg_portion_g': 100, 'typical_area_pct': 0.15},
    'cherry':       {'mode': 'weight', 'cal': 50,  'avg_portion_g': 100, 'typical_area_pct': 0.15},
    'corn':         {'mode': 'count',  'cal': 86,  'unit': 'cob',     'unit_weight_g': 90,  'typical_count': 1, 'typical_area_pct': 0.20},
    'date':         {'mode': 'count',  'cal': 282, 'unit': 'piece',   'unit_weight_g': 24,  'typical_count': 5, 'typical_area_pct': 0.20},
    'eggplant':     {'mode': 'weight', 'cal': 25,  'avg_portion_g': 200, 'typical_area_pct': 0.25},
    'garlic':       {'mode': 'weight', 'cal': 149, 'avg_portion_g': 10,  'typical_area_pct': 0.08},
    'ginger':       {'mode': 'weight', 'cal': 80,  'avg_portion_g': 10,  'typical_area_pct': 0.08},
    'grapes':       {'mode': 'weight', 'cal': 67,  'avg_portion_g': 150, 'typical_area_pct': 0.20},
    'grapefruit':   {'mode': 'count',  'cal': 42,  'unit': 'half',    'unit_weight_g': 123, 'typical_count': 1, 'typical_area_pct': 0.20},
    'green_beans':  {'mode': 'weight', 'cal': 31,  'avg_portion_g': 150, 'typical_area_pct': 0.25},
    'kiwifruit':    {'mode': 'count',  'cal': 61,  'unit': 'piece',   'unit_weight_g': 70,  'typical_count': 1, 'typical_area_pct': 0.15},
    'lettuce':      {'mode': 'weight', 'cal': 15,  'avg_portion_g': 80,  'typical_area_pct': 0.30},
    'lime':         {'mode': 'count',  'cal': 30,  'unit': 'piece',   'unit_weight_g': 67,  'typical_count': 1, 'typical_area_pct': 0.10},
    'nectarine':    {'mode': 'count',  'cal': 44,  'unit': 'piece',   'unit_weight_g': 140, 'typical_count': 1, 'typical_area_pct': 0.20},
    'onion':        {'mode': 'count',  'cal': 40,  'unit': 'piece',   'unit_weight_g': 100, 'typical_count': 1, 'typical_area_pct': 0.15},
    'parsnip':      {'mode': 'weight', 'cal': 75,  'avg_portion_g': 100, 'typical_area_pct': 0.15},
    'peach':        {'mode': 'count',  'cal': 39,  'unit': 'piece',   'unit_weight_g': 150, 'typical_count': 1, 'typical_area_pct': 0.20},
    'pear':         {'mode': 'count',  'cal': 57,  'unit': 'piece',   'unit_weight_g': 178, 'typical_count': 1, 'typical_area_pct': 0.20},
    'peas':         {'mode': 'weight', 'cal': 81,  'avg_portion_g': 100, 'typical_area_pct': 0.15},
    'pineapple':    {'mode': 'weight', 'cal': 50,  'avg_portion_g': 165, 'typical_area_pct': 0.30},
    'plum':         {'mode': 'count',  'cal': 46,  'unit': 'piece',   'unit_weight_g': 66,  'typical_count': 1, 'typical_area_pct': 0.15},
    'pumpkin':      {'mode': 'weight', 'cal': 26,  'avg_portion_g': 250, 'typical_area_pct': 0.30},
    'radish':       {'mode': 'weight', 'cal': 16,  'avg_portion_g': 100, 'typical_area_pct': 0.15},
    'raspberry':    {'mode': 'weight', 'cal': 52,  'avg_portion_g': 100, 'typical_area_pct': 0.15},
    'apricot':      {'mode': 'count',  'cal': 48,  'unit': 'piece',   'unit_weight_g': 35,  'typical_count': 3, 'typical_area_pct': 0.15},
    'spinach':      {'mode': 'weight', 'cal': 23,  'avg_portion_g': 100, 'typical_area_pct': 0.25},
    'sweet_potato': {'mode': 'weight', 'cal': 86,  'avg_portion_g': 150, 'typical_area_pct': 0.20},
    'turnip':       {'mode': 'weight', 'cal': 28,  'avg_portion_g': 100, 'typical_area_pct': 0.15},

    'default':    {'mode': 'weight', 'cal': 200, 'avg_portion_g': 250, 'typical_area_pct': 0.30},
}


# Maps FoodVision class names → unified FOOD_DB keys (None = skip)
FOODVISION_NAME_MAP = {
    'asparagus':       'asparagus',
    'avocados':        'avocado',
    'broccoli':        'broccoli',
    'cabbage':         'cabbage',
    'celery':          'celery',
    'cucumber':        'cucumber',
    'green_apples':    'apple',
    'green_beans':     'green_beans',
    'green_capsicum':  'capsicum',
    'green_grapes':    'grapes',
    'kiwifruit':       'kiwifruit',
    'lettuce':         'lettuce',
    'limes':           'lime',
    'peas':            'peas',
    'spinach':         'spinach',
    'Banana':          'banana',
    'Cauliflower':     'cauliflower',
    'Date':            'date',
    'Garlic':          'garlic',
    'Ginger':          'ginger',
    'Mushroom':        'mushroom',
    'Onion':           'onion',
    'Parsnip':         'parsnip',
    'Peach':           'peach',
    'Pear':            'pear',
    'Potato':          'potato',
    'Turnip':          'turnip',
    'Beetroot':        'beetroot',
    'Blackberry':      'blackberry',
    'Blueberry':       'blueberry',
    'Cherry':          'cherry',
    'Eggplant':        'eggplant',
    'Plum':            'plum',
    'Purple asparagus':'asparagus',
    'Purple grapes':   'grapes',
    'Radish':          'radish',
    'Raspberry':       'raspberry',
    'Red Apple':       'apple',
    'Red Grape':       'grapes',
    'Red cabbage':     'cabbage',
    'Red capsicum':    'capsicum',
    'Strawberry':      'strawberry',
    'Tomato':          'tomato',
    'Watermelon':      'watermelon',
    'apricot':         'apricot',
    'carrot':          'carrot',
    'corn':            'corn',
    'grapefruit':      'grapefruit',
    'lemon':           'lemon',
    'mango':           'mango',
    'nectarine':       'nectarine',
    'orange':          'orange',
    'pineapple':       'pineapple',
    'pumpkin':         'pumpkin',
    'sweet_potato':    'sweet_potato',
}


def _iou(a: list, b: list) -> float:
    xi1 = max(a[0], b[0]); yi1 = max(a[1], b[1])
    xi2 = min(a[2], b[2]); yi2 = min(a[3], b[3])
    inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _norm_name(name: str) -> str:
    return name.lower().replace(" ", "_")


class FoodDetector:
    def __init__(self, model_path='models/best.pt',
                 intl_model_path='models/best_international.pt',
                 produce_model_path='models/best_produce.pt'):
        self.model = YOLO(model_path)
        self.names = self.model.names

        base = os.path.dirname(os.path.abspath(__file__))

        intl_abs = os.path.join(base, intl_model_path)
        if os.path.exists(intl_abs):
            self.intl_model = YOLO(intl_abs)
            self.intl_names = self.intl_model.names
        else:
            self.intl_model = None
            self.intl_names = {}

        produce_abs = os.path.join(base, produce_model_path)
        if os.path.exists(produce_abs):
            self.produce_model = YOLO(produce_abs)
            self.produce_names = self.produce_model.names
        else:
            self.produce_model = None
            self.produce_names = {}

    def _boxes_from_result(self, result, names: dict,
                           name_map: dict = None) -> list:
        detections = []
        img_h, img_w = result.orig_shape
        total_img_area = float(img_h * img_w)
        for box in result.boxes:
            raw_name = names[int(box.cls)]
            if name_map is not None:
                det_name = name_map.get(raw_name)
                if det_name is None:
                    continue
            else:
                det_name = raw_name
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            detections.append({
                'name':       det_name,
                'confidence': float(box.conf),
                'bbox':       [float(x1), float(y1), float(x2), float(y2)],
                'area':       float((x2 - x1) * (y2 - y1)),
                'img_area':   total_img_area,
            })
        return detections

    def _dedup(self, candidates: list, accepted: list) -> list:
        """Return candidates that don't overlap any already-accepted detection."""
        kept = []
        for s in candidates:
            duplicate = False
            for i, p in enumerate(accepted):
                if _norm_name(s['name']) == _norm_name(p['name']) and \
                        _iou(s['bbox'], p['bbox']) > 0.5:
                    if s['confidence'] > p['confidence']:
                        accepted[i] = s
                    duplicate = True
                    break
            if not duplicate:
                kept.append(s)
        return kept

    def detect(self, image_path):
        combined = self._boxes_from_result(
            self.model.predict(image_path, conf=0.4, verbose=False)[0],
            self.names,
        )

        if self.intl_model is not None:
            secondary = self._boxes_from_result(
                self.intl_model.predict(image_path, conf=0.4, verbose=False)[0],
                self.intl_names,
            )
            combined += self._dedup(secondary, combined)

        if self.produce_model is not None:
            produce = self._boxes_from_result(
                self.produce_model.predict(image_path, conf=0.4, verbose=False)[0],
                self.produce_names,
                name_map=FOODVISION_NAME_MAP,
            )
            combined += self._dedup(produce, combined)

        return combined

    def solution(self, detections):
        # Group detections by food name, filtering low-confidence ones out
        groups: dict[str, list] = {}
        for det in detections:
            if det['confidence'] * 100 < 60.0:
                continue
            groups.setdefault(det['name'], []).append(det)

        items = []
        for name, dets in groups.items():
            info = FOOD_DB.get(name, FOOD_DB['default'])
            n_boxes   = len(dets)
            total_area = sum(d['area'] for d in dets)
            img_area   = dets[0]['img_area']
            area_pct   = total_area / img_area
            avg_conf   = sum(d['confidence'] for d in dets) / n_boxes

            if info['mode'] == 'count':
                if n_boxes > 1:
                    # Model drew separate boxes → each box is one item
                    estimated_count = n_boxes
                else:
                    # Single box may contain multiple items → estimate from area
                    single_unit_area = info['typical_area_pct'] / info['typical_count']
                    estimated_count  = max(1, round(area_pct / single_unit_area))
                    estimated_count  = min(estimated_count, info['typical_count'] * 4)

                cal_per_unit = int(info['unit_weight_g'] * info['cal'] / 100)
                grams        = estimated_count * info['unit_weight_g']
                calories     = estimated_count * cal_per_unit

                items.append({
                    'name':         name,
                    'confidence':   round(avg_conf * 100, 1),
                    'mode':         'count',
                    'amount':       estimated_count,
                    'unit':         info['unit'],
                    'cal_per_unit': cal_per_unit,
                    'calories':     calories,
                    'grams':        grams,
                    'area_pct':     round(min(area_pct * 100, 100.0), 1),
                    'count':        n_boxes,
                })

            else:  # weight mode
                scale  = area_pct / info['typical_area_pct']
                scale  = max(0.3, min(3.0, scale))
                grams  = max(25, round(int(info['avg_portion_g'] * scale) / 25) * 25)
                calories = int(grams * info['cal'] / 100)

                items.append({
                    'name':        name,
                    'confidence':  round(avg_conf * 100, 1),
                    'mode':        'weight',
                    'amount':      grams,
                    'unit':        'g',
                    'cal_per_100g': info['cal'],
                    'calories':    calories,
                    'grams':       grams,
                    'area_pct':    round(min(area_pct * 100, 100.0), 1),
                    'count':       n_boxes,
                })

        return {
            'items':           items,
            'total_calories':  sum(i['calories'] for i in items),
            'total_grams':     sum(i['grams']    for i in items),
        }