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

    'default':    {'mode': 'weight', 'cal': 200, 'avg_portion_g': 250, 'typical_area_pct': 0.30},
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
                 intl_model_path='models/best_international.pt'):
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

    def _boxes_from_result(self, result, names: dict) -> list:
        detections = []
        img_h, img_w = result.orig_shape
        total_img_area = float(img_h * img_w)
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            detections.append({
                'name':       names[int(box.cls)],
                'confidence': float(box.conf),
                'bbox':       [float(x1), float(y1), float(x2), float(y2)],
                'area':       float((x2 - x1) * (y2 - y1)),
                'img_area':   total_img_area,
                'bbox_w':     float(x2 - x1),
                'bbox_h':     float(y2 - y1),
            })
        return detections

    def detect(self, image_path):
        primary = self._boxes_from_result(
            self.model.predict(image_path, conf=0.4, verbose=False)[0],
            self.names,
        )

        if self.intl_model is None:
            return primary

        secondary = self._boxes_from_result(
            self.intl_model.predict(image_path, conf=0.4, verbose=False)[0],
            self.intl_names,
        )

        # Deduplicate: if a secondary box overlaps a primary box for the same
        # food (case-insensitive) with IoU > 0.5, keep only the higher-conf one.
        kept_secondary = []
        for s in secondary:
            duplicate = False
            for i, p in enumerate(primary):
                if _norm_name(s['name']) == _norm_name(p['name']) and \
                        _iou(s['bbox'], p['bbox']) > 0.5:
                    if s['confidence'] > p['confidence']:
                        primary[i] = s  # replace with better detection
                    duplicate = True
                    break
            if not duplicate:
                kept_secondary.append(s)

        return primary + kept_secondary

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