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

    'default':    {'mode': 'weight', 'cal': 200, 'avg_portion_g': 250, 'typical_area_pct': 0.30},
}


class FoodDetector:
    def __init__(self, model_path='models/best.pt'):
        self.model = YOLO(model_path)
        self.names = self.model.names

    def detect(self, image_path):
        results = self.model.predict(image_path, conf=0.4, verbose=False)[0]
        detections = []
        img_h, img_w = results.orig_shape
        total_img_area = img_h * img_w
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            area = (x2 - x1) * (y2 - y1)
            name = self.names[int(box.cls)]
            detections.append({
                'name': name,
                'confidence': float(box.conf),
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'area': float(area),
                'img_area': float(total_img_area),
                'bbox_w': float(x2 - x1),
                'bbox_h': float(y2 - y1),
            })
        return detections

    def solution(self, detections):
        results = []
        for det in detections:
            if round(det['confidence'] * 100, 1) < 60.0:
                continue

            info = FOOD_DB.get(det['name'], FOOD_DB['default'])
            area_pct = det['area'] / det['img_area']

            if info['mode'] == 'count':
                # How much area does one unit typically occupy?
                single_unit_area = info['typical_area_pct'] / info['typical_count']
                estimated_count = max(1, round(area_pct / single_unit_area))
                # Cap at 4× the typical count to avoid wild outliers
                estimated_count = min(estimated_count, info['typical_count'] * 4)

                cal_per_unit = int(info['unit_weight_g'] * info['cal'] / 100)
                grams = estimated_count * info['unit_weight_g']
                calories = estimated_count * cal_per_unit

                results.append({
                    'name': det['name'],
                    'confidence': round(det['confidence'] * 100, 1),
                    'mode': 'count',
                    'amount': estimated_count,
                    'unit': info['unit'],
                    'cal_per_unit': cal_per_unit,
                    'calories': calories,
                    'grams': grams,
                    'area_pct': round(area_pct * 100, 1),
                })

            else:  # weight mode
                scale = area_pct / info['typical_area_pct']
                # Allow up to 3× and down to 0.3× the typical portion
                scale = max(0.3, min(3.0, scale))
                grams = int(info['avg_portion_g'] * scale)
                # Round to nearest 25 g for a clean UX
                grams = max(25, round(grams / 25) * 25)
                calories = int(grams * info['cal'] / 100)

                results.append({
                    'name': det['name'],
                    'confidence': round(det['confidence'] * 100, 1),
                    'mode': 'weight',
                    'amount': grams,
                    'unit': 'g',
                    'cal_per_100g': info['cal'],
                    'calories': calories,
                    'grams': grams,
                    'area_pct': round(area_pct * 100, 1),
                })

        # Merge identical food names
        merged: dict[str, dict] = {}
        for r in results:
            if r['name'] in merged:
                m = merged[r['name']]
                m['amount']    += r['amount']
                m['grams']     += r['grams']
                m['calories']  += r['calories']
                m['area_pct']  += r['area_pct']
                m['_conf_sum'] += r['confidence']
                m['_count']    += 1
            else:
                merged[r['name']] = {**r, '_conf_sum': r['confidence'], '_count': 1}

        items = []
        for m in merged.values():
            count = m.pop('_count')
            m['confidence'] = round(m.pop('_conf_sum') / count, 1)
            m['area_pct']   = min(round(m['area_pct'], 1), 100.0)
            m['count']      = count
            items.append(m)

        return {
            'items': items,
            'total_calories': sum(i['calories'] for i in items),
            'total_grams': sum(i['grams'] for i in items),
        }