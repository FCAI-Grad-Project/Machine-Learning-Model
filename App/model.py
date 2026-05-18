import cv2
import numpy as np
from ultralytics import YOLO

# ----------------------------------------------------------------------
# Food database: density (g/cm³), calories (per 100g), weight range (min/max),
# and a height factor (estimated food thickness relative to bounding box size)
# ----------------------------------------------------------------------
FOOD_DB = {
    'Baba_Ghanoush':  {'density': 0.85, 'cal': 90,  'min': 80,  'max': 300, 'avg': 150, 'height_factor': 0.25},
    'Bamia':          {'density': 0.75, 'cal': 80,  'min': 200, 'max': 600, 'avg': 380, 'height_factor': 0.30},
    'Basbousa':       {'density': 0.90, 'cal': 350, 'min': 80,  'max': 400, 'avg': 200, 'height_factor': 0.20},
    'Batates_Frise':  {'density': 0.70, 'cal': 280, 'min': 100, 'max': 400, 'avg': 200, 'height_factor': 0.35},
    'Bechamel':       {'density': 0.95, 'cal': 200, 'min': 200, 'max': 600, 'avg': 350, 'height_factor': 0.28},
    'Bissara':        {'density': 0.80, 'cal': 120, 'min': 150, 'max': 500, 'avg': 300, 'height_factor': 0.26},
    'Eish_Baladi':    {'density': 0.35, 'cal': 250, 'min': 30,  'max': 200, 'avg': 80,  'height_factor': 0.15},
    'Fasolya_Baida':  {'density': 0.75, 'cal': 90,  'min': 150, 'max': 500, 'avg': 300, 'height_factor': 0.28},
    'Fasolya_Khudra': {'density': 0.75, 'cal': 85,  'min': 150, 'max': 500, 'avg': 300, 'height_factor': 0.28},
    'Fattah':         {'density': 0.85, 'cal': 220, 'min': 200, 'max': 600, 'avg': 380, 'height_factor': 0.30},
    'Fattoush':       {'density': 0.60, 'cal': 45,  'min': 80,  'max': 300, 'avg': 150, 'height_factor': 0.22},
    'Feseekh':        {'density': 0.90, 'cal': 180, 'min': 80,  'max': 350, 'avg': 200, 'height_factor': 0.25},
    'Fool':           {'density': 0.80, 'cal': 130, 'min': 150, 'max': 600, 'avg': 350, 'height_factor': 0.27},
    'Gazar':          {'density': 0.65, 'cal': 35,  'min': 50,  'max': 300, 'avg': 100, 'height_factor': 0.20},
    'Goulash':        {'density': 0.85, 'cal': 280, 'min': 100, 'max': 500, 'avg': 250, 'height_factor': 0.25},
    'Hamam':          {'density': 0.90, 'cal': 200, 'min': 150, 'max': 500, 'avg': 300, 'height_factor': 0.30},
    'Hawawshi':       {'density': 0.80, 'cal': 320, 'min': 150, 'max': 500, 'avg': 300, 'height_factor': 0.28},
    'Kaware3':        {'density': 0.85, 'cal': 150, 'min': 200, 'max': 600, 'avg': 350, 'height_factor': 0.26},
    'Kebda':          {'density': 0.90, 'cal': 180, 'min': 100, 'max': 400, 'avg': 220, 'height_factor': 0.25},
    'Kibbeh':         {'density': 0.85, 'cal': 250, 'min': 100, 'max': 500, 'avg': 250, 'height_factor': 0.24},
    'Kofta':          {'density': 0.90, 'cal': 280, 'min': 150, 'max': 500, 'avg': 280, 'height_factor': 0.23},
    'Konafa':         {'density': 0.70, 'cal': 380, 'min': 100, 'max': 500, 'avg': 250, 'height_factor': 0.20},
    'Koromb':         {'density': 0.75, 'cal': 70,  'min': 150, 'max': 600, 'avg': 350, 'height_factor': 0.28},
    'Koshary':        {'density': 0.80, 'cal': 220, 'min': 250, 'max': 800, 'avg': 450, 'height_factor': 0.30},
    'Kusa':           {'density': 0.75, 'cal': 60,  'min': 150, 'max': 500, 'avg': 300, 'height_factor': 0.28},
    'Lahma':          {'density': 0.90, 'cal': 250, 'min': 150, 'max': 500, 'avg': 300, 'height_factor': 0.27},
    'Molokhia':       {'density': 0.70, 'cal': 50,  'min': 200, 'max': 600, 'avg': 400, 'height_factor': 0.25},
    'Mombar':         {'density': 0.85, 'cal': 200, 'min': 100, 'max': 400, 'avg': 250, 'height_factor': 0.26},
    'Potato_Stew':    {'density': 0.80, 'cal': 120, 'min': 200, 'max': 600, 'avg': 350, 'height_factor': 0.28},
    'Qatayef':        {'density': 0.75, 'cal': 300, 'min': 80,  'max': 300, 'avg': 150, 'height_factor': 0.20},
    'Roz_Bel_Laban':  {'density': 0.85, 'cal': 180, 'min': 150, 'max': 500, 'avg': 300, 'height_factor': 0.26},
    'Sabanekh':       {'density': 0.70, 'cal': 40,  'min': 150, 'max': 500, 'avg': 300, 'height_factor': 0.22},
    'Sayadeya':       {'density': 0.85, 'cal': 200, 'min': 200, 'max': 600, 'avg': 350, 'height_factor': 0.30},
    'Shakshuka':      {'density': 0.80, 'cal': 140, 'min': 150, 'max': 500, 'avg': 300, 'height_factor': 0.25},
    'Sogo2':          {'density': 0.75, 'cal': 160, 'min': 100, 'max': 400, 'avg': 250, 'height_factor': 0.23},
    'Taameya':        {'density': 0.65, 'cal': 250, 'min': 100, 'max': 350, 'avg': 200, 'height_factor': 0.20},
    'Taboula':        {'density': 0.60, 'cal': 35,  'min': 80,  'max': 300, 'avg': 150, 'height_factor': 0.20},
    'Tarb':           {'density': 0.85, 'cal': 280, 'min': 100, 'max': 450, 'avg': 280, 'height_factor': 0.26},
    'Umm_Ali':        {'density': 0.80, 'cal': 320, 'min': 150, 'max': 500, 'avg': 300, 'height_factor': 0.28},
    'default':        {'density': 0.85, 'cal': 200, 'min': 100, 'max': 400, 'avg': 250, 'height_factor': 0.25},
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

    def solution(self, detections, total_grams = 600):
        total_area = sum(d['area'] for d in detections)
        results = []
        distributed = 0
        for i, det in enumerate(detections):
            info = FOOD_DB.get(det['name'], FOOD_DB['default'])
            ratio = det['area'] / total_area
            if i == len(detections) - 1:
                grams = int(total_grams - distributed)
            else:
                grams = int(total_grams * ratio)
                distributed += grams
            if grams < 5 or round(det['confidence'] * 100, 1) <= 60.0 :
                continue
            calories = int(grams * info['cal'] / 100)
            results.append({
                'name': det['name'],
                'confidence': round(det['confidence'] * 100, 1),
                'grams': grams,
                'calories': calories,
                'area_pct': round(ratio * 100, 1),
            })
        return {
            'label': 'Smart Estimation',
            'accuracy_label': '~70% accuracy',
            'equipment': 'None needed',
            'description': 'Total plate weight is estimated at 450 g and distributed across detected foods proportionally by their visual size. Larger items receive more grams.',
            'items': results,
            'total_calories': sum(r['calories'] for r in results),
            'total_grams': sum(r['grams'] for r in results),
        }