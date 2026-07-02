import os
import json
import threading
from pathlib import Path
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
import torch
from PIL import Image
from ultralytics import YOLO

# ──────────────────────────────────────────────────────────────────────────────
# Portion calibration — visual sizing for each food
# Nutrition data (calories + macros) is loaded from JSON files at startup
#
# mode: 'weight'  — bulk/stew foods, estimated in grams
#   avg_portion_g    : realistic average serving weight
#   typical_area_pct : fraction of image area that avg_portion occupies (0–1)
#
# mode: 'count'   — discrete items (eggs, bread, skewers …)
#   unit             : display label shown to user
#   unit_weight_g    : weight of one unit in grams
#   typical_count    : how many units appear in a normal serving photo
#   typical_area_pct : fraction of image area those typical_count units occupy
# ──────────────────────────────────────────────────────────────────────────────
PORTION_CONFIG = {
    # ── Egyptian dishes — HIGH PRIORITY (first = survive trimming) ────────────
    'koshari':           {'mode': 'weight', 'avg_portion_g': 450, 'typical_area_pct': 0.55},
    'molokhia':          {'mode': 'weight', 'avg_portion_g': 400, 'typical_area_pct': 0.45},
    'baba ghanoush':     {'mode': 'weight', 'avg_portion_g': 150, 'typical_area_pct': 0.20},
    'ful medames':       {'mode': 'weight', 'avg_portion_g': 300, 'typical_area_pct': 0.35},
    'shakshuka':         {'mode': 'weight', 'avg_portion_g': 300, 'typical_area_pct': 0.40},
    'mahshi':            {'mode': 'weight', 'avg_portion_g': 300, 'typical_area_pct': 0.40},
    'warak enab':        {'mode': 'weight', 'avg_portion_g': 250, 'typical_area_pct': 0.35},
    'bamia':             {'mode': 'weight', 'avg_portion_g': 350, 'typical_area_pct': 0.40},
    'fattoush':          {'mode': 'weight', 'avg_portion_g': 200, 'typical_area_pct': 0.35},
    'fattah':            {'mode': 'weight', 'avg_portion_g': 400, 'typical_area_pct': 0.50},
    'macarona bechamel': {'mode': 'weight', 'avg_portion_g': 350, 'typical_area_pct': 0.45},
    'mujaddara':         {'mode': 'weight', 'avg_portion_g': 300, 'typical_area_pct': 0.40},
    'shawarma':          {'mode': 'weight', 'avg_portion_g': 300, 'typical_area_pct': 0.35},
    'om ali':            {'mode': 'weight', 'avg_portion_g': 300, 'typical_area_pct': 0.40},
    'rice pudding':      {'mode': 'weight', 'avg_portion_g': 250, 'typical_area_pct': 0.35},
    'bechamel':          {'mode': 'weight', 'avg_portion_g': 300, 'typical_area_pct': 0.40},
    # ── Egyptian — count ─────────────────────────────────────────────────────
    'taameya':           {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  40, 'typical_count': 4, 'typical_area_pct': 0.20},
    'falafel':           {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  40, 'typical_count': 4, 'typical_area_pct': 0.20},
    'basbousa':          {'mode': 'count', 'unit': 'piece',    'unit_weight_g': 100, 'typical_count': 2, 'typical_area_pct': 0.20},
    'kunafa':            {'mode': 'count', 'unit': 'piece',    'unit_weight_g': 150, 'typical_count': 1, 'typical_area_pct': 0.25},
    'hawawshi':          {'mode': 'count', 'unit': 'piece',    'unit_weight_g': 200, 'typical_count': 1, 'typical_area_pct': 0.30},
    'kofta':             {'mode': 'count', 'unit': 'skewer',   'unit_weight_g':  80, 'typical_count': 2, 'typical_area_pct': 0.25},
    'shish tawook':      {'mode': 'count', 'unit': 'skewer',   'unit_weight_g': 120, 'typical_count': 2, 'typical_area_pct': 0.25},
    'eish baladi':       {'mode': 'count', 'unit': 'bread',    'unit_weight_g':  80, 'typical_count': 1, 'typical_area_pct': 0.25},
    'sambousa':          {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  60, 'typical_count': 3, 'typical_area_pct': 0.20},
    'kibbeh':            {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  80, 'typical_count': 3, 'typical_area_pct': 0.25},
    # ── International — weight ────────────────────────────────────────────────
    'rice':              {'mode': 'weight', 'avg_portion_g': 200, 'typical_area_pct': 0.30},
    'pasta':             {'mode': 'weight', 'avg_portion_g': 280, 'typical_area_pct': 0.45},
    'salad':             {'mode': 'weight', 'avg_portion_g': 200, 'typical_area_pct': 0.35},
    'fried rice':        {'mode': 'weight', 'avg_portion_g': 250, 'typical_area_pct': 0.40},
    'chicken curry':     {'mode': 'weight', 'avg_portion_g': 350, 'typical_area_pct': 0.45},
    'steak':             {'mode': 'weight', 'avg_portion_g': 225, 'typical_area_pct': 0.30},
    'roast chicken':     {'mode': 'weight', 'avg_portion_g': 200, 'typical_area_pct': 0.30},
    'french fries':      {'mode': 'weight', 'avg_portion_g': 200, 'typical_area_pct': 0.35},
    'ice cream':         {'mode': 'weight', 'avg_portion_g': 100, 'typical_area_pct': 0.20},
    'noodles':           {'mode': 'weight', 'avg_portion_g': 250, 'typical_area_pct': 0.40},
    'soup':              {'mode': 'weight', 'avg_portion_g': 300, 'typical_area_pct': 0.40},
    'sushi':             {'mode': 'weight', 'avg_portion_g': 200, 'typical_area_pct': 0.35},
    # ── International — count ─────────────────────────────────────────────────
    'egg':               {'mode': 'count', 'unit': 'egg',      'unit_weight_g':  50, 'typical_count': 2, 'typical_area_pct': 0.15},
    'fried egg':         {'mode': 'count', 'unit': 'egg',      'unit_weight_g':  55, 'typical_count': 2, 'typical_area_pct': 0.15},
    'boiled egg':        {'mode': 'count', 'unit': 'egg',      'unit_weight_g':  50, 'typical_count': 2, 'typical_area_pct': 0.10},
    'fried chicken':     {'mode': 'count', 'unit': 'piece',    'unit_weight_g': 200, 'typical_count': 1, 'typical_area_pct': 0.30},
    'pizza':             {'mode': 'count', 'unit': 'slice',    'unit_weight_g': 107, 'typical_count': 2, 'typical_area_pct': 0.35},
    'hamburger':         {'mode': 'count', 'unit': 'burger',   'unit_weight_g': 150, 'typical_count': 1, 'typical_area_pct': 0.30},
    'sandwich':          {'mode': 'count', 'unit': 'sandwich', 'unit_weight_g': 150, 'typical_count': 1, 'typical_area_pct': 0.30},
    'bread':             {'mode': 'count', 'unit': 'slice',    'unit_weight_g':  30, 'typical_count': 2, 'typical_area_pct': 0.20},
    'cake':              {'mode': 'count', 'unit': 'slice',    'unit_weight_g': 100, 'typical_count': 1, 'typical_area_pct': 0.25},
    'pancake':           {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  77, 'typical_count': 2, 'typical_area_pct': 0.25},
    'croissant':         {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  60, 'typical_count': 1, 'typical_area_pct': 0.20},
    'donut':             {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  60, 'typical_count': 1, 'typical_area_pct': 0.20},
    'chicken nugget':    {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  20, 'typical_count': 6, 'typical_area_pct': 0.30},
    'orange':            {'mode': 'count', 'unit': 'orange',   'unit_weight_g': 131, 'typical_count': 1, 'typical_area_pct': 0.20},
    'onion':             {'mode': 'count', 'unit': 'piece',    'unit_weight_g': 100, 'typical_count': 1, 'typical_area_pct': 0.15},
    # ── Produce — weight (lower priority, trimmed first if needed) ────────────
    'tomato':            {'mode': 'weight', 'avg_portion_g': 100, 'typical_area_pct': 0.15},
    'cucumber':          {'mode': 'weight', 'avg_portion_g': 100, 'typical_area_pct': 0.20},
    'apple':             {'mode': 'weight', 'avg_portion_g': 182, 'typical_area_pct': 0.20},
    'banana':            {'mode': 'weight', 'avg_portion_g': 118, 'typical_area_pct': 0.18},
    'mango':             {'mode': 'weight', 'avg_portion_g': 200, 'typical_area_pct': 0.25},
    'watermelon':        {'mode': 'weight', 'avg_portion_g': 300, 'typical_area_pct': 0.35},
    'strawberry':        {'mode': 'weight', 'avg_portion_g': 150, 'typical_area_pct': 0.20},
    'potato':            {'mode': 'weight', 'avg_portion_g': 150, 'typical_area_pct': 0.20},
    'carrot':            {'mode': 'weight', 'avg_portion_g': 100, 'typical_area_pct': 0.15},
    'broccoli':          {'mode': 'weight', 'avg_portion_g': 150, 'typical_area_pct': 0.25},
    'lettuce':           {'mode': 'weight', 'avg_portion_g':  80, 'typical_area_pct': 0.30},
    'mushroom':          {'mode': 'weight', 'avg_portion_g': 100, 'typical_area_pct': 0.20},
    'eggplant':          {'mode': 'weight', 'avg_portion_g': 200, 'typical_area_pct': 0.25},
    'spinach':           {'mode': 'weight', 'avg_portion_g': 100, 'typical_area_pct': 0.25},
    'avocado':           {'mode': 'weight', 'avg_portion_g': 150, 'typical_area_pct': 0.20},
    'grapes':            {'mode': 'weight', 'avg_portion_g': 150, 'typical_area_pct': 0.20},
    'pineapple':         {'mode': 'weight', 'avg_portion_g': 165, 'typical_area_pct': 0.30},
    'peach':             {'mode': 'weight', 'avg_portion_g': 150, 'typical_area_pct': 0.20},
    'lemon':             {'mode': 'weight', 'avg_portion_g':  58, 'typical_area_pct': 0.08},
    'rice cake':         {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  9,  'typical_count': 2, 'typical_area_pct': 0.15},
    # ── Additional YOLO-mapped foods ─────────────────────────────────────────
    'meat':              {'mode': 'weight', 'avg_portion_g': 200, 'typical_area_pct': 0.25},
    'liver':             {'mode': 'weight', 'avg_portion_g': 200, 'typical_area_pct': 0.25},
    'fish':              {'mode': 'weight', 'avg_portion_g': 200, 'typical_area_pct': 0.30},
    'sausage':           {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  60, 'typical_count': 2, 'typical_area_pct': 0.20},
    # ── Less common — lowest priority ─────────────────────────────────────────
    'cheese':            {'mode': 'weight', 'avg_portion_g':  50, 'typical_area_pct': 0.10},
    'yogurt':            {'mode': 'weight', 'avg_portion_g': 150, 'typical_area_pct': 0.20},
    'milk':              {'mode': 'weight', 'avg_portion_g': 240, 'typical_area_pct': 0.20},
    'chocolate':         {'mode': 'weight', 'avg_portion_g':  40, 'typical_area_pct': 0.15},
    'waffle':            {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  75, 'typical_count': 1, 'typical_area_pct': 0.25},
    'muffin':            {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  90, 'typical_count': 1, 'typical_area_pct': 0.20},
    'cookie':            {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  30, 'typical_count': 3, 'typical_area_pct': 0.20},
    'hot dog':           {'mode': 'count', 'unit': 'piece',    'unit_weight_g': 100, 'typical_count': 1, 'typical_area_pct': 0.20},
    'chips':             {'mode': 'weight', 'avg_portion_g':  50, 'typical_area_pct': 0.20},
    'date':              {'mode': 'count', 'unit': 'piece',    'unit_weight_g':  24, 'typical_count': 5, 'typical_area_pct': 0.20},
    'corn':              {'mode': 'count', 'unit': 'cob',      'unit_weight_g':  90, 'typical_count': 1, 'typical_area_pct': 0.20},
}

# DINO text prompt — every PORTION_CONFIG key is a detection target
VISUAL_VOCAB = list(PORTION_CONFIG.keys())
_DINO_PROMPT = " . ".join(VISUAL_VOCAB) + " ."

# Recipe names from meal_recipes.json that differ from PORTION_CONFIG keys
_RECIPE_ALIASES = {
    "shish tawook":      "shish tawook (chicken skewers)",
    "kofta":             "kofta kebabs",
    "mahshi":            "mahshi (stuffed vegetables)",
    "warak enab":        "stuffed vine leaves (warak enab)",
    "bamia":             "okra stew (bamia)",
    "ful medames":       "alexandrian foul medames",
    "macarona bechamel": "macarona bechamel",
}

_SKIP_INGREDIENT_TYPES = {"Spice & Herb", "Condiment"}

# Hardcoded fallbacks for foods whose names don't match the verbose JSON entries
# (e.g. JSON has "Raw Bananas" not "banana", "Without Added Salt Pasta" not "pasta")
# Only used when the JSON lookup returns nothing.
_NUTRITION_FALLBACKS: dict[str, dict] = {
    # Egyptian specialties absent from JSON files
    'basbousa':          {'cal_per_100g': 350, 'protein_per_100g': 4.5,  'fat_per_100g': 12.0, 'carbs_per_100g': 58.0, 'avg_portion_g': 100},
    'eish baladi':       {'cal_per_100g': 250, 'protein_per_100g': 8.5,  'fat_per_100g': 1.5,  'carbs_per_100g': 52.0, 'avg_portion_g': 80},
    'kunafa':            {'cal_per_100g': 380, 'protein_per_100g': 6.0,  'fat_per_100g': 18.0, 'carbs_per_100g': 50.0, 'avg_portion_g': 150},
    'taameya':           {'cal_per_100g': 250, 'protein_per_100g': 10.0, 'fat_per_100g': 12.0, 'carbs_per_100g': 28.0, 'avg_portion_g': 160},
    'sambousa':          {'cal_per_100g': 280, 'protein_per_100g': 8.0,  'fat_per_100g': 14.0, 'carbs_per_100g': 32.0, 'avg_portion_g': 120},
    'kibbeh':            {'cal_per_100g': 250, 'protein_per_100g': 12.0, 'fat_per_100g': 12.0, 'carbs_per_100g': 25.0, 'avg_portion_g': 240},
    'bechamel':          {'cal_per_100g': 200, 'protein_per_100g': 6.0,  'fat_per_100g': 12.0, 'carbs_per_100g': 18.0, 'avg_portion_g': 300},
    'macarona bechamel': {'cal_per_100g': 210, 'protein_per_100g': 7.0,  'fat_per_100g': 11.0, 'carbs_per_100g': 22.0, 'avg_portion_g': 350},
    'fattah':            {'cal_per_100g': 155, 'protein_per_100g': 8.0,  'fat_per_100g': 5.0,  'carbs_per_100g': 20.0, 'avg_portion_g': 400},
    'fattoush':          {'cal_per_100g':  45, 'protein_per_100g': 1.5,  'fat_per_100g': 2.5,  'carbs_per_100g': 5.0,  'avg_portion_g': 200},
    'rice pudding':      {'cal_per_100g': 180, 'protein_per_100g': 5.0,  'fat_per_100g': 6.0,  'carbs_per_100g': 27.0, 'avg_portion_g': 250},
    'om ali':            {'cal_per_100g': 320, 'protein_per_100g': 6.0,  'fat_per_100g': 16.0, 'carbs_per_100g': 40.0, 'avg_portion_g': 300},
    'shawarma':          {'cal_per_100g': 210, 'protein_per_100g': 18.0, 'fat_per_100g': 10.0, 'carbs_per_100g': 14.0, 'avg_portion_g': 300},
    # Staples — JSON uses verbose USDA names, not simple ones
    'rice':              {'cal_per_100g': 130, 'protein_per_100g': 2.7,  'fat_per_100g': 0.3,  'carbs_per_100g': 28.0, 'avg_portion_g': 200},
    'pasta':             {'cal_per_100g': 158, 'protein_per_100g': 5.8,  'fat_per_100g': 0.9,  'carbs_per_100g': 31.0, 'avg_portion_g': 280},
    'noodles':           {'cal_per_100g': 138, 'protein_per_100g': 4.5,  'fat_per_100g': 2.0,  'carbs_per_100g': 26.0, 'avg_portion_g': 250},
    'fried rice':        {'cal_per_100g': 163, 'protein_per_100g': 3.8,  'fat_per_100g': 5.3,  'carbs_per_100g': 26.0, 'avg_portion_g': 250},
    'chicken curry':     {'cal_per_100g': 150, 'protein_per_100g': 12.0, 'fat_per_100g': 8.0,  'carbs_per_100g': 8.0,  'avg_portion_g': 350},
    'steak':             {'cal_per_100g': 271, 'protein_per_100g': 26.0, 'fat_per_100g': 17.0, 'carbs_per_100g': 0.0,  'avg_portion_g': 225},
    'roast chicken':     {'cal_per_100g': 215, 'protein_per_100g': 27.0, 'fat_per_100g': 11.0, 'carbs_per_100g': 0.0,  'avg_portion_g': 200},
    'salad':             {'cal_per_100g':  20, 'protein_per_100g': 1.2,  'fat_per_100g': 0.3,  'carbs_per_100g': 3.5,  'avg_portion_g': 200},
    'soup':              {'cal_per_100g':  40, 'protein_per_100g': 2.5,  'fat_per_100g': 1.5,  'carbs_per_100g': 5.0,  'avg_portion_g': 300},
    'sushi':             {'cal_per_100g': 145, 'protein_per_100g': 5.8,  'fat_per_100g': 1.0,  'carbs_per_100g': 28.0, 'avg_portion_g': 200},
    'ice cream':         {'cal_per_100g': 207, 'protein_per_100g': 3.5,  'fat_per_100g': 11.0, 'carbs_per_100g': 24.0, 'avg_portion_g': 100},
    'milk':              {'cal_per_100g':  61, 'protein_per_100g': 3.2,  'fat_per_100g': 3.3,  'carbs_per_100g': 4.8,  'avg_portion_g': 240},
    'chips':             {'cal_per_100g': 536, 'protein_per_100g': 7.0,  'fat_per_100g': 35.0, 'carbs_per_100g': 53.0, 'avg_portion_g': 50},
    'chocolate':         {'cal_per_100g': 546, 'protein_per_100g': 5.0,  'fat_per_100g': 31.0, 'carbs_per_100g': 60.0, 'avg_portion_g': 40},
    'yogurt':            {'cal_per_100g':  59, 'protein_per_100g': 10.0, 'fat_per_100g': 0.4,  'carbs_per_100g': 3.6,  'avg_portion_g': 150},
    'cheese':            {'cal_per_100g': 400, 'protein_per_100g': 25.0, 'fat_per_100g': 33.0, 'carbs_per_100g': 1.3,  'avg_portion_g': 50},
    # Fruits
    'apple':             {'cal_per_100g':  52, 'protein_per_100g': 0.3,  'fat_per_100g': 0.2,  'carbs_per_100g': 14.0, 'avg_portion_g': 182},
    'banana':            {'cal_per_100g':  89, 'protein_per_100g': 1.1,  'fat_per_100g': 0.3,  'carbs_per_100g': 23.0, 'avg_portion_g': 118},
    'mango':             {'cal_per_100g':  60, 'protein_per_100g': 0.8,  'fat_per_100g': 0.4,  'carbs_per_100g': 15.0, 'avg_portion_g': 200},
    'watermelon':        {'cal_per_100g':  30, 'protein_per_100g': 0.6,  'fat_per_100g': 0.2,  'carbs_per_100g': 7.6,  'avg_portion_g': 300},
    'strawberry':        {'cal_per_100g':  32, 'protein_per_100g': 0.7,  'fat_per_100g': 0.3,  'carbs_per_100g': 7.7,  'avg_portion_g': 150},
    'grapes':            {'cal_per_100g':  67, 'protein_per_100g': 0.6,  'fat_per_100g': 0.4,  'carbs_per_100g': 17.0, 'avg_portion_g': 150},
    'orange':            {'cal_per_100g':  47, 'protein_per_100g': 0.9,  'fat_per_100g': 0.1,  'carbs_per_100g': 12.0, 'avg_portion_g': 131},
    'lemon':             {'cal_per_100g':  29, 'protein_per_100g': 1.1,  'fat_per_100g': 0.3,  'carbs_per_100g': 9.3,  'avg_portion_g': 58},
    'peach':             {'cal_per_100g':  39, 'protein_per_100g': 0.9,  'fat_per_100g': 0.3,  'carbs_per_100g': 10.0, 'avg_portion_g': 150},
    # Vegetables
    'tomato':            {'cal_per_100g':  18, 'protein_per_100g': 0.9,  'fat_per_100g': 0.2,  'carbs_per_100g': 3.9,  'avg_portion_g': 100},
    'potato':            {'cal_per_100g':  77, 'protein_per_100g': 2.0,  'fat_per_100g': 0.1,  'carbs_per_100g': 17.0, 'avg_portion_g': 150},
    'carrot':            {'cal_per_100g':  41, 'protein_per_100g': 0.9,  'fat_per_100g': 0.2,  'carbs_per_100g': 10.0, 'avg_portion_g': 100},
    'lettuce':           {'cal_per_100g':  15, 'protein_per_100g': 1.4,  'fat_per_100g': 0.2,  'carbs_per_100g': 2.9,  'avg_portion_g': 80},
    'mushroom':          {'cal_per_100g':  22, 'protein_per_100g': 3.1,  'fat_per_100g': 0.3,  'carbs_per_100g': 3.3,  'avg_portion_g': 100},
    'eggplant':          {'cal_per_100g':  25, 'protein_per_100g': 1.0,  'fat_per_100g': 0.2,  'carbs_per_100g': 5.9,  'avg_portion_g': 200},
    'onion':             {'cal_per_100g':  40, 'protein_per_100g': 1.1,  'fat_per_100g': 0.1,  'carbs_per_100g': 9.3,  'avg_portion_g': 100},
    'corn':              {'cal_per_100g':  86, 'protein_per_100g': 3.3,  'fat_per_100g': 1.4,  'carbs_per_100g': 19.0, 'avg_portion_g': 90},
    'rice cake':         {'cal_per_100g': 387, 'protein_per_100g': 7.9,  'fat_per_100g': 2.8,  'carbs_per_100g': 81.0, 'avg_portion_g': 9},
    'meat':              {'cal_per_100g': 250, 'protein_per_100g': 26.0, 'fat_per_100g': 17.0, 'carbs_per_100g': 0.0,  'avg_portion_g': 200},
    'liver':             {'cal_per_100g': 175, 'protein_per_100g': 27.0, 'fat_per_100g': 5.0,  'carbs_per_100g': 4.0,  'avg_portion_g': 200},
    'fish':              {'cal_per_100g': 130, 'protein_per_100g': 22.0, 'fat_per_100g': 5.0,  'carbs_per_100g': 0.0,  'avg_portion_g': 200},
    'sausage':           {'cal_per_100g': 300, 'protein_per_100g': 12.0, 'fat_per_100g': 26.0, 'carbs_per_100g': 3.0,  'avg_portion_g': 120},
    # Protein / eggs / meat
    'boiled egg':        {'cal_per_100g': 155, 'protein_per_100g': 13.0, 'fat_per_100g': 11.0, 'carbs_per_100g': 1.1,  'avg_portion_g': 100},
    'chicken nugget':    {'cal_per_100g': 250, 'protein_per_100g': 15.0, 'fat_per_100g': 15.0, 'carbs_per_100g': 15.0, 'avg_portion_g': 120},
    # Bakery / fast food
    'bread':             {'cal_per_100g': 265, 'protein_per_100g': 9.0,  'fat_per_100g': 3.2,  'carbs_per_100g': 49.0, 'avg_portion_g': 60},
    'pizza':             {'cal_per_100g': 266, 'protein_per_100g': 11.0, 'fat_per_100g': 10.0, 'carbs_per_100g': 33.0, 'avg_portion_g': 214},
    'hamburger':         {'cal_per_100g': 295, 'protein_per_100g': 17.0, 'fat_per_100g': 14.0, 'carbs_per_100g': 24.0, 'avg_portion_g': 150},
    'hot dog':           {'cal_per_100g': 290, 'protein_per_100g': 11.0, 'fat_per_100g': 26.0, 'carbs_per_100g': 2.0,  'avg_portion_g': 100},
    'sandwich':          {'cal_per_100g': 200, 'protein_per_100g': 10.0, 'fat_per_100g': 8.0,  'carbs_per_100g': 24.0, 'avg_portion_g': 150},
    'cake':              {'cal_per_100g': 350, 'protein_per_100g': 5.0,  'fat_per_100g': 14.0, 'carbs_per_100g': 52.0, 'avg_portion_g': 100},
    'donut':             {'cal_per_100g': 452, 'protein_per_100g': 5.0,  'fat_per_100g': 25.0, 'carbs_per_100g': 51.0, 'avg_portion_g': 60},
    'croissant':         {'cal_per_100g': 406, 'protein_per_100g': 8.2,  'fat_per_100g': 21.0, 'carbs_per_100g': 45.0, 'avg_portion_g': 60},
    'waffle':            {'cal_per_100g': 291, 'protein_per_100g': 7.9,  'fat_per_100g': 14.0, 'carbs_per_100g': 33.0, 'avg_portion_g': 75},
    'pancake':           {'cal_per_100g': 227, 'protein_per_100g': 6.4,  'fat_per_100g': 9.6,  'carbs_per_100g': 28.0, 'avg_portion_g': 154},
    'muffin':            {'cal_per_100g': 370, 'protein_per_100g': 5.5,  'fat_per_100g': 18.0, 'carbs_per_100g': 48.0, 'avg_portion_g': 90},
    'cookie':            {'cal_per_100g': 480, 'protein_per_100g': 5.5,  'fat_per_100g': 22.0, 'carbs_per_100g': 64.0, 'avg_portion_g': 90},
    'date':              {'cal_per_100g': 282, 'protein_per_100g': 2.5,  'fat_per_100g': 0.4,  'carbs_per_100g': 75.0, 'avg_portion_g': 120},
}

_NUTRITION_DEFAULT = {
    "cal_per_100g":      200,
    "protein_per_100g":  5.0,
    "fat_per_100g":      8.0,
    "carbs_per_100g":   25.0,
    "avg_portion_g":    200,
}

_PORTION_DEFAULT = {
    "mode":             "weight",
    "avg_portion_g":    200,
    "typical_area_pct": 0.20,
}

CONTAINER_CAPACITY_G = {
    'cup':        200,
    'bowl':       400,
    'plate':      500,
    'container':  300,
    'box':        400,
    'tray':       600,
}

REFERENCE_REAL_CM = {
    'spoon': 18.0,
    'fork':  18.0,
    'knife': 22.0,
}

FOOD_DEPTH_G_PER_CM2 = {
    'default':            0.60,
    'koshari':            0.90,
    'molokhia':           0.80,
    'bamia':              0.80,
    'chicken curry':      0.75,
    'soup':               0.50,
    'rice pudding':       0.70,
    'bechamel':           0.70,
    'macarona bechamel':  0.85,
    'om ali':             0.65,
    'salad':              0.30,
    'fattoush':           0.30,
    'rice':               0.80,
    'fried rice':         0.80,
}

_CONTAINER_LABELS = {'plate', 'bowl', 'cup', 'container', 'box', 'tray'}
_REFERENCE_LABELS = {'spoon', 'fork', 'knife'}

# English terms DINO understands → canonical PORTION_CONFIG key
# Appended to the DINO prompt so DINO can fire on the English name, then remapped
_DINO_ALIASES = {
    # Egyptian dishes — descriptive English so DINO has a visual anchor
    'rice lentils pasta tomato':  'koshari',
    'green herb soup':            'molokhia',
    'eggplant dip':               'baba ghanoush',
    'fava bean stew':             'ful medames',
    'eggs in tomato sauce':       'shakshuka',
    'stuffed vegetables':         'mahshi',
    'stuffed grape leaves':       'warak enab',
    'okra stew':                  'bamia',
    'crispy bread salad':         'fattoush',
    'rice meat stew bread':       'fattah',
    'pasta cream sauce baked':    'macarona bechamel',
    'lentils rice onion':         'mujaddara',
    'meat wrap sandwich':         'shawarma',
    'bread pudding cream':        'om ali',
    'semolina cake':              'basbousa',
    'shredded pastry cheese':     'kunafa',
    'meat pastry roll':           'hawawshi',
    'ground meat skewers':        'kofta',
    'chicken skewers':            'shish tawook',
    'pita bread':                 'eish baladi',
    'fried pastry triangle':      'sambousa',
    'fried chickpea balls':       'taameya',
    'fried falafel':              'falafel',
    'bulgur meat balls':          'kibbeh',
    'bechamel pasta bake':        'bechamel',
    # Generic labels — more specific to reduce false positives
    'cooked meat pieces':         'meat',
    'grilled fish fillet':        'fish',
    'pan fried liver':            'liver',
    'cooked sausage links':       'sausage',
}


def _build_nutrition_map(db_dir: str) -> dict:
    base = Path(db_dir)
    result: dict[str, dict] = {}

    def _norm(name: str) -> str:
        return name.lower().strip()

    def _entry(cal, protein, fat, carbs, portion_g):
        return {
            "cal_per_100g":      cal,
            "protein_per_100g":  protein,
            "fat_per_100g":      fat,
            "carbs_per_100g":    carbs,
            "avg_portion_g":     portion_g,
        }

    # 1. ingredients_clean.json — already per-100g
    path = base / "ingredients_clean.json"
    if path.exists():
        for item in json.loads(path.read_text(encoding="utf-8")):
            if item.get("ingredient_type") in _SKIP_INGREDIENT_TYPES:
                continue
            result[_norm(item["name"])] = _entry(
                item["calories_per_100g"],
                item["protein_per_100g"],
                item["fat_per_100g"],
                item["carbs_per_100g"],
                item["base_unit_weight"],
            )

    # 2. meal_recipes.json — calculate per-100g from macros/serving
    path = base / "meal_recipes.json"
    if path.exists():
        for recipe in json.loads(path.read_text(encoding="utf-8")):
            serving = recipe["serving_size"]
            if serving <= 0:
                continue
            p, c, f = recipe["protein_grams"], recipe["carb_grams"], recipe["fat_grams"]
            cal_total = p * 4 + c * 4 + f * 9
            result[_norm(recipe["name"])] = _entry(
                round(cal_total / serving * 100),
                round(p / serving * 100, 1),
                round(f / serving * 100, 1),
                round(c / serving * 100, 1),
                serving,
            )

    # 3. restaurant_nutrition.json — calculate per-100g from calories/serving_weight
    path = base / "restaurant_nutrition.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        for restaurant in data.get("restaurants", []):
            for item in restaurant.get("items", []):
                w = item.get("serving_weight_g")
                if not w:
                    continue
                cal = item["calories"]
                p_g = item.get("protein_g") or 0
                f_g = item.get("fat_g") or 0
                c_g = item.get("carbs_g") or 0
                result[_norm(item["name"])] = _entry(
                    round(cal / w * 100),
                    round(p_g / w * 100, 1),
                    round(f_g / w * 100, 1),
                    round(c_g / w * 100, 1),
                    w,
                )

    # Resolve aliases: map short PORTION_CONFIG keys → long recipe names
    for short_key, long_key in _RECIPE_ALIASES.items():
        if short_key not in result and _norm(long_key) in result:
            result[short_key] = result[_norm(long_key)]

    # Fill any remaining gaps with hardcoded values
    for key, val in _NUTRITION_FALLBACKS.items():
        if key not in result:
            result[key] = val

    return result


# Maps YOLO class names (lowercased, underscores→spaces) → PORTION_CONFIG keys
_YOLO_NAME_MAP = {
    'koshary':      'koshari',
    'boiled_eggs':  'boiled egg',
    'boiled eggs':  'boiled egg',
    'fried_potato': 'french fries',
    'fried potato': 'french fries',
    'konafa':       'kunafa',
    'fool':         'ful medames',
    'lahma':        'meat',
    'hamam':        'roast chicken',
    'koromb':       'mahshi',
    'qatayef':      'pancake',
    'kusa':         'eggplant',
    'sabanekh':     'spinach',
    'kebda':        'liver',
    'sayadeya':     'fish',
    'fasolya baida':  'soup',
    'fasolya khudra': 'soup',
    'kaware3':      'soup',
    'bissara':      'soup',
    'sogo2':        'sausage',
    'mombar':       'sausage',
    'tarb':         'meat',
    'mahalabia':    'rice pudding',
    'batates frise': 'french fries',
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


class FoodDetector:
    def __init__(self):
        base   = os.path.dirname(os.path.abspath(__file__))
        db_dir = os.path.join(base, "..", "Datasets")
        self.nutrition_map = _build_nutrition_map(db_dir)

        # Primary: YOLO Egyptian model (fast, trained on Egyptian dishes)
        yolo_path = os.path.join(base, "models", "best.pt")
        if os.path.exists(yolo_path):
            self.yolo = YOLO(yolo_path)
            self.yolo_names = self.yolo.names
        else:
            self.yolo = None
            self.yolo_names = {}

        # Secondary: Grounding DINO (open-vocabulary, catches everything else)
        model_id = "IDEA-Research/grounding-dino-base"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dino.to(self.device)
        self.dino.eval()

        # Context terms are fixed and must always fit — reserve their token cost first,
        # then fill the remaining budget with food vocab (aliases first, misc last).
        _CONTEXT_TERMS = "plate . bowl . cup . container . box . tray . spoon . fork . knife ."
        _ctx_tokens  = len(self.processor.tokenizer.encode(_CONTEXT_TERMS))
        _food_budget = 254 - _ctx_tokens   # 254 = 256 hard limit minus [CLS]/[SEP]

        _alias_keys = list(_DINO_ALIASES.keys())
        _intl_priority = [
            'pizza', 'hamburger', 'sandwich', 'fried chicken', 'french fries',
            'steak', 'rice', 'pasta', 'fried rice', 'chicken curry', 'noodles',
            'sushi', 'ice cream', 'egg', 'fried egg', 'boiled egg', 'chicken nugget',
            'pancake', 'waffle', 'croissant', 'donut', 'cake', 'muffin', 'cookie',
            'hot dog', 'bread', 'salad', 'rice pudding', 'baba ghanoush',
        ]
        _produce = [
            'apple', 'banana', 'mango', 'watermelon', 'strawberry', 'grapes',
            'orange', 'lemon', 'peach', 'pineapple', 'tomato', 'cucumber',
            'potato', 'carrot', 'broccoli', 'lettuce', 'mushroom', 'spinach',
            'avocado', 'onion', 'corn', 'date',
        ]
        _misc = ['milk', 'yogurt', 'cheese', 'chocolate', 'chips', 'rice cake']
        vocab = _alias_keys + _intl_priority + _produce + _misc
        while True:
            food_part = " . ".join(vocab) + " ."
            if len(self.processor.tokenizer.encode(food_part)) <= _food_budget:
                break
            vocab.pop()
        self._dino_prompt = food_part + " " + _CONTEXT_TERMS
        assert len(self.processor.tokenizer.encode(self._dino_prompt)) <= 256, \
            "Combined DINO prompt exceeds BERT 256-token limit"

        self._tls = threading.local()

    def _yolo_to_key(self, raw_name: str) -> str:
        norm = raw_name.lower().replace("_", " ")
        return _YOLO_NAME_MAP.get(norm) or _YOLO_NAME_MAP.get(raw_name.lower()) or norm

    def _dedup(self, candidates: list, accepted: list) -> list:
        kept = []
        for cand in candidates:
            overlap = any(_iou(cand["bbox"], acc["bbox"]) > 0.45 for acc in accepted)
            if not overlap:
                kept.append(cand)
        return kept

    def _estimate_grams(self, name: str, food_area: float, img_area: float,
                        portion: dict, nutrition: dict, ctx: dict | None = None) -> tuple:
        if ctx is None:
            ctx = getattr(self._tls, "_context", {})
        methods = []

        cont = ctx.get("container")
        if cont and cont["area"] > 0:
            capacity = CONTAINER_CAPACITY_G.get(cont["name"], 300)
            fill     = min(food_area / cont["area"], 1.0)
            methods.append(("container", capacity * fill))

        ref = ctx.get("reference")
        if ref:
            x1, y1, x2, y2 = ref["bbox"]
            ref_px   = max(x2 - x1, y2 - y1)
            real_cm  = REFERENCE_REAL_CM.get(ref["name"], 18.0)
            if ref_px > 0:
                px_per_cm     = ref_px / real_cm
                food_area_cm2 = food_area / (px_per_cm ** 2)
                depth         = FOOD_DEPTH_G_PER_CM2.get(name, FOOD_DEPTH_G_PER_CM2["default"])
                methods.append(("reference", food_area_cm2 * depth))

        area_pct = food_area / img_area
        avg_g    = portion.get("avg_portion_g", nutrition.get("avg_portion_g", 200))
        scale    = max(0.3, min(3.0, area_pct / portion["typical_area_pct"]))
        methods.append(("area", avg_g * scale))

        if len(methods) == 1:
            label, raw = methods[0]
        elif len(methods) == 2:
            label, raw = methods[0]
        else:
            raw   = 0.6 * methods[0][1] + 0.4 * methods[1][1]
            label = "container+reference"

        return max(25, (int(raw) // 25) * 25), label

    def detect(self, image_path: str) -> list:
        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size
        total_area = float(img_w * img_h)
        detections: list = []

        # ── 1. YOLO: Egyptian food model ─────────────────────────────────────
        if self.yolo is not None:
            result = self.yolo.predict(image_path, conf=0.25, verbose=False)[0]
            for box in result.boxes:
                raw  = self.yolo_names[int(box.cls)]
                name = self._yolo_to_key(raw)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                detections.append({
                    "name":       name,
                    "confidence": float(box.conf),
                    "bbox":       [x1, y1, x2, y2],
                    "area":       float((x2 - x1) * (y2 - y1)),
                    "img_area":   total_area,
                })

        # ── 2. DINO: single combined pass — food vocab + context terms ───────
        inputs = self.processor(
            images=image, text=self._dino_prompt, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            outputs = self.dino(**inputs)
        dino_results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=0.30,
            text_threshold=0.25,
            target_sizes=[(img_h, img_w)],
        )[0]
        dino_dets  = []
        containers = []
        references = []
        for score, label, box in zip(
            dino_results["scores"], dino_results["labels"], dino_results["boxes"]
        ):
            name = label.strip()
            x1, y1, x2, y2 = box.tolist()
            if name in _CONTAINER_LABELS:
                containers.append({
                    "name": name, "confidence": float(score),
                    "bbox": [x1, y1, x2, y2],
                    "area": float((x2 - x1) * (y2 - y1)),
                })
            elif name in _REFERENCE_LABELS:
                references.append({
                    "name": name, "confidence": float(score),
                    "bbox": [x1, y1, x2, y2],
                    "area": float((x2 - x1) * (y2 - y1)),
                })
            else:
                name = _DINO_ALIASES.get(name, name)
                if name not in PORTION_CONFIG:
                    continue
                dino_dets.append({
                    "name":       name,
                    "confidence": float(score),
                    "bbox":       [x1, y1, x2, y2],
                    "area":       float((x2 - x1) * (y2 - y1)),
                    "img_area":   total_area,
                })
        detections += self._dedup(dino_dets, detections)

        self._tls._context = {
            "container": max(containers, key=lambda x: x["area"])       if containers else None,
            "reference": max(references, key=lambda x: x["confidence"]) if references else None,
        }
        return detections

    def solution(self, detections: list, ctx: dict | None = None) -> dict:
        if ctx is None:
            ctx = getattr(self._tls, "_context", {})
        groups: dict[str, list] = {}
        for det in detections:
            if det["confidence"] * 100 < 35.0:
                continue
            groups.setdefault(det["name"], []).append(det)

        items = []
        for name, dets in groups.items():
            portion   = PORTION_CONFIG.get(name, _PORTION_DEFAULT)
            nutrition = self.nutrition_map.get(name, _NUTRITION_DEFAULT)

            n_boxes    = len(dets)
            total_area = sum(d["area"] for d in dets)
            img_area   = dets[0]["img_area"]
            area_pct   = total_area / img_area
            avg_conf   = sum(d["confidence"] for d in dets) / n_boxes

            if portion["mode"] == "count":
                if n_boxes > 1:
                    estimated_count = n_boxes
                else:
                    single_unit_area = portion["typical_area_pct"] / portion["typical_count"]
                    estimated_count  = max(1, round(area_pct / single_unit_area))
                    estimated_count  = min(estimated_count, portion["typical_count"] * 4)

                unit_w   = portion["unit_weight_g"]
                grams    = estimated_count * unit_w
                cal_unit = int(unit_w * nutrition["cal_per_100g"] / 100)
                calories = estimated_count * cal_unit

                items.append({
                    "name":               name,
                    "confidence":         round(avg_conf * 100, 1),
                    "mode":               "count",
                    "amount":             estimated_count,
                    "unit":               portion["unit"],
                    "cal_per_unit":       cal_unit,
                    "calories":           calories,
                    "grams":              grams,
                    "protein_g":          round(nutrition["protein_per_100g"] * grams / 100, 1),
                    "fat_g":              round(nutrition["fat_per_100g"]     * grams / 100, 1),
                    "carbs_g":            round(nutrition["carbs_per_100g"]   * grams / 100, 1),
                    "area_pct":           round(min(area_pct * 100, 100.0), 1),
                    "count":              n_boxes,
                    "estimation_method":  "count",
                })

            else:
                grams, est_method = self._estimate_grams(
                    name, total_area, img_area, portion, nutrition, ctx=ctx
                )
                calories = int(grams * nutrition["cal_per_100g"] / 100)

                items.append({
                    "name":               name,
                    "confidence":         round(avg_conf * 100, 1),
                    "mode":               "weight",
                    "amount":             grams,
                    "unit":               "g",
                    "cal_per_100g":       nutrition["cal_per_100g"],
                    "calories":           calories,
                    "grams":              grams,
                    "protein_g":          round(nutrition["protein_per_100g"] * grams / 100, 1),
                    "fat_g":              round(nutrition["fat_per_100g"]     * grams / 100, 1),
                    "carbs_g":            round(nutrition["carbs_per_100g"]   * grams / 100, 1),
                    "area_pct":           round(min(area_pct * 100, 100.0), 1),
                    "count":              n_boxes,
                    "estimation_method":  est_method,
                })

        methods_used = {i.get("estimation_method") for i in items}
        if "container+reference" in methods_used:
            quality = "high"
        elif methods_used & {"container", "reference"}:
            quality = "medium"
        else:
            quality = "low"

        return {
            "items":                       items,
            "total_calories":              sum(i["calories"]  for i in items),
            "total_grams":                 sum(i["grams"]     for i in items),
            "total_protein_g":             round(sum(i["protein_g"] for i in items), 1),
            "total_fat_g":                 round(sum(i["fat_g"]     for i in items), 1),
            "total_carbs_g":               round(sum(i["carbs_g"]   for i in items), 1),
            "estimation_quality":          quality,
            "requires_portion_confirmation": True,
        }
