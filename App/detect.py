import argparse, json, sys
from model import FoodDetector

def main():
    parser = argparse.ArgumentParser(description="Detect food in an image")
    parser.add_argument("image", help="Path to image file")
    args = parser.parse_args()

    detector = FoodDetector("models/best.pt")
    detections = detector.detect(args.image)

    if not detections:
        print(json.dumps({"error": "No food detected"}))
        sys.exit(1)

    result = detector.solution(detections)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
