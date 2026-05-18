from flask import Flask, render_template, request, jsonify
import os, uuid, traceback
from werkzeug.utils import secure_filename
from model import FoodDetector

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED = {'png', 'jpg', 'jpeg', 'webp', 'gif'}

print("Loading model...")
detector = FoodDetector('models/best.pt')
print("Model loaded!")

DEFAULT_PLATE_WEIGHT = 600  # grams — used when no scale is available

def allowed(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400

        file = request.files['image']
        if not file or file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        if not allowed(file.filename):
            return jsonify({'error': 'Unsupported file type'}), 400

        fname = str(uuid.uuid4()) + '.' + secure_filename(file.filename).rsplit('.', 1)[-1]
        fpath = os.path.join(app.config['UPLOAD_FOLDER'], fname)
        file.save(fpath)

        detections = detector.detect(fpath)

        if not detections:
            return jsonify({
                'image_url': f'/static/uploads/{fname}',
                'error': 'No food detected in image. Try a clearer photo.'
            })

        food_names = [d['name'] for d in detections]
        result = detector.solution(detections, total_grams=DEFAULT_PLATE_WEIGHT)

        return jsonify({
            'image_url': f'/static/uploads/{fname}',
            'food_names': food_names,
            'result': result,
        })

    except Exception as e:
        return jsonify({'error': str(e), 'detail': traceback.format_exc()}), 500

if __name__ == '__main__':
    print("Open http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)