"""
Fire Detection Web Application
Flask backend with TensorFlow/Keras model inference
"""

import os
import json
import uuid
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
import tensorflow as tf
from PIL import Image

# ─── App Configuration ────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024   # 10 MB max
app.config['UPLOAD_FOLDER'] = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ─── Model Loading ────────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get('MODEL_PATH', 'model/fire_model.h5')
CLASS_INDICES_PATH = os.environ.get('CLASS_INDICES_PATH', 'model/class_indices.json')
IMG_SIZE = (224, 224)

model = None
class_names = None
idx_to_class = None

def load_model():
    global model, class_names, idx_to_class
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"✅ Model loaded from {MODEL_PATH}")

        if os.path.exists(CLASS_INDICES_PATH):
            with open(CLASS_INDICES_PATH) as f:
                class_indices = json.load(f)
            idx_to_class = {v: k for k, v in class_indices.items()}
            class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
        else:
            # Default fallback
            class_names = ['fire', 'non_fire', 'smoke']
            idx_to_class = {0: 'fire', 1: 'non_fire', 2: 'smoke'}
        print(f"✅ Classes: {class_names}")
    except Exception as e:
        print(f"⚠️  Model not found: {e}")
        print("→ Run model/train.py first to train the model")

load_model()

# ─── Risk Mapping ─────────────────────────────────────────────────────────────
RISK_CONFIG = {
    'fire': {
        'level': 'CRITIQUE',
        'color': '#E24B4A',
        'icon': '🔥',
        'title': 'Feu détecté',
        'actions': [
            'Appeler immédiatement le 18 (pompiers) ou le 112',
            'Évacuer tous les occupants du bâtiment',
            'Ne pas utiliser les ascenseurs',
            'Fermer les portes pour limiter la propagation',
            'Ne revenez jamais en arrière dans un bâtiment en feu'
        ]
    },
    'smoke': {
        'level': 'ÉLEVÉ',
        'color': '#BA7517',
        'icon': '💨',
        'title': 'Fumée détectée',
        'actions': [
            'Identifier et localiser la source de la fumée',
            'Alerter les occupants du bâtiment',
            'Appeler le 18 si la source est inconnue',
            'Évacuer si la fumée est dense ou persistante',
            'Rester bas pour éviter d\'inhaler la fumée'
        ]
    },
    'non_fire': {
        'level': 'AUCUN',
        'color': '#3B6D11',
        'icon': '✅',
        'title': 'Aucun danger détecté',
        'actions': [
            'Continuer la surveillance de routine',
            'Vérifier les détecteurs de fumée régulièrement',
            'Maintenir les extincteurs accessibles',
            'Former les occupants aux procédures d\'évacuation'
        ]
    }
}

# ─── Helpers ──────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    img = Image.open(image_path).convert('RGB')
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def predict(image_path):
    if model is None:
        # Demo mode when model not trained yet
        import random
        cls = random.choice(list(RISK_CONFIG.keys()))
        conf = round(random.uniform(0.75, 0.98), 4)
        probs = {c: round(random.uniform(0.01, 0.1), 4) for c in RISK_CONFIG}
        probs[cls] = conf
        return cls, conf, probs

    arr = preprocess_image(image_path)
    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    predicted_class = idx_to_class.get(idx, 'non_fire')
    confidence = float(preds[idx])
    probabilities = {idx_to_class.get(i, f'class_{i}'): float(p) for i, p in enumerate(preds)}
    return predicted_class, confidence, probabilities

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_route():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed'}), 400

    filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        predicted_class, confidence, probabilities = predict(filepath)
        config = RISK_CONFIG.get(predicted_class, RISK_CONFIG['non_fire'])

        result = {
            'success': True,
            'prediction': predicted_class,
            'confidence': round(confidence * 100, 1),
            'risk_level': config['level'],
            'risk_color': config['color'],
            'icon': config['icon'],
            'title': config['title'],
            'probabilities': {k: round(v * 100, 1) for k, v in probabilities.items()},
            'actions': config['actions'],
            'image_url': f"/static/uploads/{filename}",
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_status': 'trained' if model is not None else 'demo'
        }
        return jsonify(result)

    except Exception as e:
        os.remove(filepath)
        return jsonify({'error': str(e)}), 500

@app.route('/model-info')
def model_info():
    info = {
        'loaded': model is not None,
        'path': MODEL_PATH,
        'classes': class_names,
        'input_shape': str(IMG_SIZE),
        'framework': 'TensorFlow ' + tf.__version__
    }
    if model:
        info['params'] = model.count_params()
        info['layers'] = len(model.layers)
    return jsonify(info)

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None})

if __name__ == '__main__':
    print("\n🔥 Fire Detection App starting...")
    print(f"   Model: {MODEL_PATH}")
    print(f"   URL:   http://localhost:5000\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
