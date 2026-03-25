# 🔥 Fire Detection AI — TensorFlow + Flask

Système de détection d'incendie par deep learning, entraîné sur dataset Kaggle,
avec une interface web Flask pour l'inférence en temps réel.

---

## Architecture

```
fire_detection/
├── dataset/
│   ├── download_dataset.py     ← script Kaggle
│   ├── train/fire/             ← images d'entraînement
│   ├── train/non_fire/
│   ├── train/smoke/
│   ├── test/fire/
│   └── test/non_fire/
├── model/
│   ├── train.py                ← entraînement MobileNetV2
│   ├── evaluate.py             ← métriques + courbes
│   ├── fire_model.h5           ← modèle entraîné (généré)
│   └── class_indices.json      ← mapping classes (généré)
├── app/
│   ├── app.py                  ← serveur Flask
│   ├── templates/index.html    ← interface web
│   └── static/uploads/         ← images uploadées
└── requirements.txt
```

---

## Modèle

| Composant       | Détail                          |
|-----------------|---------------------------------|
| Architecture    | MobileNetV2 (ImageNet weights)  |
| Input           | 224 × 224 × 3                   |
| Tête            | GAP → Dense(256) → Dense(128) → Softmax |
| Classes         | fire · non_fire · smoke         |
| Entraînement    | 2 phases (head → fine-tuning)   |
| Augmentation    | rotation, flip, zoom, luminosité|

---

## Installation

```bash
# 1. Créer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 2. Installer les dépendances
pip install -r requirements.txt
```

---

## Étape 1 — Télécharger le dataset Kaggle

### Option A — Via CLI Kaggle (recommandé)

```bash
# Installer l'API Kaggle
pip install kaggle

# Placer votre kaggle.json dans ~/.kaggle/
# (téléchargeable depuis kaggle.com > Account > Create API Token)

cd dataset/
python download_dataset.py --download --dataset DeepQuestAI/Fire-Detection
```

### Option B — Téléchargement manuel

1. Aller sur https://www.kaggle.com/datasets/deepquestai/fire-detection
2. Télécharger et décompresser le ZIP
3. Organiser les images dans la structure suivante :

```
dataset/
├── train/
│   ├── fire/        (images de feu)
│   ├── non_fire/    (images normales)
│   └── smoke/       (images de fumée — optionnel)
└── test/
    ├── fire/
    ├── non_fire/
    └── smoke/
```

```bash
# Créer la structure automatiquement
python dataset/download_dataset.py --setup
```

### Datasets Kaggle recommandés

| Dataset | Lien | Classes |
|---------|------|---------|
| Fire Detection (DeepQuestAI) | https://www.kaggle.com/datasets/deepquestai/fire-detection | fire, non_fire |
| Fire Dataset (phylake1337) | https://www.kaggle.com/datasets/phylake1337/fire-dataset | fire_images, non_fire_images |
| Forest Fire (kutaykutlu) | https://www.kaggle.com/datasets/kutaykutlu/forest-fire | fire, nofire |

---

## Étape 2 — Entraîner le modèle

```bash
cd model/
python train.py
```

L'entraînement se déroule en **2 phases** :
- Phase 1 (15 epochs) : seule la tête est entraînée, base gelée
- Phase 2 (jusqu'à 30 epochs) : fine-tuning des 30 dernières couches MobileNetV2

Fichiers générés :
- `model/fire_model.h5`
- `model/class_indices.json`
- `model/training_curves.png`

---

## Étape 3 — Évaluer le modèle

```bash
cd model/
python evaluate.py
```

Génère :
- `confusion_matrix.png`
- `roc_curves.png`
- `per_class_accuracy.png`
- rapport classification dans le terminal

---

## Étape 4 — Lancer l'application web

```bash
cd app/
python app.py
```

Ouvrez votre navigateur sur : **http://localhost:5000**

### Variables d'environnement

```bash
MODEL_PATH=model/fire_model.h5
CLASS_INDICES_PATH=model/class_indices.json
```

---

## API Endpoints

| Route | Méthode | Description |
|-------|---------|-------------|
| `/` | GET | Interface web |
| `/predict` | POST (multipart) | Analyse une image |
| `/model-info` | GET | Infos sur le modèle |
| `/health` | GET | Status de l'app |

### Exemple de réponse `/predict`

```json
{
  "success": true,
  "prediction": "fire",
  "confidence": 94.2,
  "risk_level": "CRITIQUE",
  "risk_color": "#E24B4A",
  "icon": "🔥",
  "title": "Feu détecté",
  "probabilities": {
    "fire": 94.2,
    "non_fire": 3.1,
    "smoke": 2.7
  },
  "actions": ["Appeler le 18...", "Évacuer..."],
  "image_url": "/static/uploads/abc123.jpg",
  "timestamp": "2025-01-15 14:32:07"
}
```

---

## Performances attendues

Avec le dataset DeepQuestAI (1700+ images) :

| Classe    | Précision | Rappel | F1   |
|-----------|-----------|--------|------|
| fire      | ~97%      | ~96%   | ~96% |
| non_fire  | ~98%      | ~99%   | ~98% |
| smoke     | ~92%      | ~91%   | ~91% |

---

## Améliorations possibles

- Ajouter la détection en temps réel via webcam (OpenCV)
- Exporter le modèle en TensorFlow Lite pour mobile
- Dockeriser l'application
- Ajouter des alertes email/SMS en cas de détection
