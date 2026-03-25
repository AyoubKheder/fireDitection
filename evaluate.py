"""
Model Evaluation Script
Generates: confusion matrix, classification report, ROC curves
"""

import os, json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_curve, auc, ConfusionMatrixDisplay)

MODEL_PATH  = 'fire_model.h5'
CLASS_PATH  = 'class_indices.json'
DATASET_DIR = '../dataset'
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32

# ── Load model & classes ──────────────────────────────────────────────────────
model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASS_PATH) as f:
    class_indices = json.load(f)
idx_to_class = {v: k for k, v in class_indices.items()}
class_names  = [idx_to_class[i] for i in range(len(idx_to_class))]

# ── Test generator ────────────────────────────────────────────────────────────
datagen = ImageDataGenerator(rescale=1./255)
test_gen = datagen.flow_from_directory(
    os.path.join(DATASET_DIR, 'test'),
    target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', shuffle=False
)

# ── Predictions ───────────────────────────────────────────────────────────────
y_pred_probs = model.predict(test_gen, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_gen.classes

# ── Classification Report ─────────────────────────────────────────────────────
print("\n" + "="*50)
print("CLASSIFICATION REPORT")
print("="*50)
print(classification_report(y_true, y_pred, target_names=class_names))

# ── Confusion Matrix ──────────────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, colorbar=False, cmap='Reds')
ax.set_title('Confusion Matrix — Fire Detection Model', fontsize=14, pad=15)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
print("Saved: confusion_matrix.png")

# ── ROC Curves ────────────────────────────────────────────────────────────────
from sklearn.preprocessing import label_binarize
y_true_bin = label_binarize(y_true, classes=list(range(len(class_names))))

fig, ax = plt.subplots(figsize=(8, 6))
colors = ['#E24B4A', '#BA7517', '#3B6D11']
for i, (cls, col) in enumerate(zip(class_names, colors)):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=col, lw=2, label=f'{cls} (AUC = {roc_auc:.3f})')

ax.plot([0,1],[0,1], 'k--', lw=1)
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves — Fire Detection Model')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=150)
print("Saved: roc_curves.png")

# ── Per-class Accuracy ────────────────────────────────────────────────────────
per_class = cm.diagonal() / cm.sum(axis=1)
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(class_names, per_class * 100, color=['#E24B4A','#BA7517','#3B6D11'])
ax.bar_label(bars, fmt='%.1f%%', padding=4, fontsize=11)
ax.set_ylim(0, 115); ax.set_ylabel('Accuracy (%)')
ax.set_title('Per-class Accuracy')
plt.tight_layout()
plt.savefig('per_class_accuracy.png', dpi=150)
print("Saved: per_class_accuracy.png")
print("\n✅ Evaluation complete.")
