"""
Fire Detection Model - Training Script
Dataset: Kaggle Fire Detection Dataset
Model: MobileNetV2 Transfer Learning (TensorFlow/Keras)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import json

# ─── Configuration ────────────────────────────────────────────────────────────
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30
CLASSES = ['fire', 'non_fire', 'smoke']   # adapt to your dataset
DATASET_DIR = '../dataset'                 # path to dataset root
MODEL_SAVE_PATH = 'fire_model.h5'
HISTORY_SAVE_PATH = 'training_history.json'

# ─── Data Augmentation ────────────────────────────────────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
    validation_split=0.2
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, 'train'),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, 'train'),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print(f"Classes: {train_gen.class_indices}")
print(f"Train samples: {train_gen.samples} | Val samples: {val_gen.samples}")

# Save class mapping
with open('class_indices.json', 'w') as f:
    json.dump(train_gen.class_indices, f)

# ─── Model Architecture ───────────────────────────────────────────────────────
base_model = MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False   # freeze base initially

num_classes = len(train_gen.class_indices)

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

model.summary()

# ─── Callbacks ────────────────────────────────────────────────────────────────
callbacks = [
    ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-7, verbose=1)
]

# ─── Phase 1: Train head only ─────────────────────────────────────────────────
print("\n=== Phase 1: Training head layers ===")
history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=15,
    callbacks=callbacks,
    verbose=1
)

# ─── Phase 2: Fine-tune top layers ────────────────────────────────────────────
print("\n=== Phase 2: Fine-tuning top MobileNetV2 layers ===")
base_model.trainable = True
# Unfreeze only top 30 layers
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    initial_epoch=len(history1.history['loss']),
    callbacks=callbacks,
    verbose=1
)

# ─── Save history ─────────────────────────────────────────────────────────────
full_history = {
    'accuracy': history1.history['accuracy'] + history2.history['accuracy'],
    'val_accuracy': history1.history['val_accuracy'] + history2.history['val_accuracy'],
    'loss': history1.history['loss'] + history2.history['loss'],
    'val_loss': history1.history['val_loss'] + history2.history['val_loss'],
}
with open(HISTORY_SAVE_PATH, 'w') as f:
    json.dump(full_history, f)

# ─── Evaluation ───────────────────────────────────────────────────────────────
test_gen = val_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, 'test'),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)
loss, acc, auc = model.evaluate(test_gen)
print(f"\nTest Accuracy: {acc:.4f} | AUC: {auc:.4f}")

# ─── Plot Results ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(full_history['accuracy'], label='Train Accuracy')
axes[0].plot(full_history['val_accuracy'], label='Val Accuracy')
axes[0].set_title('Model Accuracy')
axes[0].legend()

axes[1].plot(full_history['loss'], label='Train Loss')
axes[1].plot(full_history['val_loss'], label='Val Loss')
axes[1].set_title('Model Loss')
axes[1].legend()

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150)
print("Training curves saved to training_curves.png")
print(f"Model saved to {MODEL_SAVE_PATH}")
