"""
Script de reorganisation du dataset + entrainement
Adapte pour la structure: fire_images/ et non_fire_images/
A lancer depuis: C:/Users/dell/Desktop/FireDetect/
"""

import os
import shutil
import random
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ─── CONFIG ───────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR    = os.path.join(BASE_DIR, 'fire_dataset')
FIRE_SRC       = os.path.join(DATASET_DIR, 'fire_images')
NONFIRE_SRC    = os.path.join(DATASET_DIR, 'non_fire_images')
TRAIN_DIR      = os.path.join(DATASET_DIR, 'train')
TEST_DIR       = os.path.join(DATASET_DIR, 'test')

MODEL_OUT      = os.path.join(BASE_DIR, 'fire_model.h5')
CLASS_OUT      = os.path.join(BASE_DIR, 'class_indices.json')

IMG_SIZE       = (224, 224)
BATCH_SIZE     = 32
SPLIT_RATIO    = 0.8   # 80% train, 20% test

EXTENSIONS     = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

# ─── STEP 1: Reorganise dataset ───────────────────────────────────────────────
def reorganize():
    print("\n[1/3] Organisation du dataset...")

    # Check sources
    if not os.path.exists(FIRE_SRC):
        raise FileNotFoundError(f"Dossier introuvable: {FIRE_SRC}")
    if not os.path.exists(NONFIRE_SRC):
        raise FileNotFoundError(f"Dossier introuvable: {NONFIRE_SRC}")

    # Count existing split images to avoid re-doing
    existing_train_fire = len(os.listdir(os.path.join(TRAIN_DIR, 'fire'))) if os.path.exists(os.path.join(TRAIN_DIR, 'fire')) else 0
    if existing_train_fire > 0:
        print(f"  Dataset deja organise ({existing_train_fire} images train/fire). On continue...")
        return

    # Create folders
    for split in ['train', 'test']:
        for cls in ['fire', 'non_fire']:
            os.makedirs(os.path.join(DATASET_DIR, split, cls), exist_ok=True)

    def split_and_copy(src_dir, class_name):
        files = [f for f in os.listdir(src_dir)
                 if os.path.splitext(f)[1].lower() in EXTENSIONS]
        random.shuffle(files)
        split_idx = int(len(files) * SPLIT_RATIO)
        train_files = files[:split_idx]
        test_files  = files[split_idx:]

        for f in train_files:
            shutil.copy2(os.path.join(src_dir, f),
                         os.path.join(TRAIN_DIR, class_name, f))
        for f in test_files:
            shutil.copy2(os.path.join(src_dir, f),
                         os.path.join(TEST_DIR, class_name, f))

        print(f"  {class_name}: {len(train_files)} train | {len(test_files)} test")

    split_and_copy(FIRE_SRC,    'fire')
    split_and_copy(NONFIRE_SRC, 'non_fire')
    print("  Dataset organise avec succes!")

# ─── STEP 2: Train ────────────────────────────────────────────────────────────
def train():
    print("\n[2/3] Entrainement du modele MobileNetV2...")

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        validation_split=0.15
    )
    val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.15)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='categorical', subset='training', shuffle=True
    )
    val_gen = val_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='categorical', subset='validation', shuffle=False
    )

    print(f"  Classes: {train_gen.class_indices}")
    print(f"  Train: {train_gen.samples} images | Val: {val_gen.samples} images")

    # Save class mapping
    with open(CLASS_OUT, 'w') as f:
        json.dump(train_gen.class_indices, f)

    # Build model
    base = MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights='imagenet')
    base.trainable = False

    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(len(train_gen.class_indices), activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        ModelCheckpoint(MODEL_OUT, monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, verbose=1)
    ]

    # Phase 1: head only
    print("\n  Phase 1: entrainement de la tete (base gelee)...")
    h1 = model.fit(train_gen, validation_data=val_gen, epochs=15, callbacks=callbacks, verbose=1)

    # Phase 2: fine-tune
    print("\n  Phase 2: fine-tuning des dernieres couches...")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    h2 = model.fit(
        train_gen, validation_data=val_gen,
        epochs=30, initial_epoch=len(h1.history['loss']),
        callbacks=callbacks, verbose=1
    )

    # Plot curves
    acc = h1.history['accuracy'] + h2.history['accuracy']
    val_acc = h1.history['val_accuracy'] + h2.history['val_accuracy']
    loss = h1.history['loss'] + h2.history['loss']
    val_loss = h1.history['val_loss'] + h2.history['val_loss']

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(acc, label='Train'); axes[0].plot(val_acc, label='Val')
    axes[0].set_title('Accuracy'); axes[0].legend()
    axes[1].plot(loss, label='Train'); axes[1].plot(val_loss, label='Val')
    axes[1].set_title('Loss'); axes[1].legend()
    curves_path = os.path.join(BASE_DIR, 'training_curves.png')
    plt.savefig(curves_path, dpi=150); plt.close()

    return model, train_gen.class_indices

# ─── STEP 3: Evaluate ─────────────────────────────────────────────────────────
def evaluate(model, class_indices):
    print("\n[3/3] Evaluation sur le jeu de test...")
    test_datagen = ImageDataGenerator(rescale=1./255)
    test_gen = test_datagen.flow_from_directory(
        TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='categorical', shuffle=False
    )
    if test_gen.samples == 0:
        print("  Pas d'images de test trouvees, evaluation ignoree.")
        return
    loss, acc = model.evaluate(test_gen, verbose=0)
    print(f"\n  Test Accuracy : {acc*100:.2f}%")
    print(f"  Test Loss     : {loss:.4f}")

# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)

    reorganize()
    model, class_indices = train()
    evaluate(model, class_indices)

    print(f"\nModele sauvegarde : {MODEL_OUT}")
    print(f"Classes           : {CLASS_OUT}")
    print(f"Courbes           : training_curves.png")
    print("\nLancez maintenant : python app.py")
