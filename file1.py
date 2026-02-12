# ============================================================
# DOMAIN-ADAPTIVE WAFER MAP DEFECT CLASSIFICATION (FULL EXPERIMENT PIPELINE)
# ============================================================

# -------------------------
# 1. IMPORT LIBRARIES
# -------------------------

import os
import numpy as np
from PIL import Image
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

# -------------------------
# 2. LOAD DATASET
# -------------------------

dataset_path = "C:\\Users\\ASUS\\Documents\\semiconductor_faultDetecttion\\archive\\WM811k_Dataset"

classes = os.listdir(dataset_path)
print("Defect Classes:", classes)

images, labels = [], []

for label, class_name in enumerate(classes):
    class_folder = os.path.join(dataset_path, class_name)
    for file in os.listdir(class_folder):
        img = Image.open(os.path.join(class_folder, file)).convert("L")
        img = img.resize((64, 64))
        images.append(np.array(img))
        labels.append(label)

X = np.array(images) / 255.0
y = np.array(labels)

X = X.reshape(-1, 64, 64, 1)

print("Dataset shape:", X.shape)

# -------------------------
# 3. SOURCE–TARGET SPLIT
# -------------------------

X_source, X_target_base, y_source, y_target_base = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# -------------------------
# 4. DOMAIN SHIFT (TARGET DOMAIN)
# -------------------------

def create_domain_shift(images):
    shifted = []
    for img in images:
        img = img.squeeze()
        img = np.clip(img + np.random.normal(0, 0.05, img.shape), 0, 1)
        img = cv2.GaussianBlur(img, (5,5), 0)
        h, w = img.shape
        M = cv2.getRotationMatrix2D((w//2, h//2), 5, 1)
        img = cv2.warpAffine(img, M, (w, h))
        shifted.append(img)
    return np.array(shifted).reshape(-1,64,64,1)

X_target = create_domain_shift(X_target_base)
y_target = y_target_base

# -------------------------
# 5. FEATURE EXTRACTOR (WITH OPTIONAL BATCH NORM)
# -------------------------

def build_feature_extractor(use_batchnorm=False):
    layers_list = [
        layers.Conv2D(32, 3, activation='relu', input_shape=(64,64,1))
    ]
    if use_batchnorm:
        layers_list.append(layers.BatchNormalization())
    layers_list.append(layers.MaxPooling2D())

    layers_list.append(layers.Conv2D(64, 3, activation='relu'))
    if use_batchnorm:
        layers_list.append(layers.BatchNormalization())
    layers_list.append(layers.MaxPooling2D())

    layers_list.append(layers.Flatten())
    return models.Sequential(layers_list)

# -------------------------
# 6. CLASSIFIER
# -------------------------

def build_classifier():
    return models.Sequential([
        layers.Dense(128, activation='relu'),
        layers.Dense(9, activation='softmax')
    ])

# -------------------------
# 7. MMD LOSS
# -------------------------

def compute_mmd(fs, ft):
    return tf.reduce_sum(tf.square(tf.reduce_mean(fs, axis=0) - tf.reduce_mean(ft, axis=0)))

# -------------------------
# 8. DATASETS
# -------------------------

batch_size = 32
source_ds = tf.data.Dataset.from_tensor_slices((X_source, y_source)).shuffle(500).batch(batch_size)
target_ds = tf.data.Dataset.from_tensor_slices(X_target).shuffle(500).batch(batch_size)

# ============================================================
# EXPERIMENT 1: LAMBDA TUNING
# ============================================================

lambda_values = [0.1, 0.3, 0.5, 1.0]
best_acc = 0
best_config = None

for lambda_mmd in lambda_values:
    print(f"\n🔬 Experiment 1 — lambda = {lambda_mmd}")

    feature_extractor = build_feature_extractor(use_batchnorm=False)
    classifier = build_classifier()

    optimizer = tf.keras.optimizers.Adam()
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

    for epoch in range(10):
        for (xs, ys), xt in zip(source_ds, target_ds):
            with tf.GradientTape() as tape:
                fs = feature_extractor(xs, training=True)
                ft = feature_extractor(xt, training=True)
                preds = classifier(fs, training=True)
                loss = loss_fn(ys, preds) + lambda_mmd * compute_mmd(fs, ft)

            vars = feature_extractor.trainable_variables + classifier.trainable_variables
            grads = tape.gradient(loss, vars)
            optimizer.apply_gradients(zip(grads, vars))

    preds = classifier(feature_extractor(X_target, training=False))
    acc = np.mean(tf.argmax(preds, axis=1).numpy() == y_target)
    print("Target Accuracy:", acc)

    if acc > best_acc:
        best_acc = acc
        best_config = ("Lambda tuning", lambda_mmd, 10, False)

# ============================================================
# EXPERIMENT 2: MORE EPOCHS
# ============================================================

print("\n🔬 Experiment 2 — Increased epochs")

lambda_mmd = best_config[1]

feature_extractor = build_feature_extractor(use_batchnorm=False)
classifier = build_classifier()

optimizer = tf.keras.optimizers.Adam()
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

for epoch in range(20):
    for (xs, ys), xt in zip(source_ds, target_ds):
        with tf.GradientTape() as tape:
            fs = feature_extractor(xs, training=True)
            ft = feature_extractor(xt, training=True)
            preds = classifier(fs, training=True)
            loss = loss_fn(ys, preds) + lambda_mmd * compute_mmd(fs, ft)

        vars = feature_extractor.trainable_variables + classifier.trainable_variables
        grads = tape.gradient(loss, vars)
        optimizer.apply_gradients(zip(grads, vars))

preds = classifier(feature_extractor(X_target, training=False))
acc_epochs = np.mean(tf.argmax(preds, axis=1).numpy() == y_target)
print("Target Accuracy:", acc_epochs)

if acc_epochs > best_acc:
    best_acc = acc_epochs
    best_config = ("More epochs", lambda_mmd, 20, False)

# ============================================================
# EXPERIMENT 3: BATCH NORMALIZATION
# ============================================================

print("\n🔬 Experiment 3 — Batch Normalization")

feature_extractor = build_feature_extractor(use_batchnorm=True)
classifier = build_classifier()

optimizer = tf.keras.optimizers.Adam()
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

for epoch in range(20):
    for (xs, ys), xt in zip(source_ds, target_ds):
        with tf.GradientTape() as tape:
            fs = feature_extractor(xs, training=True)
            ft = feature_extractor(xt, training=True)
            preds = classifier(fs, training=True)
            loss = loss_fn(ys, preds) + lambda_mmd * compute_mmd(fs, ft)

        vars = feature_extractor.trainable_variables + classifier.trainable_variables
        grads = tape.gradient(loss, vars)
        optimizer.apply_gradients(zip(grads, vars))

preds = classifier(feature_extractor(X_target, training=False))
acc_bn = np.mean(tf.argmax(preds, axis=1).numpy() == y_target)
print("Target Accuracy:", acc_bn)

if acc_bn > best_acc:
    best_acc = acc_bn
    best_config = ("BatchNorm", lambda_mmd, 20, True)

# ============================================================
# FINAL RESULT
# ============================================================

print("\n✅ BEST CONFIGURATION FOUND:")
print("Method:", best_config[0])
print("Lambda:", best_config[1])
print("Epochs:", best_config[2])
print("BatchNorm:", best_config[3])
print("Best Target Accuracy:", best_acc)
