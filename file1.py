# ============================================================
# COMPLETE DOMAIN-ADAPTIVE WAFER MAP CLASSIFICATION PIPELINE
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
import matplotlib.pyplot as plt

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

# ============================================================
# 4. BASELINE CNN (Functional Model for Grad-CAM Stability)
# ============================================================

def build_baseline_cnn():
    inputs = tf.keras.Input(shape=(64,64,1))
    x = layers.Conv2D(32, 3, activation='relu', name="conv1")(inputs)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation='relu', name="conv2")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(9, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs)

baseline_model = build_baseline_cnn()
baseline_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------
# 5. TRAIN BASELINE
# -------------------------
baseline_model.fit(
    X_source, y_source,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

source_loss, source_acc = baseline_model.evaluate(X_source, y_source)
print("\nSource Accuracy (Baseline):", source_acc)

# ============================================================
# 6. CREATE DOMAIN SHIFT
# ============================================================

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

target_loss_before, target_acc_before = baseline_model.evaluate(X_target, y_target)
print("Target Accuracy BEFORE Domain Adaptation:", target_acc_before)

# ============================================================
# DOMAIN ADAPTATION USING MMD
# ============================================================

def build_feature_extractor():
    inputs = tf.keras.Input(shape=(64,64,1))
    x = layers.Conv2D(32, 3, activation='relu', name="conv1_da")(inputs)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation='relu', name="conv2_da")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    return tf.keras.Model(inputs, x)

def build_classifier():
    inputs = tf.keras.Input(shape=(12544,))
    x = layers.Dense(128, activation='relu')(inputs)
    outputs = layers.Dense(9, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs)

def compute_mmd(fs, ft):
    return tf.reduce_sum(
        tf.square(tf.reduce_mean(fs, axis=0) - tf.reduce_mean(ft, axis=0))
    )

feature_extractor = build_feature_extractor()
classifier = build_classifier()

optimizer = tf.keras.optimizers.Adam()
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

batch_size = 32
epochs = 20
lambda_mmd = 0.3

source_ds = tf.data.Dataset.from_tensor_slices((X_source, y_source)).shuffle(500).batch(batch_size)
target_ds = tf.data.Dataset.from_tensor_slices(X_target).shuffle(500).batch(batch_size)

for epoch in range(epochs):
    for (xs, ys), xt in zip(source_ds, target_ds):
        with tf.GradientTape() as tape:
            fs = feature_extractor(xs, training=True)
            ft = feature_extractor(xt, training=True)
            preds = classifier(fs, training=True)
            cls_loss = loss_fn(ys, preds)
            mmd_loss = compute_mmd(fs, ft)
            total_loss = cls_loss + lambda_mmd * mmd_loss

        vars = feature_extractor.trainable_variables + classifier.trainable_variables
        grads = tape.gradient(total_loss, vars)
        optimizer.apply_gradients(zip(grads, vars))

    print(f"Epoch {epoch+1}/{epochs}")

features_target = feature_extractor(X_target, training=False)
preds_target = classifier(features_target, training=False)
pred_labels = tf.argmax(preds_target, axis=1)

target_acc_after = np.mean(pred_labels.numpy() == y_target)
print("\nTarget Accuracy AFTER Domain Adaptation:", target_acc_after)




# ============================================================
# CORRECT GRAD-CAM FOR BOTH BASELINE AND DOMAIN ADAPTED MODEL
# ============================================================

def make_gradcam_heatmap_da(img_array, feature_extractor, classifier, last_conv_layer_name):
    
    # Get last conv layer from feature extractor
    last_conv_layer = feature_extractor.get_layer(last_conv_layer_name)
    
    # Create model that outputs:
    # 1. Conv layer output
    # 2. Final predictions
    grad_model = tf.keras.models.Model(
        inputs=feature_extractor.input,
        outputs=[last_conv_layer.output, classifier(feature_extractor.output)]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        predicted_class = tf.argmax(predictions[0])
        loss = predictions[:, predicted_class]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    return heatmap.numpy()


# ------------------------------------------------------------
# SAMPLE IMAGE
# ------------------------------------------------------------
sample_image = X_target[0]
sample_input = np.expand_dims(sample_image, axis=0)

# ------------------------------------------------------------
# BASELINE GRAD-CAM
# ------------------------------------------------------------
def make_gradcam_heatmap_baseline(img_array, model, last_conv_layer_name):

    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        predicted_class = tf.argmax(predictions[0])
        loss = predictions[:, predicted_class]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    return heatmap.numpy()


# Baseline heatmap
heatmap_base = make_gradcam_heatmap_baseline(
    sample_input,
    baseline_model,
    last_conv_layer_name="conv2"
)

plt.imshow(sample_image.squeeze(), cmap='gray')
plt.imshow(heatmap_base, cmap='jet', alpha=0.4)
plt.title("Grad-CAM (Baseline CNN)")
plt.axis('off')
plt.show()


# ------------------------------------------------------------
# DOMAIN ADAPTED GRAD-CAM
# ------------------------------------------------------------
heatmap_da = make_gradcam_heatmap_da(
    sample_input,
    feature_extractor,
    classifier,
    last_conv_layer_name="conv2_da"
)

plt.imshow(sample_image.squeeze(), cmap='gray')
plt.imshow(heatmap_da, cmap='jet', alpha=0.4)
plt.title("Grad-CAM (After Domain Adaptation)")
plt.axis('off')
plt.show()

pred_base = baseline_model.predict(sample_input)
print("Baseline prediction:", classes[np.argmax(pred_base)])

features = feature_extractor(sample_input)
pred_da = classifier(features)
print("Adapted prediction:", classes[np.argmax(pred_da)])
