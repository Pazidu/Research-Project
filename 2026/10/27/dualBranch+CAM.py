
# ============================================================
# UMCG MELANOMA CLASSIFICATION
# Dual-Branch EfficientNet-B3 + Sobel Edge + Channel Attention
# Stratified 5-fold CV with an internal validation split
# Online augmentation applied to training images only
# ============================================================

from google.colab import drive
drive.mount('/content/drive')

import os
import gc
import random
import numpy as np
import tensorflow as tf

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    confusion_matrix, f1_score, accuracy_score,
    precision_score, roc_auc_score, average_precision_score
)

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.losses import BinaryFocalCrossentropy
from tensorflow.keras.callbacks import (
    ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
)

# ==============================
# REPRODUCIBILITY
# ==============================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow:", tf.__version__)

# ==============================
# PARAMETERS
# ==============================
IMG_SIZE = 188
BATCH_SIZE = 8       # Start small for the two-branch model
EPOCHS = 3
LEARNING_RATE = 1e-4
FOLDS = 5
VAL_SIZE = 0.20

FUSION_LAYER = "block6a_expand_activation"
ATTENTION_REDUCTION = 24

FOCAL_GAMMA = 2.0
MELANOMA_WEIGHT_MULTIPLIER = 1.5

# Thresholds apply to P(MELANOMA), not P(non-melanoma)
THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]

SOURCE_DIR = "/content/drive/MyDrive/UMCG"
SAVE_PATH = "/content/drive/MyDrive/Models/clinical_dual_cam"
os.makedirs(SAVE_PATH, exist_ok=True)

CLASSES = ["melanoma", "non_melanoma"]
LABEL_TO_ID = {"melanoma": 0, "non_melanoma": 1}

# ==============================
# COLLECT ORIGINAL IMAGES
# ==============================
image_paths = []
labels = []

for cls in CLASSES:
    class_dir = os.path.join(SOURCE_DIR, cls)
    if not os.path.isdir(class_dir):
        raise FileNotFoundError(f"Class directory not found: {class_dir}")

    for name in sorted(os.listdir(class_dir)):
        path = os.path.join(class_dir, name)
        if os.path.isfile(path):
            image_paths.append(path)
            labels.append(LABEL_TO_ID[cls])

image_paths = np.array(image_paths)
labels = np.array(labels, dtype=np.int32)

print("Total images:", len(image_paths))
print("Melanoma:", np.sum(labels == 0))
print("Non-melanoma:", np.sum(labels == 1))

# ==============================
# ONLINE AUGMENTATION
# Applied to RGB images during training only.
# Edge maps are generated AFTER augmentation, so aligned.
# ==============================
augmenter = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.05),          # About +/- 18 degrees
    layers.RandomZoom(0.08),
    layers.RandomTranslation(0.05, 0.05),
    layers.RandomContrast(0.08),
], name="online_augmentation")

# ==============================
# LOAD / PREPROCESS IMAGE
# ==============================
def load_rgb(path, label, training=False):
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(
        image_bytes, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32)  # Keep pixel range 0..255

    if training:
        image = augmenter(image, training=True)

    # Derive Sobel map from the same transformed RGB image.
    # Shape: [H, W, 1]
    gray = tf.image.rgb_to_grayscale(image)
    sobel = tf.image.sobel_edges(tf.expand_dims(gray, axis=0))
    # [1, H, W, 1, 2] -> [H, W, 1]
    edge = tf.sqrt(tf.reduce_sum(tf.square(sobel), axis=-1))[0]
    edge = edge / (tf.reduce_max(edge) + 1e-6)

    # Model's sigmoid output represents P(non_melanoma):
    # label 0 = melanoma; label 1 = non_melanoma.
    return {"rgb_input": image, "edge_input": edge}, tf.cast(label, tf.float32)


def make_dataset(paths, y, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, y))

    if training:
        ds = ds.shuffle(
            buffer_size=len(paths), seed=SEED, reshuffle_each_iteration=True
        )

    ds = ds.map(
        lambda p, label: load_rgb(p, label, training),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


# ==============================
# CHANNEL ATTENTION MODULE
# ==============================
def channel_attention(x, reduction=ATTENTION_REDUCTION, name="cam"):
    channels = x.shape[-1]
    if channels is None:
        raise ValueError("CAM requires a known channel dimension.")

    hidden = max(channels // reduction, 8)

    attention = layers.GlobalAveragePooling2D(
        name=f"{name}_gap"
    )(x)
    attention = layers.Dense(
        hidden, activation="relu", name=f"{name}_reduce"
    )(attention)
    attention = layers.Dense(
        channels, activation="sigmoid", name=f"{name}_expand"
    )(attention)
    attention = layers.Reshape(
        (1, 1, channels), name=f"{name}_reshape"
    )(attention)

    return layers.Multiply(name=f"{name}_scale")([x, attention])


# ==============================
# DUAL-BRANCH MODEL WITH CAM
# ==============================
def create_dual_cam_model():
    rgb_input = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3), name="rgb_input"
    )
    edge_input = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 1), name="edge_input"
    )

    # RGB branch: pretrained EfficientNet-B3
    backbone = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # Freeze most layers; fine-tune later layers.
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    rgb_extractor = Model(
        inputs=backbone.input,
        outputs=backbone.get_layer(FUSION_LAYER).output,
        name="rgb_feature_extractor"
    )

    rgb_features = rgb_extractor(rgb_input)
    rgb_features = channel_attention(
        rgb_features, name="rgb_cam"
    )

    # Edge branch
    edge_features = layers.Conv2D(
        32, 3, padding="same", activation="relu",
        name="edge_conv1"
    )(edge_input)
    edge_features = layers.MaxPooling2D(
        2, padding="same", name="edge_pool1"
    )(edge_features)
    edge_features = layers.Conv2D(
        64, 3, padding="same", activation="relu",
        name="edge_conv2"
    )(edge_features)
    edge_features = layers.MaxPooling2D(
        2, padding="same", name="edge_pool2"
    )(edge_features)
    edge_features = layers.Conv2D(
        128, 3, padding="same", activation="relu",
        name="edge_conv3"
    )(edge_features)

    # Match spatial size of the selected EfficientNet feature map.
    target_h = int(rgb_features.shape[1])
    target_w = int(rgb_features.shape[2])

    edge_features = layers.Resizing(
        target_h, target_w, name="edge_resize"
    )(edge_features)

    edge_features = layers.BatchNormalization(
        name="edge_bn"
    )(edge_features)
    edge_features = channel_attention(
        edge_features, name="edge_cam"
    )

    # Fuse attended features from both branches.
    fused = layers.Concatenate(name="feature_fusion")(
        [rgb_features, edge_features]
    )
    fused = layers.Conv2D(
        256, 3, padding="same", activation="relu",
        name="fusion_conv"
    )(fused)
    fused = layers.BatchNormalization(name="fusion_bn")(fused)
    fused = layers.GlobalAveragePooling2D(name="fusion_gap")(fused)
    fused = layers.Dense(128, activation="relu", name="dense_head")(fused)
    fused = layers.Dropout(0.5, name="head_dropout")(fused)

    # Output = P(non_melanoma), because class 1 is non_melanoma.
    output = layers.Dense(
        1, activation="sigmoid", name="non_melanoma_probability"
    )(fused)

    model = Model(
        inputs=[rgb_input, edge_input],
        outputs=output,
        name="dual_branch_efficientnet_b3_cam"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=BinaryFocalCrossentropy(
            gamma=FOCAL_GAMMA,
            apply_class_balancing=False
        ),
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc")
        ]
    )

    return model


# ==============================
# METRIC HELPER
# ==============================
def calculate_metrics(y_melanoma, p_melanoma, threshold=0.5):
    # Positive class = melanoma
    pred = (p_melanoma >= threshold).astype(np.int32)

    # Explicit order: [melanoma=1, non-melanoma=0]
    tn, fp, fn, tp = confusion_matrix(
        y_melanoma, pred, labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = f1_score(y_melanoma, pred, zero_division=0)
    accuracy = accuracy_score(y_melanoma, pred)

    return {
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp
    }


# ==============================
# FIVE-FOLD CROSS-VALIDATION
# Outer test fold is NEVER used for checkpoint selection.
# ==============================
outer_cv = StratifiedKFold(
    n_splits=FOLDS, shuffle=True, random_state=SEED
)

fold_results = []
threshold_results = {
    t: {"accuracy": [], "sensitivity": [], "specificity": [],
        "precision": [], "f1": []}
    for t in THRESHOLDS
}

for fold, (outer_train_idx, test_idx) in enumerate(
    outer_cv.split(image_paths, labels), start=1
):
    print(f"\n========== FOLD {fold}/{FOLDS} ==========")

    # Internal train/validation split using only the outer training data.
    train_idx, val_idx = train_test_split(
        outer_train_idx,
        test_size=VAL_SIZE,
        random_state=SEED + fold,
        stratify=labels[outer_train_idx]
    )

    train_paths, train_y = image_paths[train_idx], labels[train_idx]
    val_paths, val_y = image_paths[val_idx], labels[val_idx]
    test_paths, test_y = image_paths[test_idx], labels[test_idx]

    train_ds = make_dataset(train_paths, train_y, training=True)
    val_ds = make_dataset(val_paths, val_y, training=False)
    test_ds = make_dataset(test_paths, test_y, training=False)

    # Balanced weights computed only from the training partition.
    classes = np.array([0, 1])
    weights = compute_class_weight(
        class_weight="balanced", classes=classes, y=train_y
    )
    class_weight = {0: float(weights[0]) * MELANOMA_WEIGHT_MULTIPLIER,
                    1: float(weights[1])}
    print("Class weights:", class_weight)

    tf.keras.backend.clear_session()
    gc.collect()

    model = create_dual_cam_model()
    model.summary()

    model_path = os.path.join(
        SAVE_PATH, f"best_fold{fold}_dual_cam.keras"
    )

    callbacks = [
        ModelCheckpoint(
            model_path, monitor="val_loss",
            save_best_only=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.2,
            patience=5, min_lr=1e-6, verbose=1
        ),
        EarlyStopping(
            monitor="val_loss", patience=10,
            restore_best_weights=True, verbose=1
        )
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )

    # Reload the checkpoint selected ONLY using internal validation data.
    model = tf.keras.models.load_model(model_path)

    # Outer test predictions are used only for final evaluation.
    test_output = model.predict(test_ds, verbose=0).ravel()

    # Model output is P(non_melanoma), so invert it.
    p_melanoma = 1.0 - test_output
    y_melanoma = (test_y == 0).astype(np.int32)

    # Default threshold = 0.5 on P(melanoma)
    metrics = calculate_metrics(y_melanoma, p_melanoma, 0.5)

    # AUC and average precision calculated with melanoma as positive class.
    auc = roc_auc_score(y_melanoma, p_melanoma)
    pr_auc = average_precision_score(y_melanoma, p_melanoma)

    metrics["auc"] = auc
    metrics["pr_auc"] = pr_auc
    fold_results.append(metrics)

    print(f"\nFold {fold} results at melanoma threshold 0.50")
    for key in ["accuracy", "sensitivity", "specificity",
                "precision", "f1", "auc", "pr_auc"]:
        print(f"{key:15s}: {metrics[key]:.4f}")
    print("Confusion matrix counts:",
          f"TN={metrics['tn']}, FP={metrics['fp']},",
          f"FN={metrics['fn']}, TP={metrics['tp']}")

    # Threshold analysis on the outer fold.
    # Use this for reporting trade-offs, not for selecting a threshold
    # and claiming unbiased performance on the same test predictions.
    for t in THRESHOLDS:
        mt = calculate_metrics(y_melanoma, p_melanoma, t)
        for key in ["accuracy", "sensitivity", "specificity",
                    "precision", "f1"]:
            threshold_results[t][key].append(mt[key])

    del model, train_ds, val_ds, test_ds
    gc.collect()
    tf.keras.backend.clear_session()


# ==============================
# FINAL SUMMARY
# ==============================
print("\n============================================")
print("MEAN METRICS ACROSS OUTER TEST FOLDS")
print("============================================")

metric_names = [
    "accuracy", "sensitivity", "specificity",
    "precision", "f1", "auc", "pr_auc"
]

for name in metric_names:
    values = [r[name] for r in fold_results]
    print(f"{name:15s}: {np.mean(values):.4f} +/- {np.std(values):.4f}")

print("\n============================================")
print("THRESHOLD ANALYSIS: MEAN ACROSS TEST FOLDS")
print("============================================")
print(f"{'Threshold':<12}{'Accuracy':<12}{'Sensitivity':<14}"
      f"{'Specificity':<14}{'Precision':<12}{'F1':<10}")

for t, vals in threshold_results.items():
    print(
        f"{t:<12.2f}"
        f"{np.mean(vals['accuracy']):<12.4f}"
        f"{np.mean(vals['sensitivity']):<14.4f}"
        f"{np.mean(vals['specificity']):<14.4f}"
        f"{np.mean(vals['precision']):<12.4f}"
        f"{np.mean(vals['f1']):<10.4f}"
    )

print("\nModels saved in:", SAVE_PATH)
