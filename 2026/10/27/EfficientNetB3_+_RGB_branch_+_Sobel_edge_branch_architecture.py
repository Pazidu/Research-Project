
# ============================================================
# MODEL B: EfficientNetB3 + RGB Branch + Sobel Edge Branch
# WITHOUT Channel Attention Module (CAM)
#
# Dataset: UMCG clinical melanoma dataset
# Evaluation: 5-fold stratified outer cross-validation
# Validation: Internal split from each outer training fold
# Output: Probability of non-melanoma
# ============================================================

import os
import gc
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)
from tensorflow.keras.losses import BinaryFocalCrossentropy
from tensorflow.keras.optimizers import Adam

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

DATA_DIR = "/content/drive/MyDrive/UMCG"
SAVE_DIR = "/content/drive/MyDrive/Models/clinical_dual_no_cam"

IMG_SIZE = 188
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 1e-4

N_SPLITS = 5
VALIDATION_SIZE = 0.20

FOCAL_GAMMA = 2.0
MELANOMA_WEIGHT_MULTIPLIER = 1.5

FUSION_LAYER = "block6a_expand_activation"

os.makedirs(SAVE_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow:", tf.__version__)
print("Model B: EfficientNetB3 + RGB/edge fusion WITHOUT CAM")


# ============================================================
# 2. MOUNT GOOGLE DRIVE
# ============================================================

from google.colab import drive
drive.mount("/content/drive")


# ============================================================
# 3. FIND DATASET IMAGES
#
# Expected class folders:
#   UMCG/
#       melanoma/
#       non_melanoma/
#
# "nevus" or "naevus" may be used for the non-melanoma class.
# Nested folders are also searched.
# Label 0 = melanoma
# Label 1 = non-melanoma
# ============================================================

root = Path(DATA_DIR)

if not root.exists():
    raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

melanoma_files = []
non_melanoma_files = []

for path in root.rglob("*"):
    if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    # Determine the class using the parent directory names.
    parent_names = [p.lower().replace("-", "_") for p in path.parts]

    is_melanoma = any(
        name in {"melanoma", "mel"}
        for name in parent_names
    )

    is_non_melanoma = any(
        name in {
            "non_melanoma", "nonmelanoma",
            "nevus", "naevus", "benign"
        }
        for name in parent_names
    )

    if is_non_melanoma:
        non_melanoma_files.append(str(path))
    elif is_melanoma:
        melanoma_files.append(str(path))

melanoma_files = sorted(set(melanoma_files))
non_melanoma_files = sorted(set(non_melanoma_files))

if len(melanoma_files) == 0 or len(non_melanoma_files) == 0:
    raise ValueError(
        "Could not find both classes. Check DATA_DIR and folder names. "
        "Expected melanoma and non_melanoma/nevus class folders."
    )

file_paths = np.array(melanoma_files + non_melanoma_files)
labels = np.array(
    [0] * len(melanoma_files) +
    [1] * len(non_melanoma_files),
    dtype=np.int32
)

print("\nDataset summary")
print("----------------")
print("Melanoma (label 0):", len(melanoma_files))
print("Non-melanoma (label 1):", len(non_melanoma_files))
print("Total images:", len(file_paths))

if len(file_paths) != 170:
    print(
        "\nWARNING: The number of images differs from the expected "
        "170. Check for duplicate images, extra files, or incorrect "
        "class-folder names before training."
    )

print("\nClass mapping:")
print("0 = melanoma")
print("1 = non-melanoma")


# ============================================================
# 4. LOAD AND PREPROCESS IMAGES
#
# Images remain in the 0-255 range because modern Keras
# EfficientNet includes its own rescaling layer.
# ============================================================

def load_image(path):
    image_bytes = tf.io.read_file(path)

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        [IMG_SIZE, IMG_SIZE]
    )

    return tf.cast(image, tf.float32)


def make_dataset(paths, y, training=False, sample_weights=None):
    ds = tf.data.Dataset.from_tensor_slices((paths, y))

    if training:
        ds = ds.shuffle(
            buffer_size=len(paths),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    def process(path, label):
        image = load_image(path)
        label = tf.cast(label, tf.float32)
        return image, label

    ds = ds.map(
        process,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if sample_weights is not None:
        weights_ds = tf.data.Dataset.from_tensor_slices(
            sample_weights.astype(np.float32)
        )

        ds = tf.data.Dataset.zip((ds, weights_ds))

        def attach_weight(data, weight):
            image, label = data
            return image, label, weight

        ds = ds.map(
            attach_weight,
            num_parallel_calls=tf.data.AUTOTUNE
        )

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


# ============================================================
# 5. SOBEL EDGE EXTRACTION
# ============================================================

def sobel_edge_map(images):
    # Convert RGB to grayscale, preserving batch dimension.
    gray = tf.image.rgb_to_grayscale(images)

    # Shape: [batch, height, width, 1, 2]
    edges = tf.image.sobel_edges(gray)

    # Combine horizontal and vertical gradients.
    edges = tf.sqrt(
        tf.reduce_sum(tf.square(edges), axis=-1) + 1e-8
    )

    # Shape: [batch, height, width, 1]
    max_value = tf.reduce_max(
        edges,
        axis=[1, 2, 3],
        keepdims=True
    )

    edges = edges / (max_value + 1e-6)

    return edges


# ============================================================
# 6. BUILD MODEL B — NO CHANNEL ATTENTION
#
# RGB branch:
#   EfficientNetB3 feature extractor
#
# Edge branch:
#   Sobel edges -> CNN feature extractor
#
# Fusion:
#   Resize edge features -> concatenate with RGB features
#
# IMPORTANT:
#   There are NO squeeze-and-excitation / channel-attention
#   blocks in either branch.
# ============================================================

def build_model():
    # --------------------------------------------------------
    # Input and online augmentation
    # --------------------------------------------------------

    rgb_input = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3),
        name="rgb_input"
    )

    augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.08),
            layers.RandomTranslation(0.05, 0.05),
            layers.RandomContrast(0.08),
        ],
        name="online_augmentation"
    )

    # Augmentation is active only during training.
    augmented_rgb = augmentation(rgb_input)

    # --------------------------------------------------------
    # RGB branch: EfficientNetB3
    # --------------------------------------------------------

    backbone = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # Freeze most of the backbone and fine-tune the last layers.
    backbone.trainable = True

    for layer in backbone.layers[:-30]:
        layer.trainable = False

    # Keep Batch Normalization layers frozen for this small dataset.
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    rgb_extractor = Model(
        inputs=backbone.input,
        outputs=backbone.get_layer(FUSION_LAYER).output,
        name="efficientnet_rgb_extractor"
    )

    rgb_features = rgb_extractor(augmented_rgb)

    # --------------------------------------------------------
    # Edge branch: Sobel + CNN
    # --------------------------------------------------------

    edge_map = layers.Lambda(
        sobel_edge_map,
        name="sobel_edge_extraction"
    )(augmented_rgb)

    edge_features = layers.Conv2D(
        32, 3, padding="same", activation="relu"
    )(edge_map)
    edge_features = layers.MaxPooling2D(2)(edge_features)

    edge_features = layers.Conv2D(
        64, 3, padding="same", activation="relu"
    )(edge_features)
    edge_features = layers.MaxPooling2D(2)(edge_features)

    edge_features = layers.Conv2D(
        128, 3, padding="same", activation="relu"
    )(edge_features)

    # Match the spatial dimensions of the RGB feature map.
    edge_features = layers.Resizing(
        height=int(rgb_features.shape[1]),
        width=int(rgb_features.shape[2]),
        interpolation="bilinear",
        name="resize_edge_features"
    )(edge_features)

    # --------------------------------------------------------
    # Feature fusion — no CAM
    # --------------------------------------------------------

    fused = layers.Concatenate(
        axis=-1,
        name="feature_fusion"
    )([rgb_features, edge_features])

    fused = layers.Conv2D(
        256, 3, padding="same", activation="relu"
    )(fused)

    fused = layers.BatchNormalization()(fused)

    fused = layers.GlobalAveragePooling2D()(fused)

    fused = layers.Dense(128, activation="relu")(fused)

    fused = layers.Dropout(0.5)(fused)

    # Output = probability of non-melanoma (label 1).
    output = layers.Dense(
        1,
        activation="sigmoid",
        name="non_melanoma_probability"
    )(fused)

    model = Model(
        inputs=rgb_input,
        outputs=output,
        name="Model_B_Dual_Branch_No_CAM"
    )

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss=BinaryFocalCrossentropy(
            gamma=FOCAL_GAMMA,
            apply_class_balancing=False
        ),
        metrics=["accuracy"]
    )

    return model


# ============================================================
# 7. METRIC CALCULATION
#
# Positive class = melanoma.
# Model output = P(non-melanoma).
# Therefore P(melanoma) = 1 - model output.
# ============================================================

def calculate_metrics(y_true, p_melanoma, threshold=0.50):
    y_pred = (p_melanoma >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "auc": roc_auc_score(y_true, p_melanoma),
        "pr_auc": average_precision_score(y_true, p_melanoma)
    }


# ============================================================
# 8. FIVE-FOLD OUTER CROSS-VALIDATION
#
# Each outer test fold is kept out of:
# - training
# - checkpoint selection
# - early stopping
# - threshold selection
# ============================================================

outer_cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)

fold_metrics = []
fold_predictions = []
fold_threshold_results = []

for fold, (outer_train_idx, outer_test_idx) in enumerate(
    outer_cv.split(file_paths, labels),
    start=1
):
    print("\n" + "=" * 65)
    print(f"FOLD {fold}/{N_SPLITS}")
    print("=" * 65)

    tf.keras.backend.clear_session()
    gc.collect()
    tf.random.set_seed(SEED + fold)

    # Outer test set: untouched until final evaluation.
    outer_train_paths = file_paths[outer_train_idx]
    outer_train_y = labels[outer_train_idx]

    test_paths = file_paths[outer_test_idx]
    test_y = labels[outer_test_idx]

    # Internal training/validation split.
    train_paths, val_paths, train_y, val_y = train_test_split(
        outer_train_paths,
        outer_train_y,
        test_size=VALIDATION_SIZE,
        stratify=outer_train_y,
        random_state=SEED + fold
    )

    print("Training images:", len(train_paths))
    print("Validation images:", len(val_paths))
    print("Outer test images:", len(test_paths))

    # --------------------------------------------------------
    # Class weights calculated from TRAINING partition only.
    #
    # Melanoma label = 0
    # Non-melanoma label = 1
    # --------------------------------------------------------

    n_melanoma = np.sum(train_y == 0)
    n_non_melanoma = np.sum(train_y == 1)
    total_train = len(train_y)

    weight_melanoma = (
        total_train / (2.0 * n_melanoma)
    ) * MELANOMA_WEIGHT_MULTIPLIER

    weight_non_melanoma = (
        total_train / (2.0 * n_non_melanoma)
    )

    sample_weights = np.where(
        train_y == 0,
        weight_melanoma,
        weight_non_melanoma
    ).astype(np.float32)

    print(
        f"Melanoma weight: {weight_melanoma:.4f} | "
        f"Non-melanoma weight: {weight_non_melanoma:.4f}"
    )

    train_ds = make_dataset(
        train_paths,
        train_y,
        training=True,
        sample_weights=sample_weights
    )

    val_ds = make_dataset(
        val_paths,
        val_y,
        training=False
    )

    test_ds = make_dataset(
        test_paths,
        test_y,
        training=False
    )

    # --------------------------------------------------------
    # Build and train model
    # --------------------------------------------------------

    model = build_model()

    checkpoint_path = os.path.join(
        SAVE_DIR,
        f"best_fold{fold}_dual_no_cam.keras"
    )

    callbacks = [
        ModelCheckpoint(
            checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
            mode="min",
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            mode="min",
            verbose=1
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # Reload the checkpoint selected using internal validation.
    del model
    gc.collect()

    model = tf.keras.models.load_model(
        checkpoint_path,
        custom_objects={
            "sobel_edge_map": sobel_edge_map
        }
    )

    # --------------------------------------------------------
    # Select threshold using INTERNAL validation data only.
    # Select the threshold with the best validation F1.
    # --------------------------------------------------------

    val_output = model.predict(val_ds, verbose=0).ravel()
    val_p_melanoma = 1.0 - val_output
    val_y_melanoma = (val_y == 0).astype(int)

    candidate_thresholds = [
        0.30, 0.35, 0.40, 0.45, 0.50,
        0.55, 0.60, 0.65, 0.70
    ]

    validation_threshold_scores = []

    for threshold in candidate_thresholds:
        val_pred = (val_p_melanoma >= threshold).astype(int)

        score = f1_score(
            val_y_melanoma,
            val_pred,
            zero_division=0
        )

        validation_threshold_scores.append(score)

    best_index = int(np.argmax(validation_threshold_scores))
    best_threshold = candidate_thresholds[best_index]

    print(
        f"\nFold {fold}: selected threshold from validation = "
        f"{best_threshold:.2f}"
    )

    # --------------------------------------------------------
    # FINAL OUTER TEST EVALUATION
    # --------------------------------------------------------

    test_output = model.predict(test_ds, verbose=0).ravel()
    test_p_melanoma = 1.0 - test_output

    # Convert original labels to melanoma-positive labels.
    test_y_melanoma = (test_y == 0).astype(int)

    # Primary metrics at the pre-specified 0.50 threshold.
    metrics_050 = calculate_metrics(
        test_y_melanoma,
        test_p_melanoma,
        threshold=0.50
    )

    fold_metrics.append(metrics_050)

    # Also report metrics at the threshold selected on validation.
    metrics_selected = calculate_metrics(
        test_y_melanoma,
        test_p_melanoma,
        threshold=best_threshold
    )

    print("\nOuter test metrics at threshold 0.50:")
    for name, value in metrics_050.items():
        print(f"{name:15s}: {value:.4f}")

    print("\nOuter test metrics at validation-selected threshold:")
    for name, value in metrics_selected.items():
        print(f"{name:15s}: {value:.4f}")

    fold_predictions.append(
        pd.DataFrame({
            "fold": fold,
            "y_true_melanoma": test_y_melanoma,
            "p_melanoma": test_p_melanoma,
            "threshold_selected_on_validation": best_threshold
        })
    )

    # Descriptive threshold analysis on test data.
    # Do NOT use these test results to select a threshold.
    for threshold in candidate_thresholds:
        values = calculate_metrics(
            test_y_melanoma,
            test_p_melanoma,
            threshold=threshold
        )

        fold_threshold_results.append({
            "fold": fold,
            "threshold": threshold,
            **values
        })

    print(f"\nSaved model: {checkpoint_path}")

    del model, history, train_ds, val_ds, test_ds
    gc.collect()


# ============================================================
# 9. MEAN AND STANDARD DEVIATION ACROSS OUTER TEST FOLDS
# ============================================================

metrics_df = pd.DataFrame(fold_metrics)

print("\n" + "=" * 65)
print("MODEL B: MEAN METRICS ACROSS OUTER TEST FOLDS")
print("=" * 65)

for metric in metrics_df.columns:
    mean_value = metrics_df[metric].mean()
    std_value = metrics_df[metric].std(ddof=1)

    print(
        f"{metric:15s}: "
        f"{mean_value:.4f} +/- {std_value:.4f}"
    )


# ============================================================
# 10. THRESHOLD ANALYSIS
# Descriptive only; not used to choose the threshold.
# ============================================================

threshold_df = pd.DataFrame(fold_threshold_results)

threshold_summary = threshold_df.groupby("threshold")[
    ["accuracy", "sensitivity", "specificity", "precision", "f1"]
].mean()

print("\n" + "=" * 65)
print("THRESHOLD ANALYSIS: MEAN ACROSS OUTER TEST FOLDS")
print("=" * 65)

print(threshold_summary.to_string(float_format=lambda x: f"{x:.4f}"))


# ============================================================
# 11. SAVE RESULTS
# ============================================================

metrics_df.to_csv(
    os.path.join(SAVE_DIR, "model_b_fold_metrics.csv"),
    index=False
)

threshold_df.to_csv(
    os.path.join(SAVE_DIR, "model_b_threshold_metrics.csv"),
    index=False
)

predictions_df = pd.concat(
    fold_predictions,
    ignore_index=True
)

predictions_df.to_csv(
    os.path.join(SAVE_DIR, "model_b_oof_predictions.csv"),
    index=False
)

print("\nAll Model B experiments completed.")
print("Models and results saved in:", SAVE_DIR)
