
# ============================================================
# EXPERIMENT A: EfficientNetB3 + RGB + Sobel Edge Branch
# UMCG clinical dataset | Leakage-aware 5-fold CV
# Melanoma class weight = 2.0
# ============================================================

from google.colab import drive
drive.mount("/content/drive")

import os
import gc
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)

# ---------------- CONFIGURATION ----------------

SEED = 42
IMG_SIZE = 188
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 1e-4
FOLDS = 5

SOURCE_DIR = "/content/drive/MyDrive/UMCG"
OUTPUT_DIR = (
    "/content/drive/MyDrive/Models/"
    "clinical_dual_classweight_2"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Label 0 = melanoma; label 1 = non-melanoma
CLASS_WEIGHT = {0: 2.0, 1: 1.0}

# Choose threshold using validation sensitivity target.
TARGET_VALIDATION_SENSITIVITY = 0.90

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow version:", tf.__version__)
print("Output directory:", OUTPUT_DIR)

# ---------------- COLLECT DATA ----------------

extensions = (".jpg", ".jpeg", ".png", ".bmp")
file_paths = []
labels = []

for class_name, label in [
    ("melanoma", 0),
    ("non_melanoma", 1)
]:
    class_dir = os.path.join(SOURCE_DIR, class_name)

    if not os.path.isdir(class_dir):
        raise FileNotFoundError(
            f"Folder not found: {class_dir}"
        )

    for filename in sorted(os.listdir(class_dir)):
        if filename.lower().endswith(extensions):
            file_paths.append(
                os.path.join(class_dir, filename)
            )
            labels.append(label)

file_paths = np.array(file_paths)
labels = np.array(labels, dtype=np.int32)

print("\nTotal images:", len(file_paths))
print("Melanoma:", int(np.sum(labels == 0)))
print("Non-melanoma:", int(np.sum(labels == 1)))

assert len(file_paths) == 170, (
    f"Expected 170 images but found {len(file_paths)}. "
    "Check your dataset before training."
)
assert np.sum(labels == 0) == 70
assert np.sum(labels == 1) == 100

# ---------------- IMAGE PIPELINE ----------------

def load_image(path, label):
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )
    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image, [IMG_SIZE, IMG_SIZE]
    )
    image = tf.cast(image, tf.float32)

    # Convert RGB to grayscale for Sobel edge extraction.
    gray = tf.image.rgb_to_grayscale(image / 255.0)
    gray_batch = tf.expand_dims(gray, axis=0)

    sobel = tf.image.sobel_edges(gray_batch)
    sobel = tf.squeeze(sobel, axis=0)

    edge = tf.sqrt(
        tf.reduce_sum(tf.square(sobel), axis=-1)
    )
    edge = tf.reduce_max(
        edge, axis=-1, keepdims=True
    )
    edge = edge / (tf.reduce_max(edge) + 1e-7)

    return (image, edge), tf.cast(label, tf.float32)


def make_dataset(paths, y, training=False, fold_seed=SEED):
    ds = tf.data.Dataset.from_tensor_slices((paths, y))

    if training:
        ds = ds.shuffle(
            buffer_size=len(paths),
            seed=fold_seed,
            reshuffle_each_iteration=True
        )

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

# ---------------- MODEL ----------------

def binary_focal_loss(gamma=2.0):
    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(
            y_pred, 1e-7, 1.0 - 1e-7
        )

        bce = -(
            y_true * tf.math.log(y_pred)
            + (1.0 - y_true) * tf.math.log(1.0 - y_pred)
        )

        p_t = (
            y_true * y_pred
            + (1.0 - y_true) * (1.0 - y_pred)
        )

        return tf.reduce_mean(
            tf.pow(1.0 - p_t, gamma) * bce
        )

    return loss


def build_model():
    rgb_input = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3),
        name="rgb_input"
    )
    edge_input = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 1),
        name="edge_input"
    )

    backbone = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    rgb_features = Model(
        inputs=backbone.input,
        outputs=backbone.get_layer(
            "block6a_expand_activation"
        ).output,
        name="efficientnet_feature_extractor"
    )

    # Freeze backbone, then unfreeze its last 20 layers
    # except BatchNormalization layers.
    for layer in backbone.layers:
        layer.trainable = False

    for layer in backbone.layers[-20:]:
        if not isinstance(
            layer, layers.BatchNormalization
        ):
            layer.trainable = True

    x_rgb = rgb_features(rgb_input)

    # Sobel edge branch
    x_edge = layers.Conv2D(
        32, 3, padding="same", activation="relu"
    )(edge_input)
    x_edge = layers.MaxPooling2D(2)(x_edge)

    x_edge = layers.Conv2D(
        64, 3, padding="same", activation="relu"
    )(x_edge)

    target_h = int(x_rgb.shape[1])
    target_w = int(x_rgb.shape[2])
    x_edge = layers.Resizing(
        target_h, target_w
    )(x_edge)

    # Original feature fusion: NO channel attention here.
    x = layers.Concatenate()([x_rgb, x_edge])
    x = layers.Conv2D(
        256, 3, padding="same", activation="relu"
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)

    # Output is P(non-melanoma), because label 1 is non-melanoma.
    output = layers.Dense(
        1,
        activation="sigmoid",
        name="non_melanoma_probability"
    )(x)

    model = Model(
        inputs=[rgb_input, edge_input],
        outputs=output
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=binary_focal_loss(gamma=2.0),
        metrics=["accuracy"]
    )

    return model

# ---------------- METRICS ----------------

def calculate_metrics(y_labels, p_melanoma, threshold):
    # Convert original labels to melanoma-positive labels.
    y_true = (np.asarray(y_labels) == 0).astype(int)
    y_pred = (np.asarray(p_melanoma) >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": (
            tp / (tp + fn) if (tp + fn) else 0.0
        ),
        "specificity": (
            tn / (tn + fp) if (tn + fp) else 0.0
        ),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, p_melanoma),
        "pr_auc": average_precision_score(
            y_true, p_melanoma
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


def select_threshold(y_val_labels, p_val_melanoma,
                     target_sensitivity=0.90):
    """
    Select the highest threshold that reaches the target
    validation sensitivity, if possible. This favors
    specificity among thresholds meeting that target.

    If the target is impossible, choose the threshold
    giving the highest validation sensitivity.
    """
    y_val = (np.asarray(y_val_labels) == 0).astype(int)
    p_val = np.asarray(p_val_melanoma)

    candidates = np.unique(
        np.concatenate(([0.0], p_val, [1.0]))
    )

    scored = []
    for threshold in candidates:
        pred = (p_val >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_val, pred, labels=[0, 1]
        ).ravel()

        sensitivity = (
            tp / (tp + fn) if (tp + fn) else 0.0
        )
        specificity = (
            tn / (tn + fp) if (tn + fp) else 0.0
        )

        scored.append(
            (float(threshold), sensitivity, specificity)
        )

    eligible = [
        row for row in scored
        if row[1] >= target_sensitivity
    ]

    if eligible:
        # Highest specificity, then highest threshold.
        best = max(eligible, key=lambda row: (row[2], row[0]))
    else:
        # Target sensitivity not achievable: maximize
        # sensitivity, then specificity, then threshold.
        best = max(scored, key=lambda row: (row[1], row[2], row[0]))

    return best[0], best[1], best[2]

# ---------------- 5-FOLD CROSS-VALIDATION ----------------

outer_cv = StratifiedKFold(
    n_splits=FOLDS,
    shuffle=True,
    random_state=SEED
)

fold_rows = []
all_predictions = []
threshold_rows = []

for fold, (outer_train_idx, test_idx) in enumerate(
    outer_cv.split(file_paths, labels), start=1
):
    print("\n" + "=" * 65)
    print(f"FOLD {fold}/{FOLDS}")
    print("=" * 65)

    outer_train_paths = file_paths[outer_train_idx]
    outer_train_labels = labels[outer_train_idx]

    test_paths = file_paths[test_idx]
    test_labels = labels[test_idx]

    # Validation split is made only within the outer training set.
    train_paths, val_paths, train_labels, val_labels = (
        train_test_split(
            outer_train_paths,
            outer_train_labels,
            test_size=0.20,
            random_state=SEED + fold,
            stratify=outer_train_labels
        )
    )

    print(
        f"Train: {len(train_paths)} | "
        f"Validation: {len(val_paths)} | "
        f"Outer test: {len(test_paths)}"
    )

    train_ds = make_dataset(
        train_paths, train_labels,
        training=True, fold_seed=SEED + fold
    )
    val_ds = make_dataset(val_paths, val_labels)
    test_ds = make_dataset(test_paths, test_labels)

    # Reset initialization seed for reproducibility.
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED + fold)

    model = build_model()

    checkpoint_path = os.path.join(
        OUTPUT_DIR, f"fold_{fold}_best.keras"
    )

    callbacks = [
        ModelCheckpoint(
            checkpoint_path,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=12,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.2,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=CLASS_WEIGHT,
        verbose=1
    )

    # Load the best checkpoint selected using validation loss.
    del model
    model = tf.keras.models.load_model(
        checkpoint_path,
        compile=False
    )

    # Choose threshold using validation data only.
    val_outputs = model.predict(val_ds, verbose=0).reshape(-1)
    p_val_melanoma = 1.0 - val_outputs

    selected_threshold, val_sens, val_spec = select_threshold(
        val_labels,
        p_val_melanoma,
        TARGET_VALIDATION_SENSITIVITY
    )

    threshold_rows.append({
        "fold": fold,
        "selected_threshold": selected_threshold,
        "validation_sensitivity": val_sens,
        "validation_specificity": val_spec,
        "target_sensitivity": TARGET_VALIDATION_SENSITIVITY,
        "target_met": val_sens >= TARGET_VALIDATION_SENSITIVITY
    })

    # Evaluate outer test fold only after threshold selection.
    test_outputs = model.predict(test_ds, verbose=0).reshape(-1)
    p_test_melanoma = 1.0 - test_outputs

    for method, threshold in [
        ("fixed_0.50", 0.50),
        ("validation_selected", selected_threshold)
    ]:
        metrics = calculate_metrics(
            test_labels, p_test_melanoma, threshold
        )
        metrics.update({
            "fold": fold,
            "method": method,
            "threshold": threshold,
            "best_epoch": int(
                np.argmin(history.history["val_loss"]) + 1
            )
        })
        fold_rows.append(metrics)

        print(f"\n{method} | threshold={threshold:.4f}")
        print(
            f"Accuracy={metrics['accuracy']:.4f}, "
            f"Sensitivity={metrics['sensitivity']:.4f}, "
            f"Specificity={metrics['specificity']:.4f}, "
            f"F1={metrics['f1']:.4f}, "
            f"AUC={metrics['roc_auc']:.4f}"
        )

    for path, y, prob in zip(
        test_paths, test_labels, p_test_melanoma
    ):
        all_predictions.append({
            "fold": fold,
            "path": path,
            "image": os.path.basename(path),
            "true_label": int(y),
            "true_class": (
                "melanoma" if y == 0 else "non_melanoma"
            ),
            "p_melanoma": float(prob),
            "threshold_selected_from_validation": float(
                selected_threshold
            ),
            "predicted_at_050": (
                "melanoma" if prob >= 0.50 else "non_melanoma"
            ),
            "predicted_at_selected_threshold": (
                "melanoma"
                if prob >= selected_threshold
                else "non_melanoma"
            )
        })

    # Clean up before the next fold.
    del model, train_ds, val_ds, test_ds, history
    gc.collect()
    tf.keras.backend.clear_session()

# ---------------- SAVE RESULTS ----------------

fold_df = pd.DataFrame(fold_rows)
pred_df = pd.DataFrame(all_predictions)
threshold_df = pd.DataFrame(threshold_rows)

fold_path = os.path.join(OUTPUT_DIR, "fold_results.csv")
pred_path = os.path.join(OUTPUT_DIR, "test_predictions.csv")
threshold_path = os.path.join(OUTPUT_DIR, "validation_thresholds.csv")
summary_path = os.path.join(OUTPUT_DIR, "summary.csv")

fold_df.to_csv(fold_path, index=False)
pred_df.to_csv(pred_path, index=False)
threshold_df.to_csv(threshold_path, index=False)

metric_columns = [
    "accuracy", "sensitivity", "specificity",
    "precision", "f1", "roc_auc", "pr_auc"
]

summary = (
    fold_df.groupby("method")[metric_columns]
    .agg(["mean", "std"])
    .round(4)
)

summary.to_csv(summary_path)

print("\n" + "=" * 65)
print("PER-FOLD RESULTS")
print("=" * 65)
display(
    fold_df[
        ["fold", "method", "threshold"] + metric_columns
        + ["TN", "FP", "FN", "TP"]
    ].round(4)
)

print("\nMEAN AND STANDARD DEVIATION")
display(summary)

print("\nVALIDATION-SELECTED THRESHOLDS")
display(threshold_df.round(4))

print("\nSaved results:")
print(fold_path)
print(pred_path)
print(threshold_path)
print(summary_path)
