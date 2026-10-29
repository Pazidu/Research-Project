from google.colab import drive
drive.mount('/content/drive')

import os

SOURCE_DIR = "/content/drive/MyDrive/UMCG"

CLASSES = ["melanoma", "non_melanoma"]

for class_name in CLASSES:
    folder = os.path.join(SOURCE_DIR, class_name)

    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Missing folder: {folder}")

    images = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ]

    print(f"{class_name}: {len(images)} images")




# ============================================================
# LEAKAGE-FREE 5-FOLD CROSS-VALIDATION
# EfficientNetB3 + RGB branch + Sobel edge branch
# UMCG clinical dataset
# ============================================================

import os
import gc
import json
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
    "clinical_dual_aspect_ratio_pad_controlled"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Label mapping:
# melanoma = 0
# non_melanoma = 1
# Model sigmoid output = probability of non_melanoma.
# We calculate melanoma probability as 1 - model output.

# ---------------- COLLECT FILES ----------------

extensions = (".jpg", ".jpeg", ".png", ".bmp")

file_paths = []
labels = []

for class_name, label in [("melanoma", 0), ("non_melanoma", 1)]:
    class_dir = os.path.join(SOURCE_DIR, class_name)

    if not os.path.isdir(class_dir):
        raise FileNotFoundError(f"Folder not found: {class_dir}")

    for filename in sorted(os.listdir(class_dir)):
        if filename.lower().endswith(extensions):
            file_paths.append(os.path.join(class_dir, filename))
            labels.append(label)

file_paths = np.array(file_paths)
labels = np.array(labels, dtype=np.int32)

print("Total images:", len(file_paths))
print("Melanoma:", np.sum(labels == 0))
print("Non-melanoma:", np.sum(labels == 1))

assert len(file_paths) == 170, (
    f"Expected 170 images, found {len(file_paths)}. "
    "Check the dataset before training."
)

# ---------------- IMAGE PIPELINE ----------------



def load_image(path, label):
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(
        image_bytes, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])

    # Resize RGB image
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32)

    # Convert to grayscale in the range 0-1
    gray = tf.image.rgb_to_grayscale(image / 255.0)

    # Sobel requires a 4D tensor: [batch, height, width, channels]
    gray_batch = tf.expand_dims(gray, axis=0)
    sobel = tf.image.sobel_edges(gray_batch)

    # Remove batch dimension: [height, width, channels, 2]
    sobel = tf.squeeze(sobel, axis=0)

    # Calculate edge magnitude
    edge = tf.sqrt(
        tf.reduce_sum(tf.square(sobel), axis=-1)
    )

    # Shape: [height, width, 1]
    edge = tf.reduce_max(edge, axis=-1, keepdims=True)

    # Normalize edge map
    edge = edge / (tf.reduce_max(edge) + 1e-7)

    return (image, edge), tf.cast(label, tf.float32)




def make_dataset(paths, y, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, y))

    if training:
        ds = ds.shuffle(
            buffer_size=len(paths),
            seed=SEED,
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

def build_model():
    rgb_input = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3), name="rgb_input"
    )
    edge_input = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 1), name="edge_input"
    )

    backbone = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # Use the same feature extraction layer as the earlier experiment.
    rgb_features = Model(
        inputs=backbone.input,
        outputs=backbone.get_layer(
            "block6a_expand_activation"
        ).output,
        name="efficientnet_feature_extractor"
    )

    # Fine-tune the last 20 layers, keeping BatchNorm frozen.
    for layer in backbone.layers:
        layer.trainable = False

    for layer in backbone.layers[-20:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

    x_rgb = rgb_features(rgb_input)

    # Edge branch
    x_edge = layers.Conv2D(
        32, 3, padding="same", activation="relu"
    )(edge_input)
    x_edge = layers.MaxPooling2D(2)(x_edge)

    x_edge = layers.Conv2D(
        64, 3, padding="same", activation="relu"
    )(x_edge)

    # Match the EfficientNet feature-map spatial size.
    target_h = int(x_rgb.shape[1])
    target_w = int(x_rgb.shape[2])

    x_edge = layers.Resizing(target_h, target_w)(x_edge)

    # Feature fusion
    x = layers.Concatenate()([x_rgb, x_edge])
    x = layers.Conv2D(
        256, 3, padding="same", activation="relu"
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)

    # Label 1 = non-melanoma, so sigmoid estimates P(non-melanoma).
    output = layers.Dense(
        1, activation="sigmoid", name="non_melanoma_probability"
    )(x)

    model = Model(
        inputs=[rgb_input, edge_input],
        outputs=output
    )

    # Focal loss, as in the earlier experiment.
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

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=binary_focal_loss(gamma=2.0),
        metrics=["accuracy"]
    )

    return model


# ---------------- METRICS ----------------

def calculate_metrics(y_true_labels, p_melanoma):
    # Positive class = melanoma
    y_true_melanoma = (y_true_labels == 0).astype(int)
    y_pred_melanoma = (p_melanoma >= 0.50).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true_melanoma,
        y_pred_melanoma,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "accuracy": accuracy_score(
            y_true_melanoma, y_pred_melanoma
        ),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision_score(
            y_true_melanoma, y_pred_melanoma,
            zero_division=0
        ),
        "f1": f1_score(
            y_true_melanoma, y_pred_melanoma,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true_melanoma, p_melanoma
        ),
        "pr_auc": average_precision_score(
            y_true_melanoma, p_melanoma
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# ---------------- 5-FOLD CROSS-VALIDATION ----------------

outer_cv = StratifiedKFold(
    n_splits=FOLDS,
    shuffle=True,
    random_state=SEED
)

fold_results = []
all_test_predictions = []

for fold, (outer_train_idx, test_idx) in enumerate(
    outer_cv.split(file_paths, labels), start=1
):
    print("\n" + "=" * 60)
    print(f"FOLD {fold}/{FOLDS}")
    print("=" * 60)

    # Outer test fold is kept completely separate.
    outer_train_paths = file_paths[outer_train_idx]
    outer_train_labels = labels[outer_train_idx]

    test_paths = file_paths[test_idx]
    test_labels = labels[test_idx]

    # Split ONLY the outer training data into train and validation.
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        outer_train_paths,
        outer_train_labels,
        test_size=0.20,
        random_state=SEED + fold,
        stratify=outer_train_labels
    )

    print(
        f"Train: {len(train_paths)} | "
        f"Validation: {len(val_paths)} | "
        f"Test: {len(test_paths)}"
    )
    print(
        "Training class counts:",
        "melanoma =", np.sum(train_labels == 0),
        "non-melanoma =", np.sum(train_labels == 1)
    )

    train_ds = make_dataset(train_paths, train_labels, training=True)
    val_ds = make_dataset(val_paths, val_labels)
    test_ds = make_dataset(test_paths, test_labels)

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

    # Class weight multiplier for melanoma (label 0).
    # No test data is involved in this training step.
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight={0: 1.5, 1: 1.0},
        verbose=1
    )

    # Load the best validation-selected checkpoint.
    model = tf.keras.models.load_model(
        checkpoint_path,
        compile=False
    )

    # The outer test fold is used only here, after model selection.
    test_outputs = model.predict(test_ds, verbose=0).reshape(-1)

    # Model output = P(non-melanoma).
    p_melanoma = 1.0 - test_outputs

    metrics = calculate_metrics(test_labels, p_melanoma)
    metrics["fold"] = fold
    metrics["best_epoch"] = int(
        np.argmin(history.history["val_loss"]) + 1
    )

    fold_results.append(metrics)

    for path, y, prob in zip(test_paths, test_labels, p_melanoma):
        all_test_predictions.append({
            "fold": fold,
            "image": os.path.basename(path),
            "true_label": "melanoma" if y == 0 else "non_melanoma",
            "melanoma_probability": float(prob)
        })

    print("\nOuter test results:")
    for key, value in metrics.items():
        if key not in ("fold",):
            print(
                f"{key}: {value:.4f}"
                if isinstance(value, (float, np.floating))
                else f"{key}: {value}"
            )

    # Release GPU/RAM before the next fold.
    del model, train_ds, val_ds, test_ds, history
    tf.keras.backend.clear_session()
    gc.collect()


# ---------------- SAVE RESULTS ----------------

results_df = pd.DataFrame(fold_results)
predictions_df = pd.DataFrame(all_test_predictions)

results_path = os.path.join(OUTPUT_DIR, "fold_results.csv")
predictions_path = os.path.join(OUTPUT_DIR, "test_predictions.csv")

results_df.to_csv(results_path, index=False)
predictions_df.to_csv(predictions_path, index=False)

metric_columns = [
    "accuracy", "sensitivity", "specificity",
    "precision", "f1", "roc_auc", "pr_auc"
]

summary = pd.DataFrame({
    "metric": metric_columns,
    "mean": [results_df[m].mean() for m in metric_columns],
    "std": [results_df[m].std(ddof=1) for m in metric_columns]
})

summary_path = os.path.join(OUTPUT_DIR, "summary.csv")
summary.to_csv(summary_path, index=False)

print("\n" + "=" * 60)
print("FINAL 5-FOLD SUMMARY")
print("=" * 60)

for _, row in summary.iterrows():
    print(
        f"{row['metric']}: "
        f"{row['mean'] * 100:.2f}% ± {row['std'] * 100:.2f}%"
    )

print("\nFold results saved to:", results_path)
print("Predictions saved to:", predictions_path)
print("Summary saved to:", summary_path)

display(results_df)
display(summary)
