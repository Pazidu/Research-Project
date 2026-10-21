# ============================================================
# UMCG CAM IMPROVEMENT V3 — LOWER FINE-TUNING LR
# EfficientNetB3 + Channel Attention
# Five fixed outer folds
#
# Improvements:
#   1. Creates stratified validation data from outer_train.csv
#   2. Never uses outer-test data for model/threshold selection
#   3. Two-stage training with early stopping
#   4. ReduceLROnPlateau
#   5. Class weights computed from training data only
#   6. Selects the best checkpoint across both stages
#   7. Selects classification threshold using validation only
#   8. Saves reproducible validation splits, predictions and metrics
# ============================================================

import os
import gc
import json
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# 1. CONFIGURATION
# ============================================================

UMCG_DIR = Path("/content/drive/MyDrive/UMCG")

PROJECT_DIR = UMCG_DIR / "NestedCV_CAM_FineTuneSelection"
SPLITS_DIR = PROJECT_DIR / "splits"

RESULTS_DIR = UMCG_DIR / "CAM_Improvement_V3_LowerFineTuneLR"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

WEIGHTS_PATH = Path(
    "/root/.keras/models/efficientnetb3_notop.h5"
)

IMG_SIZE = 188
BATCH_SIZE = 8
CAM_REDUCTION_RATIO = 24

# Two-stage training
STAGE1_EPOCHS = 20
STAGE2_EPOCHS = 30

STAGE1_LR = 1e-4
STAGE2_LR = 5e-6

EARLY_STOPPING_PATIENCE = 6
LR_PATIENCE = 3

# Create validation data from the outer training partition.
VALIDATION_SIZE = 0.20

# Run one fold per execution.
OUTER_FOLD_TO_RUN = 5

# Compute class weights using the training subset only.
USE_CLASS_WEIGHTS = True

# False protects completed results from accidental overwriting.
FORCE_RERUN = False

SEED = 42

# Threshold selection policy:
# Maximize validation balanced accuracy.
THRESHOLD_MIN = 0.20
THRESHOLD_MAX = 0.80
THRESHOLD_STEP = 0.01


# ============================================================
# 2. VALIDATE CONFIGURATION
# ============================================================

if not UMCG_DIR.exists():
    raise FileNotFoundError(
        f"UMCG directory not found: {UMCG_DIR}\n"
        "Mount Google Drive and verify the dataset path."
    )

if not SPLITS_DIR.exists():
    raise FileNotFoundError(
        f"Outer-fold split directory not found: {SPLITS_DIR}"
    )

if not WEIGHTS_PATH.exists():
    raise FileNotFoundError(
        f"EfficientNetB3 weights not found: {WEIGHTS_PATH}"
    )

if WEIGHTS_PATH.stat().st_size < 1_000_000:
    raise RuntimeError(
        f"Pretrained weights appear incomplete: {WEIGHTS_PATH}"
    )

if not 1 <= OUTER_FOLD_TO_RUN <= 5:
    raise ValueError("OUTER_FOLD_TO_RUN must be between 1 and 5.")

fold = OUTER_FOLD_TO_RUN
fold_split_dir = SPLITS_DIR / f"outer_fold_{fold}"

OUTER_TRAIN_CSV = fold_split_dir / "outer_train.csv"
OUTER_TEST_CSV = fold_split_dir / "outer_test.csv"

if not OUTER_TRAIN_CSV.exists():
    raise FileNotFoundError(
        f"Missing outer training split: {OUTER_TRAIN_CSV}"
    )

if not OUTER_TEST_CSV.exists():
    raise FileNotFoundError(
        f"Missing outer test split: {OUTER_TEST_CSV}"
    )

print("Configuration validated.")
print("TensorFlow:", tf.__version__)
print("Pretrained weights:", WEIGHTS_PATH)
print("Outer fold:", fold)
print("Experiment: V3 — Lower fine-tuning learning rate")
print("Stage 1 learning rate:", STAGE1_LR)
print("Stage 2 learning rate:", STAGE2_LR)
print("Results directory:", RESULTS_DIR)


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


set_seed(SEED + fold)


# ============================================================
# 4. IMAGE PATH AND LABEL LOADING
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

image_lookup = {}

for class_name in ["melanoma", "non_melanoma"]:
    class_dir = UMCG_DIR / class_name

    if not class_dir.exists():
        raise FileNotFoundError(
            f"Expected class directory not found: {class_dir}"
        )

    for p in class_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            key = p.name.lower()

            # Avoid silently mapping duplicate filenames to the
            # wrong image.
            if key in image_lookup:
                raise ValueError(
                    "Duplicate image filename found in the dataset: "
                    f"{p.name}\n"
                    f"First: {image_lookup[key]}\n"
                    f"Second: {p.resolve()}\n"
                    "Use unique filenames or update the path resolver."
                )

            image_lookup[key] = str(p.resolve())


def resolve_path(value):
    value = str(value).strip()
    p = Path(value)

    if p.is_file():
        return str(p.resolve())

    if p.name.lower() in image_lookup:
        return image_lookup[p.name.lower()]

    raise FileNotFoundError(
        f"Cannot resolve image path from split CSV: {value}"
    )


def normalize_label(value, filepath):
    if pd.notna(value):
        s = (
            str(value)
            .strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

        if s in {"1", "1.0", "melanoma", "mel"}:
            return 1

        if s in {
            "0", "0.0", "non_melanoma",
            "nonmelanoma", "non_melanocytic"
        }:
            return 0

    parent = Path(filepath).parent.name.lower()

    if parent == "melanoma":
        return 1

    if parent == "non_melanoma":
        return 0

    raise ValueError(
        f"Cannot determine binary label for {filepath}. "
        f"CSV label value: {value}"
    )


def load_csv(csv_path):
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Required split file missing: {csv_path}"
        )

    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    path_col = next(
        (
            c for c in [
                "filepath", "file_path", "image_path",
                "path", "filename", "image", "image_id"
            ]
            if c in df.columns
        ),
        None
    )

    label_col = next(
        (
            c for c in [
                "label", "target", "class", "class_name",
                "diagnosis", "category", "y", "y_true"
            ]
            if c in df.columns
        ),
        None
    )

    if path_col is None:
        raise ValueError(
            f"No recognized image-path column in {csv_path}.\n"
            f"Available columns: {list(df.columns)}"
        )

    paths = [resolve_path(x) for x in df[path_col]]

    if label_col is None:
        labels = [normalize_label(None, p) for p in paths]
    else:
        labels = [
            normalize_label(v, p)
            for v, p in zip(df[label_col], paths)
        ]

    result = pd.DataFrame({
        "filepath": paths,
        "label": labels
    })

    if result["filepath"].duplicated().any():
        duplicated = result.loc[
            result["filepath"].duplicated(),
            "filepath"
        ].tolist()

        raise ValueError(
            f"Duplicate image paths found in {csv_path}: "
            f"{duplicated[:5]}"
        )

    if set(result["label"]) != {0, 1}:
        raise ValueError(
            f"Both classes (0 and 1) must be present in {csv_path}. "
            f"Found: {result['label'].value_counts().to_dict()}"
        )

    return result.reset_index(drop=True)


# ============================================================
# 5. LOAD OUTER SPLITS AND CREATE INNER VALIDATION SPLIT
# ============================================================

outer_train_df = load_csv(OUTER_TRAIN_CSV)
test_df = load_csv(OUTER_TEST_CSV)

outer_train_paths = set(outer_train_df["filepath"])
test_paths = set(test_df["filepath"])

if not outer_train_paths.isdisjoint(test_paths):
    raise ValueError(
        "DATA LEAKAGE: outer training and outer test images overlap."
    )

# The validation set is taken only from outer_train_df.
# The outer test partition is not used during this operation.
train_df, valid_df = train_test_split(
    outer_train_df,
    test_size=VALIDATION_SIZE,
    random_state=SEED + fold,
    stratify=outer_train_df["label"]
)

train_df = train_df.reset_index(drop=True)
valid_df = valid_df.reset_index(drop=True)

train_paths = set(train_df["filepath"])
valid_paths = set(valid_df["filepath"])

assert train_paths.isdisjoint(valid_paths)
assert train_paths.isdisjoint(test_paths)
assert valid_paths.isdisjoint(test_paths)

assert train_paths | valid_paths == outer_train_paths

# Save the exact inner split so it can be reproduced later.
fold_dir = RESULTS_DIR / f"outer_fold_{fold}"
fold_dir.mkdir(parents=True, exist_ok=True)

train_split_path = fold_dir / "inner_train.csv"
valid_split_path = fold_dir / "inner_validation.csv"

if not FORCE_RERUN and (
    (fold_dir / "outer_test_predictions.csv").exists()
    or (fold_dir / "outer_test_metrics.json").exists()
):
    raise FileExistsError(
        f"Results already exist for fold {fold} in {fold_dir}.\n"
        "Set FORCE_RERUN=True only if you intend to replace them."
    )

train_df.to_csv(train_split_path, index=False)
valid_df.to_csv(valid_split_path, index=False)

print("\nFold:", fold)
print("Original outer training images:", len(outer_train_df))
print("Inner training images:", len(train_df))
print("Inner validation images:", len(valid_df))
print("Outer test images:", len(test_df))

print("Inner training labels:",
      train_df["label"].value_counts().to_dict())
print("Inner validation labels:",
      valid_df["label"].value_counts().to_dict())
print("Outer test labels:",
      test_df["label"].value_counts().to_dict())

print("Saved inner training split:", train_split_path)
print("Saved inner validation split:", valid_split_path)


# ============================================================
# 6. DATA GENERATORS
# ============================================================

# Experiment V3: same moderate augmentation as V2; only Stage 2 LR changes.
# Applied to inner-training images only; validation/test remain unaugmented.
train_datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.10,
    height_shift_range=0.10,
    shear_range=0.10,
    zoom_range=0.10,
    horizontal_flip=True,
    fill_mode="nearest"
)

# No augmentation for validation or testing.
eval_datagen = ImageDataGenerator()


def make_train_generator(df, seed):
    return train_datagen.flow_from_dataframe(
        dataframe=df,
        x_col="filepath",
        y_col="label",
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        class_mode="raw",
        shuffle=True,
        seed=seed,
        validate_filenames=True
    )


def make_eval_generator(df):
    return eval_datagen.flow_from_dataframe(
        dataframe=df,
        x_col="filepath",
        y_col="label",
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        class_mode="raw",
        shuffle=False,
        validate_filenames=True
    )


# ============================================================
# 7. BUILD EFFICIENTNETB3 + CHANNEL ATTENTION
# ============================================================

def build_model():
    inputs = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3),
        name="image_input"
    )

    backbone = EfficientNetB3(
        include_top=False,
        weights=None,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        name="efficientnetb3_backbone"
    )

    backbone.load_weights(str(WEIGHTS_PATH))
    backbone.trainable = False

    # Keep the pretrained backbone in inference mode.
    features = backbone(inputs, training=False)

    channels = int(features.shape[-1])
    hidden = max(1, channels // CAM_REDUCTION_RATIO)

    attention = layers.GlobalAveragePooling2D(
        name="cam_gap"
    )(features)

    attention = layers.Dense(
        hidden,
        activation="relu",
        name="cam_reduce"
    )(attention)

    attention = layers.Dense(
        channels,
        activation="sigmoid",
        name="cam_channel_weights"
    )(attention)

    attention = layers.Reshape(
        (1, 1, channels),
        name="cam_reshape"
    )(attention)

    features = layers.Multiply(
        name="cam_feature_scaling"
    )([features, attention])

    features = layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(features)

    features = layers.Dropout(
        0.30,
        name="head_dropout"
    )(features)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="melanoma_probability"
    )(features)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="EfficientNetB3_CAM"
    )

    model.compile(
        optimizer=Adam(learning_rate=STAGE1_LR),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.BinaryAccuracy(name="accuracy")
        ]
    )

    return model, backbone


# ============================================================
# 8. CLASS WEIGHTS FROM INNER TRAINING DATA ONLY
# ============================================================

if USE_CLASS_WEIGHTS:
    classes = np.array([0, 1])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df["label"].to_numpy()
    )

    class_weights = {
        int(c): float(w)
        for c, w in zip(classes, weights)
    }
else:
    class_weights = None

print("\nTraining class weights:", class_weights)


# ============================================================
# 9. PREPARE OUTPUT PATHS AND GENERATORS
# ============================================================

model_path = fold_dir / "best_cam_model.keras"
stage1_path = fold_dir / "stage1_best.keras"
stage2_path = fold_dir / "stage2_best.keras"

pred_path = fold_dir / "outer_test_predictions.csv"
metrics_path = fold_dir / "outer_test_metrics.json"
threshold_path = fold_dir / "inner_validation_threshold.json"

train_gen = make_train_generator(train_df, SEED + fold)
valid_gen = make_eval_generator(valid_df)
test_gen = make_eval_generator(test_df)


# ============================================================
# 10. STAGE 1 — TRAIN THE CLASSIFICATION HEAD
# ============================================================

model, backbone = build_model()

stage1_callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(stage1_path),
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_auc",
        mode="max",
        factor=0.5,
        patience=LR_PATIENCE,
        min_lr=1e-7,
        verbose=1
    )
]

print("\n" + "=" * 65)
print("STAGE 1 — TRAIN CLASSIFICATION HEAD")
print("=" * 65)

model.fit(
    train_gen,
    validation_data=valid_gen,
    epochs=STAGE1_EPOCHS,
    class_weight=class_weights,
    callbacks=stage1_callbacks,
    verbose=1
)

if not stage1_path.exists():
    raise RuntimeError(
        "Stage 1 did not produce a best checkpoint."
    )

# Restore the best stage-one checkpoint before fine-tuning.
del model, backbone
tf.keras.backend.clear_session()
gc.collect()

model = tf.keras.models.load_model(stage1_path)
backbone = model.get_layer("efficientnetb3_backbone")


# ============================================================
# 11. STAGE 2 — FINE-TUNE THE FINAL 30% OF THE BACKBONE
# ============================================================

backbone.trainable = True
start_index = int(len(backbone.layers) * 0.70)

for i, layer in enumerate(backbone.layers):
    layer.trainable = (
        i >= start_index
        and not isinstance(layer, layers.BatchNormalization)
    )

# The backbone call was defined with training=False, keeping
# pretrained BatchNorm statistics in inference mode.
model.compile(
    optimizer=Adam(learning_rate=STAGE2_LR),
    loss="binary_crossentropy",
    metrics=[
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.BinaryAccuracy(name="accuracy")
    ]
)

stage2_callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(stage2_path),
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_auc",
        mode="max",
        factor=0.5,
        patience=LR_PATIENCE,
        min_lr=1e-7,
        verbose=1
    )
]

print("\n" + "=" * 65)
print("STAGE 2 — FINE-TUNE BACKBONE")
print("=" * 65)

model.fit(
    train_gen,
    validation_data=valid_gen,
    epochs=STAGE2_EPOCHS,
    class_weight=class_weights,
    callbacks=stage2_callbacks,
    verbose=1
)

if not stage2_path.exists():
    raise RuntimeError(
        "Stage 2 did not produce a best checkpoint."
    )

del model, backbone
tf.keras.backend.clear_session()
gc.collect()


# ============================================================
# 12. SELECT THE BEST CHECKPOINT USING VALIDATION AUC
# ============================================================

# Evaluate both saved checkpoints on inner validation only.
# Do not inspect outer-test performance to choose a checkpoint.

stage1_model = tf.keras.models.load_model(stage1_path)
stage1_eval = stage1_model.evaluate(
    valid_gen, verbose=0, return_dict=True
)
stage1_val_auc = float(stage1_eval["auc"])

del stage1_model
tf.keras.backend.clear_session()
gc.collect()

stage2_model = tf.keras.models.load_model(stage2_path)
stage2_eval = stage2_model.evaluate(
    valid_gen, verbose=0, return_dict=True
)
stage2_val_auc = float(stage2_eval["auc"])

del stage2_model
tf.keras.backend.clear_session()
gc.collect()

print("\nStage 1 validation AUC:", stage1_val_auc)
print("Stage 2 validation AUC:", stage2_val_auc)

if stage2_val_auc > stage1_val_auc:
    selected_stage = "stage2"
    selected_path = stage2_path
else:
    selected_stage = "stage1"
    selected_path = stage1_path

# Keep a clearly named copy of the selected checkpoint.
import shutil
shutil.copy2(selected_path, model_path)

best_model = tf.keras.models.load_model(model_path)

print("Selected checkpoint:", selected_stage)
print("Selected model path:", model_path)


# ============================================================
# 13. SELECT THRESHOLD USING INNER VALIDATION ONLY
# ============================================================

valid_gen.reset()

valid_prob = best_model.predict(
    valid_gen, verbose=0
).reshape(-1)

valid_y = valid_df["label"].to_numpy().astype(int)

if len(valid_prob) != len(valid_y):
    raise RuntimeError(
        "Validation prediction count does not match validation labels."
    )


def threshold_score(y_true, probs, threshold):
    pred = (probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, pred, labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "balanced_accuracy": float(
            (sensitivity + specificity) / 2
        )
    }


threshold_candidates = np.round(
    np.arange(
        THRESHOLD_MIN,
        THRESHOLD_MAX + THRESHOLD_STEP / 2,
        THRESHOLD_STEP
    ),
    2
)

threshold_results = [
    threshold_score(valid_y, valid_prob, t)
    for t in threshold_candidates
]

# Primary criterion: balanced accuracy.
# Tie-breakers: accuracy, then closeness to 0.50.
threshold_results.sort(
    key=lambda x: (
        x["balanced_accuracy"],
        x["accuracy"],
        -abs(x["threshold"] - 0.50)
    ),
    reverse=True
)

best_threshold_result = threshold_results[0]
best_threshold = best_threshold_result["threshold"]

threshold_info = {
    "outer_fold": int(fold),
    "threshold": float(best_threshold),
    "selection_source": "inner_validation_only",
    "selected_checkpoint": selected_stage,
    "stage1_validation_auc": stage1_val_auc,
    "stage2_validation_auc": stage2_val_auc,
    "validation_metrics": best_threshold_result,
    "threshold_policy": "maximize_balanced_accuracy"
}

with open(threshold_path, "w") as f:
    json.dump(threshold_info, f, indent=2)

print("\nSelected threshold:", best_threshold)
print("Validation threshold metrics:", best_threshold_result)


# ============================================================
# 14. FINAL OUTER-TEST EVALUATION
# ============================================================

# The outer test set is used only now, after model selection
# and threshold selection have been completed.

test_gen.reset()

test_prob = best_model.predict(
    test_gen, verbose=0
).reshape(-1)

test_y = test_df["label"].to_numpy().astype(int)

if len(test_prob) != len(test_y):
    raise RuntimeError(
        "Outer-test prediction count does not match test labels."
    )

test_pred = (test_prob >= best_threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    test_y, test_pred, labels=[0, 1]
).ravel()

test_metrics = {
    "outer_fold": int(fold),
    "selected_checkpoint": selected_stage,
    "threshold": float(best_threshold),
    "accuracy": float(accuracy_score(test_y, test_pred)),
    "sensitivity": float(
        recall_score(test_y, test_pred, zero_division=0)
    ),
    "specificity": float(
        tn / (tn + fp) if (tn + fp) else 0.0
    ),
    "precision": float(
        precision_score(test_y, test_pred, zero_division=0)
    ),
    "f1": float(
        f1_score(test_y, test_pred, zero_division=0)
    ),
    "roc_auc": float(roc_auc_score(test_y, test_prob)),
    "pr_auc_average_precision": float(
        average_precision_score(test_y, test_prob)
    ),
    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "tp": int(tp),
    "n_train": int(len(train_df)),
    "n_validation": int(len(valid_df)),
    "n_outer_test": int(len(test_df)),
    "stage1_validation_auc": stage1_val_auc,
    "stage2_validation_auc": stage2_val_auc
}

predictions = pd.DataFrame({
    "outer_fold": fold,
    "filepath": test_df["filepath"],
    "y_true": test_y,
    "y_prob": test_prob,
    "y_pred": test_pred,
    "threshold": best_threshold
})

predictions.to_csv(pred_path, index=False)

with open(metrics_path, "w") as f:
    json.dump(test_metrics, f, indent=2)


# ============================================================
# 15. DISPLAY AND SAVE RESULTS
# ============================================================

print("\n" + "=" * 65)
print(f"OUTER TEST RESULTS — FOLD {fold}")
print("=" * 65)

for key, value in test_metrics.items():
    print(f"{key:32s}: {value}")

print("\nSaved files:")
print("Selected model:", model_path)
print("Predictions:", pred_path)
print("Metrics:", metrics_path)
print("Threshold:", threshold_path)
print("Inner training split:", train_split_path)
print("Inner validation split:", valid_split_path)

# Release memory.
del best_model, train_gen, valid_gen, test_gen
tf.keras.backend.clear_session()
gc.collect()

print(f"\nFold {fold} completed successfully.")