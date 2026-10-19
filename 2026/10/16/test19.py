
# ============================================================
# CLASS-WEIGHTED BCE EXPERIMENT
# ONE OUTER FOLD PER RUN
#
# Reuses the previously selected depth and epoch count
# for each fold. Only the training loss weighting changes.
# ============================================================

from google.colab import drive
drive.mount("/content/drive")

import os
import gc
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, confusion_matrix, recall_score,
    precision_score, f1_score, roc_auc_score,
    average_precision_score
)

# ============================================================
# SETTINGS
# ============================================================

SEED = 42
DATASET_PATH = "/content/drive/MyDrive/UMCG"

BASE_ROOT = os.path.join(
    DATASET_PATH, "NestedCV_CAM_FineTuneSelection"
)

# IMPORTANT: change this to 1, 2, 3, 4, then 5. 
OUTER_FOLD_TO_RUN = 1

IMAGE_SIZE = 188
BATCH_SIZE = 8
LEARNING_RATE = 0.0001
THRESHOLD = 0.50

SPLIT_ROOT = os.path.join(BASE_ROOT, "splits")
SEARCH_CSV = os.path.join(
    BASE_ROOT, "inner_search_progress.csv"
)

WEIGHTED_ROOT = os.path.join(
    DATASET_PATH, "ClassWeightedBCE_SelectedBaselineConfigs"
)

WEIGHTED_MODEL_ROOT = os.path.join(
    WEIGHTED_ROOT, "models"
)

os.makedirs(WEIGHTED_MODEL_ROOT, exist_ok=True)

# ------------------------------------------------------------
# Seeds and GPU memory
# ------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

# ------------------------------------------------------------
# Load saved inner-search results.
# Pick depth by mean validation ROC-AUC; epochs by median
# best epoch for that depth in the three inner folds.
# ------------------------------------------------------------

if not os.path.exists(SEARCH_CSV):
    raise FileNotFoundError(SEARCH_CSV)

search_df = pd.read_csv(SEARCH_CSV)

fold_search = search_df[
    search_df["outer_fold"].astype(int) == OUTER_FOLD_TO_RUN
].copy()

if fold_search.empty:
    raise ValueError(
        f"No saved inner-search results for outer fold "
        f"{OUTER_FOLD_TO_RUN}."
    )

candidate_summary = (
    fold_search
    .groupby("fine_tune_layers", as_index=False)
    .agg(
        mean_val_auc=("best_val_roc_auc", "mean"),
        median_best_epoch=("best_epoch", "median"),
        inner_folds=("inner_fold", "nunique")
    )
)

if not (candidate_summary["inner_folds"] == 3).all():
    raise ValueError(
        "At least one candidate is missing an inner-fold result."
    )

candidate_summary = candidate_summary.sort_values(
    ["mean_val_auc", "fine_tune_layers"],
    ascending=[False, True]
).reset_index(drop=True)

selected_depth = int(
    candidate_summary.iloc[0]["fine_tune_layers"]
)

selected_epochs = max(
    1,
    int(round(candidate_summary.iloc[0]["median_best_epoch"]))
)

print("=" * 70)
print(f"CLASS-WEIGHTED BCE: OUTER FOLD {OUTER_FOLD_TO_RUN}")
print("=" * 70)

print("\nInner-search summary:")
print(candidate_summary.to_string(index=False))

print("\nSelected depth:", selected_depth)
print("Selected epochs:", selected_epochs)

# ------------------------------------------------------------
# Load saved outer train and outer test split.
# ------------------------------------------------------------

fold_split_dir = os.path.join(
    SPLIT_ROOT, f"outer_fold_{OUTER_FOLD_TO_RUN}"
)

outer_train_df = pd.read_csv(
    os.path.join(fold_split_dir, "outer_train.csv")
)

outer_test_df = pd.read_csv(
    os.path.join(fold_split_dir, "outer_test.csv")
)

outer_train_df["label"] = outer_train_df["label"].astype(int)
outer_test_df["label"] = outer_test_df["label"].astype(int)

# ------------------------------------------------------------
# Output paths and resume check.
# ------------------------------------------------------------

fold_model_dir = os.path.join(
    WEIGHTED_MODEL_ROOT,
    f"outer_fold_{OUTER_FOLD_TO_RUN}"
)

os.makedirs(fold_model_dir, exist_ok=True)

prediction_path = os.path.join(
    fold_model_dir, "outer_test_predictions.csv"
)

result_path = os.path.join(
    fold_model_dir, "fold_result.csv"
)

if os.path.exists(prediction_path) and os.path.exists(result_path):
    print("\nThis fold is already complete. Saved predictions found.")
    print(pd.read_csv(result_path).to_string(index=False))
    raise SystemExit("Nothing to retrain for this fold.")

# ------------------------------------------------------------
# Calculate class weights from outer-training labels ONLY.
#
# Class 0 = non_melanoma
# Class 1 = melanoma
# ------------------------------------------------------------

y_train = outer_train_df["label"].to_numpy(dtype=int)

classes = np.array([0, 1])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(classes, weights)
}

print("\nTraining class counts:")
print(outer_train_df["label"].value_counts().sort_index())

print("\nClass weights:")
print(class_weights)

# ------------------------------------------------------------
# Data generators.
# Only training images receive augmentation.
# ------------------------------------------------------------

train_datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

plain_datagen = ImageDataGenerator()

fold_seed = SEED + OUTER_FOLD_TO_RUN

train_gen = train_datagen.flow_from_dataframe(
    dataframe=outer_train_df,
    x_col="filepath",
    y_col="label",
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    color_mode="rgb",
    class_mode="raw",
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=fold_seed,
    interpolation="bicubic"
)

test_gen = plain_datagen.flow_from_dataframe(
    dataframe=outer_test_df,
    x_col="filepath",
    y_col="label",
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    color_mode="rgb",
    class_mode="raw",
    batch_size=BATCH_SIZE,
    shuffle=False,
    interpolation="bicubic"
)

# ------------------------------------------------------------
# Build the same EfficientNet-B3 + CAM architecture.
# ------------------------------------------------------------

def create_model(fine_tune_layers):

    inputs = layers.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        name="input_image"
    )

    backbone = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs
    )

    backbone.trainable = True

    for layer in backbone.layers:
        layer.trainable = False

    for layer in backbone.layers[-fine_tune_layers:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

    x = backbone.output
    channels = int(x.shape[-1])
    reduced_channels = channels // 24

    attention = layers.GlobalAveragePooling2D(
        name="cam_gap"
    )(x)

    attention = layers.Reshape(
        (1, 1, channels),
        name="cam_reshape"
    )(attention)

    attention = layers.Dense(
        reduced_channels,
        activation="swish",
        kernel_initializer="he_normal",
        use_bias=False,
        name="cam_fc_reduced"
    )(attention)

    attention = layers.Dense(
        channels,
        activation="sigmoid",
        kernel_initializer="he_normal",
        use_bias=False,
        name="cam_fc_channels"
    )(attention)

    x = layers.Multiply(
        name="channel_attention"
    )([x, attention])

    x = layers.GlobalAveragePooling2D(
        name="final_gap"
    )(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="melanoma_probability"
    )(x)

    model = tf.keras.Model(
        inputs, outputs,
        name="EfficientNetB3_CAM_ClassWeighted"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # Check the backbone really has trainable parameters.
    trainable_backbone_params = sum(
        int(np.prod(weight.shape))
        for layer in backbone.layers
        for weight in layer.trainable_weights
    )

    if trainable_backbone_params == 0:
        raise RuntimeError("No trainable EfficientNet parameters found.")

    print("Trainable backbone parameters:", trainable_backbone_params)

    return model

# ------------------------------------------------------------
# Train this outer fold only.
# class_weight is the sole intended training change.
# ------------------------------------------------------------

set_seed(fold_seed)
tf.keras.backend.clear_session()
gc.collect()

model = create_model(selected_depth)

print("\nStarting weighted training...")
print("Outer training images:", len(outer_train_df))
print("Outer test images:", len(outer_test_df))
print("Batch size:", BATCH_SIZE)
print("Epochs:", selected_epochs)

model.fit(
    train_gen,
    epochs=selected_epochs,
    class_weight=class_weights,
    verbose=2
)

# ------------------------------------------------------------
# Evaluate outer test exactly once, at threshold 0.50.
# ------------------------------------------------------------

test_gen.reset()

probabilities = model.predict(
    test_gen,
    verbose=0
).ravel()

y_true = outer_test_df["label"].to_numpy(dtype=int)
predictions = (probabilities >= THRESHOLD).astype(int)

cm = confusion_matrix(
    y_true, predictions, labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

metrics = {
    "outer_fold": OUTER_FOLD_TO_RUN,
    "selected_fine_tune_layers": selected_depth,
    "selected_epochs": selected_epochs,
    "class_weight_non_melanoma": class_weights[0],
    "class_weight_melanoma": class_weights[1],
    "threshold": THRESHOLD,
    "accuracy": accuracy_score(y_true, predictions),
    "sensitivity": recall_score(y_true, predictions, zero_division=0),
    "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
    "precision": precision_score(y_true, predictions, zero_division=0),
    "f1": f1_score(y_true, predictions, zero_division=0),
    "roc_auc": roc_auc_score(y_true, probabilities),
    "pr_auc": average_precision_score(y_true, probabilities),
    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "tp": int(tp)
}

print("\n" + "=" * 70)
print(f"CLASS-WEIGHTED OUTER FOLD {OUTER_FOLD_TO_RUN} RESULTS")
print("=" * 70)

for key, value in metrics.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:32s}: {value:.4f}")
    else:
        print(f"{key:32s}: {value}")

print("\nConfusion matrix:")
print(cm)

# ------------------------------------------------------------
# Save predictions, result, and model.
# ------------------------------------------------------------

pred_df = outer_test_df.copy()
pred_df["probability_melanoma"] = probabilities
pred_df["prediction"] = predictions
pred_df["correct"] = pred_df["label"] == predictions

pred_df.to_csv(prediction_path, index=False)
pd.DataFrame([metrics]).to_csv(result_path, index=False)

model.save(
    os.path.join(fold_model_dir, "class_weighted_model.keras")
)

# Update the combined progress CSV without overwriting other folds.
combined_path = os.path.join(
    WEIGHTED_ROOT, "outer_fold_results_partial.csv"
)

if os.path.exists(combined_path):
    combined = pd.read_csv(combined_path)
    combined = combined[
        combined["outer_fold"].astype(int) != OUTER_FOLD_TO_RUN
    ]
else:
    combined = pd.DataFrame()

combined = pd.concat(
    [combined, pd.DataFrame([metrics])],
    ignore_index=True
).sort_values("outer_fold")

combined.to_csv(combined_path, index=False)

print("\nSaved fold results to:")
print(fold_model_dir)

del model, train_gen, test_gen
tf.keras.backend.clear_session()
gc.collect()
print("\nFold complete.")


# After Fold 1 finishes, change:"OUTER_FOLD_TO_RUN = 1" to 2, then run again. Repeat for folds 3, 4, and 5.


# ============================================================
# CLASS-WEIGHTED VS UNWEIGHTED BASELINE
# No retraining.
# ============================================================

from google.colab import drive
drive.mount("/content/drive")

import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

DATASET_PATH = "/content/drive/MyDrive/UMCG"

BASE_ROOT = os.path.join(
    DATASET_PATH, "NestedCV_CAM_FineTuneSelection"
)

WEIGHTED_ROOT = os.path.join(
    DATASET_PATH, "ClassWeightedBCE_SelectedBaselineConfigs"
)

BASE_MODEL_ROOT = os.path.join(BASE_ROOT, "models")
WEIGHTED_MODEL_ROOT = os.path.join(WEIGHTED_ROOT, "models")

THRESHOLD = 0.50

def calculate_metrics(y_true, probabilities):

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    cm = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "sensitivity": recall_score(
            y_true, predictions, zero_division=0
        ),
        "specificity": (
            tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": cm,
        "predictions": predictions
    }

fold_rows = []
baseline_frames = []
weighted_frames = []

for fold in range(1, 6):

    baseline_path = os.path.join(
        BASE_MODEL_ROOT,
        f"outer_fold_{fold}",
        "outer_test_predictions.csv"
    )

    weighted_path = os.path.join(
        WEIGHTED_MODEL_ROOT,
        f"outer_fold_{fold}",
        "outer_test_predictions.csv"
    )

    if not os.path.exists(baseline_path):
        raise FileNotFoundError(baseline_path)

    if not os.path.exists(weighted_path):
        raise FileNotFoundError(
            f"Weighted Fold {fold} is incomplete:\n{weighted_path}"
        )

    base = pd.read_csv(baseline_path)
    weighted = pd.read_csv(weighted_path)

    # Verify that predictions refer to the same test images.
    if set(base["filepath"]) != set(weighted["filepath"]):
        raise ValueError(
            f"Test image sets do not match for fold {fold}."
        )

    # Align both datasets by filepath before comparing.
    base = base.sort_values("filepath").reset_index(drop=True)
    weighted = weighted.sort_values("filepath").reset_index(drop=True)

    if not np.array_equal(
        base["label"].to_numpy(dtype=int),
        weighted["label"].to_numpy(dtype=int)
    ):
        raise ValueError(
            f"Labels differ for fold {fold}."
        )

    y_true = base["label"].to_numpy(dtype=int)

    base_probs = base[
        "probability_melanoma"
    ].to_numpy(dtype=float)

    weighted_probs = weighted[
        "probability_melanoma"
    ].to_numpy(dtype=float)

    base_metrics = calculate_metrics(y_true, base_probs)
    weighted_metrics = calculate_metrics(y_true, weighted_probs)

    for method, result in [
        ("Unweighted BCE", base_metrics),
        ("Class-weighted BCE", weighted_metrics)
    ]:
        fold_rows.append({
            "fold": fold,
            "method": method,
            **{
                key: value
                for key, value in result.items()
                if key not in ["predictions", "confusion_matrix"]
            }
        })

    base["outer_fold"] = fold
    weighted["outer_fold"] = fold

    baseline_frames.append(base)
    weighted_frames.append(weighted)

fold_results = pd.DataFrame(fold_rows)

fold_results.to_csv(
    os.path.join(
        WEIGHTED_ROOT,
        "weighted_vs_unweighted_fold_results.csv"
    ),
    index=False
)

metrics = [
    "accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "roc_auc",
    "pr_auc"
]

print("=" * 75)
print("PER-FOLD COMPARISON")
print("=" * 75)

print(fold_results.to_string(index=False))

print("\n")
print("=" * 75)
print("MEAN ± SD")
print("=" * 75)

summary_rows = []

for method in fold_results["method"].unique():

    sub = fold_results[
        fold_results["method"] == method
    ]

    print("\n" + method)

    for metric in metrics:

        values = sub[metric].to_numpy(dtype=float)

        mean_value = float(np.mean(values))
        sd_value = float(np.std(values, ddof=1))

        print(
            f"{metric:12s}: "
            f"{mean_value:.4f} ± {sd_value:.4f}"
        )

        summary_rows.append({
            "method": method,
            "metric": metric,
            "mean": mean_value,
            "sd": sd_value
        })

pd.DataFrame(summary_rows).to_csv(
    os.path.join(
        WEIGHTED_ROOT,
        "weighted_vs_unweighted_mean_sd.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# Pooled OOF results
# ------------------------------------------------------------

for method, frames in [
    ("Unweighted BCE", baseline_frames),
    ("Class-weighted BCE", weighted_frames)
]:

    oof = pd.concat(frames, ignore_index=True)

    if len(oof) != 170 or oof["filepath"].nunique() != 170:
        raise ValueError(
            f"{method}: Expected exactly 170 unique OOF images."
        )

    y_true = oof["label"].to_numpy(dtype=int)

    probabilities = oof[
        "probability_melanoma"
    ].to_numpy(dtype=float)

    result = calculate_metrics(y_true, probabilities)

    print("\n")
    print("=" * 75)
    print(method, "- POOLED OOF")
    print("=" * 75)

    for metric in metrics:
        print(f"{metric:12s}: {result[metric]:.4f}")

    print("\nConfusion matrix:")
    print(result["confusion_matrix"])

    oof["prediction_at_050"] = result["predictions"]

    oof.to_csv(
        os.path.join(
            WEIGHTED_ROOT,
            "pooled_oof_" + method.lower().replace(" ", "_") + ".csv"
        ),
        index=False
    )

print("\nComparison saved to:")
print(WEIGHTED_ROOT)
