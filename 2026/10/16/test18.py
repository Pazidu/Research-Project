# ============================================================
# VALIDATION-BASED THRESHOLD CALIBRATION
# Run ONE outer fold per session to reduce RAM usage.
#
# Uses existing nested-CV splits, search results and test
# predictions. Does not change or retrain the outer test models.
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

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve
)

# ============================================================
# SETTINGS
# ============================================================

SEED = 42

DATASET_PATH = "/content/drive/MyDrive/UMCG"

ROOT = os.path.join(
    DATASET_PATH,
    "NestedCV_CAM_FineTuneSelection"
)

SPLIT_ROOT = os.path.join(ROOT, "splits")
MODEL_ROOT = os.path.join(ROOT, "models")

SEARCH_CSV = os.path.join(
    ROOT, "inner_search_progress.csv"
)

OUTER_RESULTS_CSV = os.path.join(
    ROOT, "outer_fold_results_partial.csv"
)

# Change this to 1, 2, 3, 4, then 5.
OUTER_FOLD_TO_CALIBRATE = 1

IMAGE_SIZE = 188
BATCH_SIZE = 8
LEARNING_RATE = 0.0001
INNER_FOLDS = 3
THRESHOLD_BASELINE = 0.50

CALIBRATION_ROOT = os.path.join(
    ROOT, "validation_threshold_calibration"
)

os.makedirs(CALIBRATION_ROOT, exist_ok=True)

VALID_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
)

# Configure GPU memory growth if possible.
for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


# ============================================================
# LOAD THE SAVED FOLD CONFIGURATION
# ============================================================

if not os.path.exists(SEARCH_CSV):
    raise FileNotFoundError(SEARCH_CSV)

if not os.path.exists(OUTER_RESULTS_CSV):
    raise FileNotFoundError(OUTER_RESULTS_CSV)

search_df = pd.read_csv(SEARCH_CSV)
outer_results_df = pd.read_csv(OUTER_RESULTS_CSV)

required_columns = [
    "outer_fold",
    "inner_fold",
    "fine_tune_layers",
    "best_epoch"
]

if not all(c in search_df.columns for c in required_columns):
    raise ValueError(
        "The saved inner-search CSV is missing required columns."
    )

if "selected_fine_tune_layers" not in outer_results_df.columns:
    raise ValueError(
        "The saved outer-fold results do not contain selected_fine_tune_layers. "
        "Check outer_fold_results_partial.csv."
    )

fold_rows = outer_results_df[
    outer_results_df["outer_fold"].astype(int)
    == OUTER_FOLD_TO_CALIBRATE
]

if fold_rows.empty:
    raise ValueError(
        f"No saved outer-fold result for fold "
        f"{OUTER_FOLD_TO_CALIBRATE}."
    )

selected_depth = int(
    fold_rows.iloc[0]["selected_fine_tune_layers"]
)

print("=" * 70)
print(
    f"THRESHOLD CALIBRATION: OUTER FOLD "
    f"{OUTER_FOLD_TO_CALIBRATE}"
)
print("=" * 70)

print("Selected fine-tuning depth:", selected_depth)


# ============================================================
# LOAD THE SAVED OUTER TRAINING SET
# ============================================================

fold_split_dir = os.path.join(
    SPLIT_ROOT,
    f"outer_fold_{OUTER_FOLD_TO_CALIBRATE}"
)

outer_train_df = pd.read_csv(
    os.path.join(fold_split_dir, "outer_train.csv")
)

outer_test_df = pd.read_csv(
    os.path.join(fold_split_dir, "outer_test.csv")
)

outer_train_df["label"] = outer_train_df["label"].astype(int)
outer_test_df["label"] = outer_test_df["label"].astype(int)

print("Outer train images:", len(outer_train_df))
print("Outer test images:", len(outer_test_df))


# ============================================================
# MODEL DEFINITION: SAME EFFICIENTNET-B3 + CAM
# ============================================================

def create_model(fine_tune_layers):

    inputs = layers.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        name="input_image"
    )

    base_model = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs
    )

    base_model.trainable = True

    for layer in base_model.layers:
        layer.trainable = False

    for layer in base_model.layers[-fine_tune_layers:]:

        if not isinstance(
            layer,
            layers.BatchNormalization
        ):
            layer.trainable = True

    x = base_model.output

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
        inputs,
        outputs,
        name="EfficientNetB3_CAM_UMCG"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ============================================================
# GENERATORS
# ============================================================

def make_generator(dataframe, training, seed):

    if training:
        datagen = ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True
        )
    else:
        datagen = ImageDataGenerator()

    return datagen.flow_from_dataframe(
        dataframe=dataframe,
        x_col="filepath",
        y_col="label",
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        color_mode="rgb",
        class_mode="raw",
        batch_size=BATCH_SIZE,
        shuffle=training,
        seed=seed if training else None,
        interpolation="bicubic"
    )


# ============================================================
# PREPARE CHECKPOINT DIRECTORY
# ============================================================

calibration_fold_dir = os.path.join(
    CALIBRATION_ROOT,
    f"outer_fold_{OUTER_FOLD_TO_CALIBRATE}"
)

os.makedirs(
    calibration_fold_dir,
    exist_ok=True
)


# ============================================================
# INNER OUT-OF-FOLD VALIDATION PREDICTIONS
# ============================================================

inner_cv = StratifiedKFold(
    n_splits=INNER_FOLDS,
    shuffle=True,
    random_state=SEED + OUTER_FOLD_TO_CALIBRATE
)

for inner_fold, (
    train_idx,
    val_idx
) in enumerate(
    inner_cv.split(
        outer_train_df["filepath"],
        outer_train_df["label"]
    ),
    start=1
):

    prediction_path = os.path.join(
        calibration_fold_dir,
        f"inner_fold_{inner_fold}_validation_predictions.csv"
    )

    # Resume completed inner fold.
    if os.path.exists(prediction_path):
        saved_preds = pd.read_csv(prediction_path)

        expected_paths = set(
            outer_train_df.iloc[val_idx]["filepath"]
        )

        if set(saved_preds["filepath"]) == expected_paths:
            print(
                f"\nInner fold {inner_fold} already saved. Skipping."
            )
            continue
        else:
            print(
                f"\nSaved predictions for inner fold {inner_fold} "
                "do not match the current split. Recomputing."
            )
            os.remove(prediction_path)

    inner_train_df = (
        outer_train_df.iloc[train_idx]
        .copy()
        .reset_index(drop=True)
    )

    inner_val_df = (
        outer_train_df.iloc[val_idx]
        .copy()
        .reset_index(drop=True)
    )

    # Use the best epoch for the selected depth recorded by
    # the previous inner-search procedure for this inner fold.
    epoch_rows = search_df[
        (search_df["outer_fold"].astype(int)
         == OUTER_FOLD_TO_CALIBRATE)
        & (search_df["inner_fold"].astype(int)
           == inner_fold)
        & (search_df["fine_tune_layers"].astype(int)
           == selected_depth)
    ]

    if epoch_rows.empty:
        raise ValueError(
            f"No saved best epoch for outer fold "
            f"{OUTER_FOLD_TO_CALIBRATE}, inner fold "
            f"{inner_fold}, depth {selected_depth}."
        )

    selected_epoch = int(
        epoch_rows.iloc[-1]["best_epoch"]
    )

    trial_seed = (
        (SEED + OUTER_FOLD_TO_CALIBRATE * 100 + inner_fold)
        * 10
        + selected_depth
    )

    print("\n" + "-" * 65)
    print(
        f"Outer fold {OUTER_FOLD_TO_CALIBRATE}, "
        f"inner fold {inner_fold}"
    )

    print("Selected depth:", selected_depth)
    print("Training epochs:", selected_epoch)

    set_seed(trial_seed)

    tf.keras.backend.clear_session()
    gc.collect()

    train_gen = make_generator(
        inner_train_df,
        training=True,
        seed=trial_seed
    )

    val_gen = make_generator(
        inner_val_df,
        training=False,
        seed=trial_seed
    )

    model = create_model(selected_depth)

    model.fit(
        train_gen,
        epochs=selected_epoch,
        verbose=2
    )

    # Validation predictions: this inner fold was not used
    # to calculate gradient updates for this model.
    val_gen.reset()

    probabilities = model.predict(
        val_gen,
        verbose=0
    ).ravel()

    validation_predictions_df = inner_val_df[
        ["filepath", "label"]
    ].copy()

    validation_predictions_df[
        "probability_melanoma"
    ] = probabilities

    validation_predictions_df[
        "inner_fold"
    ] = inner_fold

    validation_predictions_df[
        "selected_fine_tune_layers"
    ] = selected_depth

    validation_predictions_df[
        "epochs_used"
    ] = selected_epoch

    validation_predictions_df.to_csv(
        prediction_path,
        index=False
    )

    print(
        "Saved inner validation predictions:",
        prediction_path
    )

    # Clear memory after every training run.
    del model
    del train_gen
    del val_gen
    tf.keras.backend.clear_session()
    gc.collect()


# ============================================================
# SELECT THRESHOLD FROM INNER OOF PREDICTIONS
# ============================================================

prediction_frames = []

for inner_fold in range(1, INNER_FOLDS + 1):

    path = os.path.join(
        calibration_fold_dir,
        f"inner_fold_{inner_fold}_validation_predictions.csv"
    )

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing inner validation predictions: {path}"
        )

    prediction_frames.append(
        pd.read_csv(path)
    )

inner_oof_df = pd.concat(
    prediction_frames,
    ignore_index=True
)

# Every outer-training image must appear exactly once.
if len(inner_oof_df) != len(outer_train_df):
    raise ValueError(
        f"Expected {len(outer_train_df)} inner OOF predictions, "
        f"got {len(inner_oof_df)}."
    )

if inner_oof_df["filepath"].nunique() != len(outer_train_df):
    raise ValueError(
        "Duplicate or missing image paths in inner OOF predictions."
    )

inner_oof_df.to_csv(
    os.path.join(
        calibration_fold_dir,
        "inner_oof_predictions.csv"
    ),
    index=False
)

y_val = inner_oof_df["label"].to_numpy(dtype=int)
p_val = inner_oof_df[
    "probability_melanoma"
].to_numpy(dtype=float)

fpr, tpr, thresholds = roc_curve(
    y_val,
    p_val
)

# Youden's J = sensitivity + specificity - 1
# which is equivalent to TPR - FPR.
finite = np.isfinite(thresholds)

if not finite.any():
    raise RuntimeError(
        "Could not find a finite validation threshold."
    )

valid_thresholds = thresholds[finite]
valid_j = (tpr - fpr)[finite]

best_idx = int(
    np.argmax(valid_j)
)

selected_threshold = float(
    valid_thresholds[best_idx]
)

threshold_report = pd.DataFrame([{
    "outer_fold": OUTER_FOLD_TO_CALIBRATE,
    "selected_fine_tune_layers": selected_depth,
    "threshold_youden_j": selected_threshold,
    "inner_oof_roc_auc": roc_auc_score(y_val, p_val),
    "inner_oof_sensitivity_at_threshold": recall_score(
        y_val,
        (p_val >= selected_threshold).astype(int),
        zero_division=0
    ),
    "inner_oof_specificity_at_threshold": (
        confusion_matrix(
            y_val,
            (p_val >= selected_threshold).astype(int),
            labels=[0, 1]
        )[0, 0]
        /
        max(
            1,
            confusion_matrix(
                y_val,
                (p_val >= selected_threshold).astype(int),
                labels=[0, 1]
            )[0, 0]
            +
            confusion_matrix(
                y_val,
                (p_val >= selected_threshold).astype(int),
                labels=[0, 1]
            )[0, 1]
        )
    )
}])

threshold_path = os.path.join(
    calibration_fold_dir,
    "validation_selected_threshold.csv"
)

threshold_report.to_csv(
    threshold_path,
    index=False
)

print("\n" + "=" * 70)
print("VALIDATION-SELECTED THRESHOLD")
print("=" * 70)

print(
    threshold_report.to_string(index=False)
)


# ============================================================
# APPLY THE VALIDATION THRESHOLD TO THE SAVED OUTER TEST
# ============================================================

test_prediction_path = os.path.join(
    MODEL_ROOT,
    f"outer_fold_{OUTER_FOLD_TO_CALIBRATE}",
    "outer_test_predictions.csv"
)

if not os.path.exists(test_prediction_path):
    raise FileNotFoundError(test_prediction_path)

test_df = pd.read_csv(
    test_prediction_path
)

y_test = test_df["label"].to_numpy(dtype=int)
p_test = test_df[
    "probability_melanoma"
].to_numpy(dtype=float)


def metrics_at_threshold(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    return {
        "threshold": float(threshold),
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
        "tp": int(tp)
    }


fixed_result = metrics_at_threshold(
    y_test,
    p_test,
    THRESHOLD_BASELINE
)

calibrated_result = metrics_at_threshold(
    y_test,
    p_test,
    selected_threshold
)

test_comparison = pd.DataFrame([
    {
        "outer_fold": OUTER_FOLD_TO_CALIBRATE,
        "method": "Fixed threshold 0.50",
        **fixed_result
    },
    {
        "outer_fold": OUTER_FOLD_TO_CALIBRATE,
        "method": "Inner-validation Youden threshold",
        **calibrated_result
    }
])

test_comparison.to_csv(
    os.path.join(
        calibration_fold_dir,
        "outer_test_threshold_comparison.csv"
    ),
    index=False
)

print("\n" + "=" * 70)
print("OUTER TEST: FIXED VS VALIDATION-SELECTED THRESHOLD")
print("=" * 70)

print(
    test_comparison.to_string(index=False)
)

print("\nSaved calibration results to:")
print(calibration_fold_dir)


# after that change just this line: "OUTER_FOLD_TO_CALIBRATE = 1" to 2, 3, 4, and 5 in separate runs to calibrate all outer folds.




# ============================================================
# AGGREGATE FIVE-FOLD THRESHOLD CALIBRATION RESULTS
# Run after folds 1-5 have completed Cell 1.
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

ROOT = (
    "/content/drive/MyDrive/UMCG/"
    "NestedCV_CAM_FineTuneSelection"
)

MODEL_ROOT = os.path.join(
    ROOT, "models"
)

CALIBRATION_ROOT = os.path.join(
    ROOT, "validation_threshold_calibration"
)

THRESHOLD_BASELINE = 0.50

fold_comparisons = []
test_frames = []

for fold in range(1, 6):

    fold_dir = os.path.join(
        CALIBRATION_ROOT,
        f"outer_fold_{fold}"
    )

    comparison_path = os.path.join(
        fold_dir,
        "outer_test_threshold_comparison.csv"
    )

    threshold_path = os.path.join(
        fold_dir,
        "validation_selected_threshold.csv"
    )

    test_prediction_path = os.path.join(
        MODEL_ROOT,
        f"outer_fold_{fold}",
        "outer_test_predictions.csv"
    )

    for required_path in [
        comparison_path,
        threshold_path,
        test_prediction_path
    ]:
        if not os.path.exists(required_path):
            raise FileNotFoundError(
                f"Fold {fold} is incomplete:\n{required_path}"
            )

    comparison = pd.read_csv(
        comparison_path
    )

    fold_comparisons.append(comparison)

    threshold_df = pd.read_csv(
        threshold_path
    )

    threshold = float(
        threshold_df.iloc[0]["threshold_youden_j"]
    )

    test_df = pd.read_csv(
        test_prediction_path
    )

    test_df["outer_fold"] = fold
    test_df["threshold_youden_j"] = threshold

    test_frames.append(test_df)

# ------------------------------------------------------------
# Fold-wise comparison
# ------------------------------------------------------------

all_comparisons = pd.concat(
    fold_comparisons,
    ignore_index=True
)

all_comparisons.to_csv(
    os.path.join(
        CALIBRATION_ROOT,
        "all_fold_threshold_comparisons.csv"
    ),
    index=False
)

metric_names = [
    "accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "roc_auc",
    "pr_auc"
]

print("=" * 75)
print("FOLD-WISE THRESHOLD COMPARISON")
print("=" * 75)

print(
    all_comparisons.to_string(index=False)
)

# Mean ± SD by method.
summary_rows = []

print("\n")
print("=" * 75)
print("MEAN ± SD BY THRESHOLD METHOD")
print("=" * 75)

for method in all_comparisons["method"].unique():

    sub = all_comparisons[
        all_comparisons["method"] == method
    ]

    print("\nMethod:", method)

    for metric in metric_names:

        values = sub[metric].to_numpy(dtype=float)

        mean_value = float(
            np.mean(values)
        )

        sd_value = float(
            np.std(values, ddof=1)
        )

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
        CALIBRATION_ROOT,
        "mean_sd_by_threshold_method.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# Pooled OOF results:
# fixed 0.50 and fold-specific validation threshold.
# ------------------------------------------------------------

oof_df = pd.concat(
    test_frames,
    ignore_index=True
)

if len(oof_df) != 170:
    raise ValueError(
        f"Expected 170 outer-test predictions, found {len(oof_df)}."
    )

if oof_df["filepath"].nunique() != 170:
    raise ValueError(
        "The pooled predictions contain duplicate image paths."
    )


def pooled_metrics(y_true, probabilities, predictions):

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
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
        "confusion_matrix": cm
    }


y_true = oof_df["label"].to_numpy(dtype=int)

probabilities = oof_df[
    "probability_melanoma"
].to_numpy(dtype=float)

fixed_predictions = (
    probabilities >= THRESHOLD_BASELINE
).astype(int)

calibrated_predictions = (
    probabilities
    >= oof_df["threshold_youden_j"].to_numpy(dtype=float)
).astype(int)


fixed_pooled = pooled_metrics(
    y_true,
    probabilities,
    fixed_predictions
)

calibrated_pooled = pooled_metrics(
    y_true,
    probabilities,
    calibrated_predictions
)


for name, result in [
    ("Fixed threshold 0.50", fixed_pooled),
    ("Validation-selected thresholds", calibrated_pooled)
]:

    print("\n")
    print("=" * 75)
    print(name)
    print("=" * 75)

    for metric in metric_names:
        print(
            f"{metric:12s}: {result[metric]:.4f}"
        )

    print("\nConfusion matrix:")
    print(result["confusion_matrix"])


oof_df["prediction_threshold_050"] = fixed_predictions
oof_df["prediction_validation_threshold"] = calibrated_predictions

oof_df.to_csv(
    os.path.join(
        CALIBRATION_ROOT,
        "pooled_oof_threshold_predictions.csv"
    ),
    index=False
)

pooled_results_df = pd.DataFrame([
    {
        "method": "Fixed threshold 0.50",
        **{
            k: v for k, v in fixed_pooled.items()
            if k != "confusion_matrix"
        }
    },
    {
        "method": "Validation-selected thresholds",
        **{
            k: v for k, v in calibrated_pooled.items()
            if k != "confusion_matrix"
        }
    }
])

pooled_results_df.to_csv(
    os.path.join(
        CALIBRATION_ROOT,
        "pooled_threshold_results.csv"
    ),
    index=False
)

print("\nResults saved to:")
print(CALIBRATION_ROOT)