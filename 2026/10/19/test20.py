# ============================================================
# LIGHTER AUGMENTATION EXPERIMENT — ONE OUTER FOLD PER RUN
# EfficientNet-B3 + Channel Attention, unweighted BCE
# ============================================================

from google.colab import drive
drive.mount("/content/drive")

import os
import gc
import json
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
    average_precision_score
)

# ============================================================
# 1. SETTINGS
# ============================================================

SEED = 42

DATASET_PATH = "/content/drive/MyDrive/UMCG"

BASE_ROOT = os.path.join(
    DATASET_PATH,
    "NestedCV_CAM_FineTuneSelection"
)

SPLIT_ROOT = os.path.join(BASE_ROOT, "splits")
SEARCH_CSV = os.path.join(
    BASE_ROOT, "inner_search_progress.csv"
)

# NEW experiment folder; preserves the existing baseline.
AUG_ROOT = os.path.join(
    DATASET_PATH,
    "CAM_LighterAugmentation_Nested"
)

os.makedirs(AUG_ROOT, exist_ok=True)

# Change to 1, 2, 3, 4, then 5 for each separate run.
OUTER_FOLD_TO_RUN = 1

IMAGE_SIZE = 188
BATCH_SIZE = 8
LEARNING_RATE = 0.0001
INNER_FOLDS = 3
TEST_THRESHOLD = 0.50

POLICIES = ["original", "lighter"]

CONFIG = {
    "seed": SEED,
    "image_size": IMAGE_SIZE,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "inner_folds": INNER_FOLDS,
    "test_threshold": TEST_THRESHOLD,
    "policies": POLICIES,
    "original_augmentation": {
        "rotation_range": 10,
        "width_shift_range": 0.20,
        "height_shift_range": 0.20,
        "shear_range": 0.20,
        "zoom_range": 0.20,
        "horizontal_flip": True
    },
    "lighter_augmentation": {
        "rotation_range": 10,
        "width_shift_range": 0.10,
        "height_shift_range": 0.10,
        "shear_range": 0.05,
        "zoom_range": 0.10,
        "horizontal_flip": True
    }
}

CONFIG_PATH = os.path.join(
    AUG_ROOT, "experiment_config.json"
)

if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r") as f:
        saved_config = json.load(f)

    if saved_config != CONFIG:
        raise ValueError(
            "Experiment settings differ from those already saved. "
            "Use a new output directory rather than mixing runs."
        )
else:
    with open(CONFIG_PATH, "w") as f:
        json.dump(CONFIG, f, indent=2)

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
# 2. LOAD SPLITS AND PREVIOUSLY SELECTED FINE-TUNING DEPTH
# ============================================================

if not os.path.exists(SEARCH_CSV):
    raise FileNotFoundError(SEARCH_CSV)

search_df = pd.read_csv(SEARCH_CSV)

fold_dir = os.path.join(
    SPLIT_ROOT,
    f"outer_fold_{OUTER_FOLD_TO_RUN}"
)

outer_train_df = pd.read_csv(
    os.path.join(fold_dir, "outer_train.csv")
)

outer_test_df = pd.read_csv(
    os.path.join(fold_dir, "outer_test.csv")
)

outer_train_df["label"] = outer_train_df["label"].astype(int)
outer_test_df["label"] = outer_test_df["label"].astype(int)

fold_search = search_df[
    search_df["outer_fold"].astype(int) == OUTER_FOLD_TO_RUN
].copy()

fold_search = fold_search.drop_duplicates(
    subset=["outer_fold", "inner_fold", "fine_tune_layers"],
    keep="last"
)

candidate_summary = (
    fold_search.groupby("fine_tune_layers", as_index=False)
    .agg(
        mean_val_auc=("best_val_roc_auc", "mean"),
        completed_inner_folds=("inner_fold", "nunique")
    )
)

candidate_summary = candidate_summary[
    candidate_summary["completed_inner_folds"] == INNER_FOLDS
]

if candidate_summary.empty:
    raise ValueError(
        "No fine-tuning candidate has all three inner-fold results."
    )

selected_depth = int(
    candidate_summary.sort_values(
        "mean_val_auc", ascending=False
    ).iloc[0]["fine_tune_layers"]
)

# Reuse the best epoch recorded for this depth in each inner fold.
selected_search = fold_search[
    fold_search["fine_tune_layers"].astype(int) == selected_depth
].copy()

selected_search = selected_search.sort_values("inner_fold")

if selected_search["inner_fold"].nunique() != INNER_FOLDS:
    raise ValueError(
        "Missing per-inner-fold epoch records for the selected depth."
    )

epoch_by_inner_fold = {
    int(row["inner_fold"]): max(1, int(row["best_epoch"]))
    for _, row in selected_search.iterrows()
}

selected_epochs = max(
    1,
    int(round(np.median(list(epoch_by_inner_fold.values()))))
)

print("=" * 70)
print(f"LIGHTER AUGMENTATION — OUTER FOLD {OUTER_FOLD_TO_RUN}")
print("=" * 70)
print("Outer training images:", len(outer_train_df))
print("Outer test images:", len(outer_test_df))
print("Fine-tuning depth selected previously:", selected_depth)
print("Inner-fold epochs:", epoch_by_inner_fold)
print("Final refit epochs:", selected_epochs)


# ============================================================
# 3. AUGMENTATION POLICIES
# ============================================================

AUGMENTATION_SETTINGS = {
    "original": {
        "rotation_range": 10,
        "width_shift_range": 0.20,
        "height_shift_range": 0.20,
        "shear_range": 0.20,
        "zoom_range": 0.20,
        "horizontal_flip": True
    },
    "lighter": {
        "rotation_range": 10,
        "width_shift_range": 0.10,
        "height_shift_range": 0.10,
        "shear_range": 0.05,
        "zoom_range": 0.10,
        "horizontal_flip": True
    }
}


def make_generator(dataframe, policy, training, seed):

    if training:
        datagen = ImageDataGenerator(
            **AUGMENTATION_SETTINGS[policy]
        )
    else:
        # Never augment validation or test images.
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
# 4. EFFICIENTNET-B3 + CAM MODEL
# ============================================================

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
        inputs=inputs,
        outputs=outputs,
        name="EfficientNetB3_CAM_Augmentation"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    trainable_parameters = sum(
        int(np.prod(weight.shape))
        for layer in backbone.layers
        for weight in layer.trainable_weights
    )

    if trainable_parameters == 0:
        raise RuntimeError(
            "No trainable EfficientNet parameters found."
        )

    return model


# ============================================================
# 5. RESUMABLE INNER-FOLD COMPARISON
# ============================================================

calibration_dir = os.path.join(
    AUG_ROOT,
    f"outer_fold_{OUTER_FOLD_TO_RUN}"
)

prediction_dir = os.path.join(
    calibration_dir,
    "inner_validation_predictions"
)

model_dir = os.path.join(
    AUG_ROOT,
    "models",
    f"outer_fold_{OUTER_FOLD_TO_RUN}"
)

os.makedirs(prediction_dir, exist_ok=True)
os.makedirs(model_dir, exist_ok=True)

outer_cv = StratifiedKFold(
    n_splits=INNER_FOLDS,
    shuffle=True,
    random_state=SEED + OUTER_FOLD_TO_RUN
)

for inner_fold, (train_idx, val_idx) in enumerate(
    outer_cv.split(
        outer_train_df["filepath"],
        outer_train_df["label"]
    ),
    start=1
):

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

    epochs_this_inner_fold = epoch_by_inner_fold[inner_fold]

    for policy in POLICIES:

        pred_path = os.path.join(
            prediction_dir,
            f"{policy}_inner_fold_{inner_fold}.csv"
        )

        # Skip completed predictions if they match the current split.
        if os.path.exists(pred_path):
            cached = pd.read_csv(pred_path)

            if set(cached["filepath"]) == set(
                inner_val_df["filepath"]
            ):
                print(
                    f"Already saved: {policy}, inner fold "
                    f"{inner_fold}. Skipping."
                )
                continue

            os.remove(pred_path)

        trial_seed = (
            SEED
            + OUTER_FOLD_TO_RUN * 1000
            + inner_fold * 100
        )

        set_seed(trial_seed)
        tf.keras.backend.clear_session()
        gc.collect()

        print("\n" + "-" * 65)
        print(
            f"Outer fold {OUTER_FOLD_TO_RUN}, "
            f"inner fold {inner_fold}, policy {policy}"
        )

        print("Depth:", selected_depth)
        print("Epochs:", epochs_this_inner_fold)

        train_gen = make_generator(
            inner_train_df,
            policy=policy,
            training=True,
            seed=trial_seed
        )

        val_gen = make_generator(
            inner_val_df,
            policy=policy,
            training=False,
            seed=trial_seed
        )

        model = create_model(selected_depth)

        # Same epoch count for both policies in this inner fold.
        # Unweighted BCE remains unchanged.
        model.fit(
            train_gen,
            epochs=epochs_this_inner_fold,
            verbose=2
        )

        val_gen.reset()

        probabilities = model.predict(
            val_gen,
            verbose=0
        ).ravel()

        record_df = inner_val_df[
            ["filepath", "label"]
        ].copy()

        record_df["probability_melanoma"] = probabilities
        record_df["policy"] = policy
        record_df["inner_fold"] = inner_fold
        record_df["fine_tune_layers"] = selected_depth
        record_df["epochs"] = epochs_this_inner_fold

        record_df.to_csv(
            pred_path,
            index=False
        )

        fold_auc = roc_auc_score(
            inner_val_df["label"].to_numpy(dtype=int),
            probabilities
        )

        print("Inner validation ROC-AUC:", round(fold_auc, 4))
        print("Saved:", pred_path)

        del model, train_gen, val_gen
        tf.keras.backend.clear_session()
        gc.collect()


# ============================================================
# 6. SELECT AUGMENTATION USING INNER VALIDATION ONLY
# ============================================================

inner_records = []

for policy in POLICIES:
    for inner_fold in range(1, INNER_FOLDS + 1):

        pred_path = os.path.join(
            prediction_dir,
            f"{policy}_inner_fold_{inner_fold}.csv"
        )

        if not os.path.exists(pred_path):
            raise FileNotFoundError(pred_path)

        data = pd.read_csv(pred_path)

        y_true = data["label"].to_numpy(dtype=int)
        probs = data["probability_melanoma"].to_numpy(dtype=float)

        inner_records.append({
            "outer_fold": OUTER_FOLD_TO_RUN,
            "inner_fold": inner_fold,
            "policy": policy,
            "roc_auc": roc_auc_score(y_true, probs)
        })

inner_scores_df = pd.DataFrame(inner_records)

inner_scores_df.to_csv(
    os.path.join(
        calibration_dir,
        "augmentation_inner_validation_scores.csv"
    ),
    index=False
)

policy_summary = (
    inner_scores_df
    .groupby("policy", as_index=False)
    .agg(
        mean_validation_roc_auc=("roc_auc", "mean"),
        sd_validation_roc_auc=("roc_auc", "std")
    )
    .sort_values(
        ["mean_validation_roc_auc"],
        ascending=False
    )
    .reset_index(drop=True)
)

policy_summary.to_csv(
    os.path.join(
        calibration_dir,
        "augmentation_policy_summary.csv"
    ),
    index=False
)

print("\n" + "=" * 70)
print("INNER VALIDATION AUGMENTATION COMPARISON")
print("=" * 70)

print(policy_summary.to_string(index=False))

selected_policy = policy_summary.iloc[0]["policy"]

print("\nSelected augmentation policy:", selected_policy)


# ============================================================
# 7. FINAL REFIT ON OUTER TRAINING SET
# ============================================================

test_predictions_path = os.path.join(
    model_dir,
    "outer_test_predictions.csv"
)

fold_result_path = os.path.join(
    model_dir,
    "fold_result.csv"
)

# If already finished, don't repeat the final model training.
if os.path.exists(test_predictions_path) and os.path.exists(
    fold_result_path
):

    print("\nThis outer fold is already complete.")

else:

    final_seed = SEED + 10000 + OUTER_FOLD_TO_RUN
    set_seed(final_seed)

    tf.keras.backend.clear_session()
    gc.collect()

    full_train_gen = make_generator(
        outer_train_df,
        policy=selected_policy,
        training=True,
        seed=final_seed
    )

    final_model = create_model(selected_depth)

    print("\nFinal refit:")
    print("Selected policy:", selected_policy)
    print("Fine-tuning depth:", selected_depth)
    print("Epochs:", selected_epochs)

    final_model.fit(
        full_train_gen,
        epochs=selected_epochs,
        verbose=2
    )

    final_model_path = os.path.join(
        model_dir,
        "selected_model.keras"
    )

    final_model.save(final_model_path)

    # --------------------------------------------------------
    # Evaluate the outer test fold once at threshold 0.50.
    # --------------------------------------------------------

    test_gen = make_generator(
        outer_test_df,
        policy=selected_policy,
        training=False,
        seed=final_seed
    )

    test_gen.reset()

    probabilities = final_model.predict(
        test_gen,
        verbose=0
    ).ravel()

    y_true = outer_test_df[
        "label"
    ].to_numpy(dtype=int)

    predictions = (
        probabilities >= TEST_THRESHOLD
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    result = {
        "outer_fold": OUTER_FOLD_TO_RUN,
        "selected_augmentation": selected_policy,
        "selected_fine_tune_layers": selected_depth,
        "selected_refit_epochs": selected_epochs,
        "threshold": TEST_THRESHOLD,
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

    prediction_df = outer_test_df.copy()
    prediction_df["probability_melanoma"] = probabilities
    prediction_df["prediction"] = predictions
    prediction_df["correct"] = (
        prediction_df["label"] == predictions
    )

    prediction_df.to_csv(
        test_predictions_path,
        index=False
    )

    pd.DataFrame([result]).to_csv(
        fold_result_path,
        index=False
    )

    print("\n" + "=" * 70)
    print(f"OUTER FOLD {OUTER_FOLD_TO_RUN} RESULTS")
    print("=" * 70)

    for k, v in result.items():
        if isinstance(v, (float, np.floating)):
            print(f"{k:30s}: {v:.4f}")
        else:
            print(f"{k:30s}: {v}")

    print("\nConfusion matrix:")
    print(cm)

    del final_model, full_train_gen, test_gen
    tf.keras.backend.clear_session()
    gc.collect()

print("\nFold finished. Results saved under:")
print(calibration_dir)


# After change only this "OUTER_FOLD_TO_RUN = 1" to "OUTER_FOLD_TO_RUN = 2,3,4,5" and run the code again.

# finally run this

# ============================================================
# LIGHTER AUGMENTATION: FINAL SUMMARY
# Compare original augmentation, lighter augmentation, and
# the existing nested-CV unweighted baseline.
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
    DATASET_PATH,
    "NestedCV_CAM_FineTuneSelection"
)

AUG_ROOT = os.path.join(
    DATASET_PATH,
    "CAM_LighterAugmentation_Nested"
)

BASE_MODEL_ROOT = os.path.join(
    BASE_ROOT, "models"
)

AUG_MODEL_ROOT = os.path.join(
    AUG_ROOT, "models"
)

THRESHOLD = 0.50

def metrics_at_threshold(y_true, probabilities):

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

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
            tn / (tn + fp) if tn + fp else 0.0
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),
        "pr_auc": average_precision_score(
            y_true, probabilities
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predictions": predictions,
        "confusion_matrix": cm
    }


baseline_frames = []
augmentation_frames = []
selected_policies = []
fold_rows = []

for fold in range(1, 6):

    baseline_path = os.path.join(
        BASE_MODEL_ROOT,
        f"outer_fold_{fold}",
        "outer_test_predictions.csv"
    )

    augmentation_path = os.path.join(
        AUG_MODEL_ROOT,
        f"outer_fold_{fold}",
        "outer_test_predictions.csv"
    )

    selection_path = os.path.join(
        AUG_ROOT,
        f"outer_fold_{fold}",
        "augmentation_policy_summary.csv"
    )

    for path in [
        baseline_path,
        augmentation_path,
        selection_path
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Fold {fold} is incomplete:\n{path}"
            )

    baseline = pd.read_csv(baseline_path)
    augmented = pd.read_csv(augmentation_path)
    selection = pd.read_csv(selection_path)

    if set(baseline["filepath"]) != set(
        augmented["filepath"]
    ):
        raise ValueError(
            f"Outer test image sets differ in fold {fold}."
        )

    baseline = baseline.sort_values(
        "filepath"
    ).reset_index(drop=True)

    augmented = augmented.sort_values(
        "filepath"
    ).reset_index(drop=True)

    if not np.array_equal(
        baseline["label"].to_numpy(dtype=int),
        augmented["label"].to_numpy(dtype=int)
    ):
        raise ValueError(
            f"Labels differ in fold {fold}."
        )

    policy_dir = os.path.join(
        AUG_ROOT, f"outer_fold_{fold}"
    )

    policy_scores = pd.read_csv(
        os.path.join(
            policy_dir,
            "augmentation_inner_validation_scores.csv"
        )
    )

    policy_summary = (
        policy_scores
        .groupby("policy")["roc_auc"]
        .mean()
    )

    selected_policy = policy_summary.idxmax()

    selected_policies.append({
        "outer_fold": fold,
        "selected_augmentation": selected_policy,
        "original_mean_validation_auc": float(
            policy_summary["original"]
        ),
        "lighter_mean_validation_auc": float(
            policy_summary["lighter"]
        )
    })

    for method, df in [
        ("Original augmentation baseline", baseline),
        ("Inner-selected augmentation", augmented)
    ]:

        result = metrics_at_threshold(
            df["label"].to_numpy(dtype=int),
            df["probability_melanoma"].to_numpy(dtype=float)
        )

        fold_rows.append({
            "fold": fold,
            "method": method,
            **{
                k: v for k, v in result.items()
                if k not in ["predictions", "confusion_matrix"]
            }
        })

    baseline["outer_fold"] = fold
    augmented["outer_fold"] = fold

    baseline_frames.append(baseline)
    augmentation_frames.append(augmented)


# ============================================================
# SHOW THE SELECTED AUGMENTATION PER FOLD
# ============================================================

selected_df = pd.DataFrame(selected_policies)

print("=" * 70)
print("AUGMENTATION SELECTED BY INNER VALIDATION")
print("=" * 70)

print(
    selected_df.to_string(index=False)
)

selected_df.to_csv(
    os.path.join(
        AUG_ROOT,
        "selected_augmentation_per_fold.csv"
    ),
    index=False
)


# ============================================================
# PER-FOLD METRICS AND MEAN ± SD
# ============================================================

fold_df = pd.DataFrame(fold_rows)

fold_df.to_csv(
    os.path.join(
        AUG_ROOT,
        "augmentation_vs_baseline_fold_results.csv"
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

print("\n")
print("=" * 70)
print("PER-FOLD RESULTS")
print("=" * 70)

print(
    fold_df.to_string(index=False)
)

summary_rows = []

print("\n")
print("=" * 70)
print("MEAN ± SD")
print("=" * 70)

for method in fold_df["method"].unique():

    sub = fold_df[
        fold_df["method"] == method
    ]

    print("\n" + method)

    for metric in metric_names:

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
        AUG_ROOT,
        "augmentation_vs_baseline_mean_sd.csv"
    ),
    index=False
)


# ============================================================
# POOLED OOF COMPARISON
# ============================================================

for method, frames in [
    ("Original augmentation baseline", baseline_frames),
    ("Inner-selected augmentation", augmentation_frames)
]:

    oof = pd.concat(
        frames,
        ignore_index=True
    )

    if (
        len(oof) != 170
        or oof["filepath"].nunique() != 170
    ):
        raise ValueError(
            f"{method}: expected 170 unique outer-test images."
        )

    result = metrics_at_threshold(
        oof["label"].to_numpy(dtype=int),
        oof["probability_melanoma"].to_numpy(dtype=float)
    )

    print("\n")
    print("=" * 70)
    print(method, "- POOLED OOF")
    print("=" * 70)

    for metric in metric_names:
        print(
            f"{metric:12s}: {result[metric]:.4f}"
        )

    print("\nConfusion matrix:")
    print(result["confusion_matrix"])

    oof["prediction_at_050"] = result["predictions"]

    oof.to_csv(
        os.path.join(
            AUG_ROOT,
            "pooled_oof_" +
            method.lower().replace(" ", "_") +
            ".csv"
        ),
        index=False
    )

print("\nResults saved to:")
print(AUG_ROOT)