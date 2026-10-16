# ============================================================
# RAM-SAFER, RESUMABLE NESTED CROSS-VALIDATION
# UMCG: EfficientNet-B3 + Channel Attention Module
#
# Outer folds: 5
# Inner folds: 3
# Fine-tuning candidates: 100, 150, 200 layers
# Selection: mean best inner validation ROC-AUC
# Test threshold: 0.50
#
# Progress is saved to Google Drive after every trial.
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
# 1. CONFIGURATION
# ============================================================

SEED = 42

DATASET_PATH = "/content/drive/MyDrive/UMCG"

RESULTS_PATH = os.path.join(
    DATASET_PATH,
    "NestedCV_CAM_FineTuneSelection"
)

SPLIT_PATH = os.path.join(RESULTS_PATH, "splits")
MODEL_PATH = os.path.join(RESULTS_PATH, "models")

os.makedirs(SPLIT_PATH, exist_ok=True)
os.makedirs(MODEL_PATH, exist_ok=True)

IMAGE_SIZE = 188

# Reduced for Colab memory usage
BATCH_SIZE = 8

MAX_EPOCHS = 100
LEARNING_RATE = 0.0001
EARLY_STOPPING_PATIENCE = 12

OUTER_FOLDS = 5
INNER_FOLDS = 3
FINE_TUNE_CANDIDATES = [100, 150, 200]
TEST_THRESHOLD = 0.50

MASTER_CSV = os.path.join(
    SPLIT_PATH, "master_dataset.csv"
)

SEARCH_CSV = os.path.join(
    RESULTS_PATH, "inner_search_progress.csv"
)

OUTER_PROGRESS_CSV = os.path.join(
    RESULTS_PATH, "outer_fold_results_partial.csv"
)

CONFIG_JSON = os.path.join(
    RESULTS_PATH, "ram_safe_config.json"
)

VALID_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
)

CURRENT_CONFIG = {
    "batch_size": BATCH_SIZE,
    "image_size": IMAGE_SIZE,
    "max_epochs": MAX_EPOCHS,
    "learning_rate": LEARNING_RATE,
    "outer_folds": OUTER_FOLDS,
    "inner_folds": INNER_FOLDS,
    "fine_tune_candidates": FINE_TUNE_CANDIDATES,
    "seed": SEED
}

# Refuse to resume a progress file under different settings.
if os.path.exists(CONFIG_JSON):
    with open(CONFIG_JSON, "r") as f:
        old_config = json.load(f)

    if old_config != CURRENT_CONFIG:
        raise ValueError(
            "The saved experiment settings differ from this run. "
            "Use a new RESULTS_PATH rather than mixing results."
        )
else:
    if os.path.exists(SEARCH_CSV):
        raise ValueError(
            "Search progress exists without its configuration file. "
            "Check the saved settings before resuming."
        )

    with open(CONFIG_JSON, "w") as f:
        json.dump(CURRENT_CONFIG, f, indent=2)


# Configure GPU memory growth if a GPU is available.
gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__)
print("GPU devices:", gpus)

for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


# ============================================================
# 3. LOAD OR CREATE MASTER DATASET
# ============================================================

if os.path.exists(MASTER_CSV):

    master_df = pd.read_csv(MASTER_CSV)

else:

    def get_image_files(folder):
        files = []

        for filename in sorted(os.listdir(folder)):
            filepath = os.path.join(folder, filename)

            if (
                os.path.isfile(filepath)
                and filename.lower().endswith(VALID_EXTENSIONS)
            ):
                files.append(filepath)

        return files

    melanoma_dir = os.path.join(
        DATASET_PATH, "melanoma"
    )

    non_melanoma_dir = os.path.join(
        DATASET_PATH, "non_melanoma"
    )

    if not os.path.isdir(melanoma_dir):
        raise FileNotFoundError(melanoma_dir)

    if not os.path.isdir(non_melanoma_dir):
        raise FileNotFoundError(non_melanoma_dir)

    records = []

    for path in get_image_files(non_melanoma_dir):
        records.append({
            "filepath": path,
            "label": 0,
            "class_name": "non_melanoma"
        })

    for path in get_image_files(melanoma_dir):
        records.append({
            "filepath": path,
            "label": 1,
            "class_name": "melanoma"
        })

    master_df = pd.DataFrame(records)

    master_df = master_df.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    master_df.to_csv(MASTER_CSV, index=False)


master_df["label"] = master_df["label"].astype(int)

print("\nDataset size:", len(master_df))
print(master_df["class_name"].value_counts())

if len(master_df) != 170:
    print("WARNING: Expected 170 images; verify the dataset.")


# ============================================================
# 4. ENSURE OUTER SPLITS EXIST
# ============================================================

outer_cv = StratifiedKFold(
    n_splits=OUTER_FOLDS,
    shuffle=True,
    random_state=SEED
)

all_split_files_exist = all(
    os.path.exists(
        os.path.join(
            SPLIT_PATH,
            f"outer_fold_{fold}",
            "outer_train.csv"
        )
    )
    and os.path.exists(
        os.path.join(
            SPLIT_PATH,
            f"outer_fold_{fold}",
            "outer_test.csv"
        )
    )
    for fold in range(1, OUTER_FOLDS + 1)
)

if not all_split_files_exist:

    for fold, (train_idx, test_idx) in enumerate(
        outer_cv.split(
            master_df["filepath"],
            master_df["label"]
        ),
        start=1
    ):

        fold_split_dir = os.path.join(
            SPLIT_PATH,
            f"outer_fold_{fold}"
        )

        os.makedirs(
            fold_split_dir,
            exist_ok=True
        )

        master_df.iloc[train_idx].reset_index(
            drop=True
        ).to_csv(
            os.path.join(
                fold_split_dir, "outer_train.csv"
            ),
            index=False
        )

        master_df.iloc[test_idx].reset_index(
            drop=True
        ).to_csv(
            os.path.join(
                fold_split_dir, "outer_test.csv"
            ),
            index=False
        )

print("\nOuter splits ready.")


# ============================================================
# 5. MODEL: EFFICIENTNET-B3 + CHANNEL ATTENTION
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

    # Freeze all layers first.
    base_model.trainable = True

    for layer in base_model.layers:
        layer.trainable = False

    # Unfreeze selected final layers, except BatchNorm.
    for layer in base_model.layers[-fine_tune_layers:]:

        if not isinstance(
            layer,
            layers.BatchNormalization
        ):
            layer.trainable = True

    x = base_model.output

    channels = int(x.shape[-1])
    reduction_ratio = 24
    reduced_channels = channels // reduction_ratio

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

    backbone_trainable_params = sum(
        int(np.prod(weight.shape))
        for layer in base_model.layers
        for weight in layer.trainable_weights
    )

    if backbone_trainable_params == 0:
        raise RuntimeError(
            "The EfficientNet backbone has no trainable parameters."
        )

    return model


# ============================================================
# 6. DATA GENERATORS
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
# 7. VALIDATION ROC-AUC CALLBACK
# ============================================================

class ExactValidationAUC(tf.keras.callbacks.Callback):

    def __init__(self, validation_generator, true_labels):
        super().__init__()
        self.validation_generator = validation_generator
        self.true_labels = np.asarray(true_labels, dtype=int)
        self.scores = []

    def on_epoch_end(self, epoch, logs=None):

        self.validation_generator.reset()

        probabilities = self.model.predict(
            self.validation_generator,
            verbose=0
        ).ravel()

        self.validation_generator.reset()

        score = roc_auc_score(
            self.true_labels,
            probabilities
        )

        self.scores.append(float(score))


# ============================================================
# 8. SAVE PROGRESS ATOMICALLY
# ============================================================

SEARCH_COLUMNS = [
    "outer_fold",
    "inner_fold",
    "fine_tune_layers",
    "best_epoch",
    "best_val_roc_auc",
    "val_accuracy_at_best_auc",
    "epochs_run"
]

if os.path.exists(SEARCH_CSV):
    search_df = pd.read_csv(SEARCH_CSV)
else:
    search_df = pd.DataFrame(columns=SEARCH_COLUMNS)


def save_search_progress(record):

    global search_df

    new_row = pd.DataFrame([record])

    search_df = pd.concat(
        [search_df, new_row],
        ignore_index=True
    )

    # Ensure a trial appears only once.
    search_df = search_df.drop_duplicates(
        subset=[
            "outer_fold",
            "inner_fold",
            "fine_tune_layers"
        ],
        keep="last"
    )

    temp_path = SEARCH_CSV + ".tmp"

    search_df.to_csv(
        temp_path,
        index=False
    )

    os.replace(
        temp_path,
        SEARCH_CSV
    )


def trial_is_complete(outer_fold, inner_fold, depth):

    if search_df.empty:
        return False

    return bool(
        (
            (search_df["outer_fold"].astype(int) == outer_fold)
            & (search_df["inner_fold"].astype(int) == inner_fold)
            & (search_df["fine_tune_layers"].astype(int) == depth)
        ).any()
    )


# ============================================================
# 9. METRICS
# ============================================================

def calculate_metrics(y_true, probabilities):

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    predictions = (
        probabilities >= TEST_THRESHOLD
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
            tn / (tn + fp) if (tn + fp) > 0 else 0.0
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


# ============================================================
# 10. LOAD COMPLETED OUTER FOLDS IF RESUMING
# ============================================================

if os.path.exists(OUTER_PROGRESS_CSV):

    old_results_df = pd.read_csv(
        OUTER_PROGRESS_CSV
    )

    outer_results = []

    for record in old_results_df.to_dict("records"):

        fold = int(record["outer_fold"])

        prediction_path = os.path.join(
            MODEL_PATH,
            f"outer_fold_{fold}",
            "outer_test_predictions.csv"
        )

        if os.path.exists(prediction_path):
            outer_results.append(record)

else:
    outer_results = []


completed_outer_folds = {
    int(record["outer_fold"])
    for record in outer_results
}

print("\nCompleted outer folds:", sorted(completed_outer_folds))
print("Completed inner trials:", len(search_df))


# ============================================================
# 11. RUN OR RESUME NESTED CROSS-VALIDATION
# ============================================================

for outer_fold in range(1, OUTER_FOLDS + 1):
    print("\n\n")
    print("=" * 70)
    print(f"OUTER FOLD {outer_fold} / {OUTER_FOLDS}")
    print("=" * 70)

    if outer_fold in completed_outer_folds:
        print(
            f"Outer fold {outer_fold} already saved. Skipping."
        )
        continue

    fold_split_dir = os.path.join(
        SPLIT_PATH,
        f"outer_fold_{outer_fold}"
    )

    outer_train_df = pd.read_csv(
        os.path.join(
            fold_split_dir,
            "outer_train.csv"
        )
    )

    outer_test_df = pd.read_csv(
        os.path.join(
            fold_split_dir,
            "outer_test.csv"
        )
    )

    outer_train_df["label"] = (
        outer_train_df["label"].astype(int)
    )

    outer_test_df["label"] = (
        outer_test_df["label"].astype(int)
    )

    # --------------------------------------------------------
    # Inner-fold model search
    # --------------------------------------------------------

    inner_cv = StratifiedKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=SEED + outer_fold
    )

    for inner_fold, (
        inner_train_idx,
        inner_val_idx
    ) in enumerate(
        inner_cv.split(
            outer_train_df["filepath"],
            outer_train_df["label"]
        ),
        start=1
    ):

        inner_train_df = (
            outer_train_df.iloc[inner_train_idx]
            .copy()
            .reset_index(drop=True)
        )

        inner_val_df = (
            outer_train_df.iloc[inner_val_idx]
            .copy()
            .reset_index(drop=True)
        )

        inner_seed = (
            SEED + outer_fold * 100 + inner_fold
        )

        print("\n")
        print("-" * 70)
        print(
            f"Outer fold {outer_fold} / "
            f"Inner fold {inner_fold}"
        )

        for depth in FINE_TUNE_CANDIDATES:

            if trial_is_complete(
                outer_fold,
                inner_fold,
                depth
            ):
                print(
                    f"Already saved: depth {depth}. Skipping."
                )
                continue

            print(
                f"\nTraining candidate: {depth} fine-tuned layers"
            )

            trial_seed = inner_seed * 10 + depth

            set_seed(trial_seed)

            # Dispose of any stale Keras state BEFORE creating a model.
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

            model = create_model(depth)

            auc_callback = ExactValidationAUC(
                val_gen,
                inner_val_df["label"].to_numpy(dtype=int)
            )

            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=EARLY_STOPPING_PATIENCE,
                min_delta=0.001,
                restore_best_weights=False,
                verbose=0
            )

            history = model.fit(
                train_gen,
                validation_data=val_gen,
                epochs=MAX_EPOCHS,
                callbacks=[
                    auc_callback,
                    early_stopping
                ],
                verbose=0
            )

            auc_scores = np.asarray(
                auc_callback.scores,
                dtype=float
            )

            val_accuracies = np.asarray(
                history.history["val_accuracy"],
                dtype=float
            )

            if len(auc_scores) == 0:
                raise RuntimeError(
                    "No validation ROC-AUC scores were recorded."
                )

            usable_epochs = min(
                len(auc_scores),
                len(val_accuracies)
            )

            auc_scores = auc_scores[:usable_epochs]
            val_accuracies = val_accuracies[:usable_epochs]

            best_index = int(
                np.argmax(auc_scores)
            )

            record = {
                "outer_fold": outer_fold,
                "inner_fold": inner_fold,
                "fine_tune_layers": depth,
                "best_epoch": best_index + 1,
                "best_val_roc_auc": float(
                    auc_scores[best_index]
                ),
                "val_accuracy_at_best_auc": float(
                    val_accuracies[best_index]
                ),
                "epochs_run": usable_epochs
            }

            # Save immediately after EVERY completed trial.
            save_search_progress(record)

            print(
                f"Best validation ROC-AUC: "
                f"{record['best_val_roc_auc']:.4f}"
            )

            print(
                f"Best epoch: {record['best_epoch']}"
            )

            print(
                "Progress saved to Drive."
            )

            # CRITICAL: delete callbacks too because callbacks
            # hold references to their model.
            del model
            del history
            del auc_callback
            del early_stopping
            del train_gen
            del val_gen

            tf.keras.backend.clear_session()
            gc.collect()


    # --------------------------------------------------------
    # Select fine-tuning depth using inner-validation scores
    # --------------------------------------------------------

    fold_search_df = search_df[
        search_df["outer_fold"].astype(int) == outer_fold
    ].copy()

    candidate_summary = (
        fold_search_df
        .groupby("fine_tune_layers", as_index=False)
        .agg(
            mean_best_val_roc_auc=(
                "best_val_roc_auc", "mean"
            ),
            median_best_epoch=(
                "best_epoch", "median"
            ),
            trial_count=(
                "best_epoch", "count"
            )
        )
    )

    # Every candidate must have one completed score
    # from each inner fold.
    if not all(
        (
            candidate_summary["trial_count"]
            == INNER_FOLDS
        )
    ):
        raise RuntimeError(
            f"Some inner trials are missing for outer fold {outer_fold}. "
            "Rerun this cell to resume the missing trials."
        )

    candidate_summary = candidate_summary.sort_values(
        "mean_best_val_roc_auc",
        ascending=False
    ).reset_index(drop=True)

    candidate_summary.to_csv(
        os.path.join(
            fold_split_dir,
            "inner_candidate_summary.csv"
        ),
        index=False
    )

    print("\nCandidate summary:")
    print(
        candidate_summary.to_string(index=False)
    )

    selected_depth = int(
        candidate_summary.iloc[0]["fine_tune_layers"]
    )

    selected_epochs = max(
        1,
        int(round(
            candidate_summary.iloc[0]["median_best_epoch"]
        ))
    )

    print(
        f"\nSelected depth: {selected_depth}"
    )

    print(
        f"Selected refit epochs: {selected_epochs}"
    )


    # --------------------------------------------------------
    # Final refit on complete outer training set
    # --------------------------------------------------------

    tf.keras.backend.clear_session()
    gc.collect()

    final_seed = SEED + 10000 + outer_fold

    set_seed(final_seed)

    final_train_gen = make_generator(
        outer_train_df,
        training=True,
        seed=final_seed
    )

    final_model = create_model(
        selected_depth
    )

    print(
        f"\nFinal refit for outer fold {outer_fold}..."
    )

    final_model.fit(
        final_train_gen,
        epochs=selected_epochs,
        verbose=2
    )

    fold_model_dir = os.path.join(
        MODEL_PATH,
        f"outer_fold_{outer_fold}"
    )

    os.makedirs(
        fold_model_dir,
        exist_ok=True
    )

    final_model.save(
        os.path.join(
            fold_model_dir,
            "selected_model.keras"
        )
    )

    del final_train_gen
    gc.collect()


    # --------------------------------------------------------
    # Final evaluation on untouched outer test fold
    # --------------------------------------------------------

    test_gen = make_generator(
        outer_test_df,
        training=False,
        seed=final_seed
    )

    test_gen.reset()

    test_probabilities = final_model.predict(
        test_gen,
        verbose=0
    ).ravel()

    test_true = (
        outer_test_df["label"]
        .to_numpy(dtype=int)
    )

    result = calculate_metrics(
        test_true,
        test_probabilities
    )

    print("\n")
    print("=" * 70)
    print(f"OUTER FOLD {outer_fold} TEST RESULTS")
    print("=" * 70)

    print("Selected depth:", selected_depth)
    print("Refit epochs:", selected_epochs)

    for metric in [
        "accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
        "roc_auc",
        "pr_auc"
    ]:
        print(
            f"{metric:12s}: {result[metric]:.4f}"
        )

    print("\nConfusion matrix:")
    print(result["confusion_matrix"])


    # --------------------------------------------------------
    # Save outer test predictions
    # --------------------------------------------------------

    predictions_df = outer_test_df.copy()

    predictions_df["probability_melanoma"] = (
        test_probabilities
    )

    predictions_df["prediction"] = (
        result["predictions"]
    )

    predictions_df["correct"] = (
        predictions_df["label"]
        == predictions_df["prediction"]
    )

    predictions_df.to_csv(
        os.path.join(
            fold_model_dir,
            "outer_test_predictions.csv"
        ),
        index=False
    )


    # --------------------------------------------------------
    # Save fold result after the fold finishes
    # --------------------------------------------------------

    fold_result = {
        "outer_fold": outer_fold,
        "selected_fine_tune_layers": selected_depth,
        "selected_refit_epochs": selected_epochs,
        "mean_inner_val_roc_auc": float(
            candidate_summary.iloc[0][
                "mean_best_val_roc_auc"
            ]
        ),
        "threshold": TEST_THRESHOLD,
        "accuracy": result["accuracy"],
        "sensitivity": result["sensitivity"],
        "specificity": result["specificity"],
        "precision": result["precision"],
        "f1": result["f1"],
        "roc_auc": result["roc_auc"],
        "pr_auc": result["pr_auc"],
        "tn": result["tn"],
        "fp": result["fp"],
        "fn": result["fn"],
        "tp": result["tp"]
    }

    outer_results = [
        row for row in outer_results
        if int(row["outer_fold"]) != outer_fold
    ]

    outer_results.append(
        fold_result
    )

    outer_results_df = (
        pd.DataFrame(outer_results)
        .sort_values("outer_fold")
        .reset_index(drop=True)
    )

    outer_results_df.to_csv(
        OUTER_PROGRESS_CSV,
        index=False
    )

    print(
        "\nOuter fold saved. "
        "If the runtime disconnects later, this fold will be skipped."
    )

    del final_model
    del test_gen

    tf.keras.backend.clear_session()
    gc.collect()


# ============================================================
# 12. FINAL SUMMARY FROM SAVED OUTER FOLD RESULTS
# ============================================================

if not os.path.exists(OUTER_PROGRESS_CSV):
    raise RuntimeError(
        "No completed outer-fold results were saved yet."
    )

results_df = pd.read_csv(
    OUTER_PROGRESS_CSV
).sort_values("outer_fold").reset_index(drop=True)

if results_df["outer_fold"].nunique() != OUTER_FOLDS:
    print(
        "\nNot all outer folds are complete. "
        "Run this same cell again to resume missing trials/folds."
    )
else:

    results_df.to_csv(
        os.path.join(
            RESULTS_PATH,
            "outer_fold_results.csv"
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
    print("ALL OUTER FOLD RESULTS")
    print("=" * 70)

    print(
        results_df.to_string(index=False)
    )

    summary = []

    print("\n")
    print("=" * 70)
    print("NESTED-CV OUTER TEST: MEAN ± SD")
    print("=" * 70)

    for metric in metric_names:
        values = results_df[metric].to_numpy(dtype=float)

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

        summary.append({
            "metric": metric,
            "mean": mean_value,
            "sd": sd_value,
            "formatted": (
                f"{mean_value:.4f} ± {sd_value:.4f}"
            )
        })

    pd.DataFrame(summary).to_csv(
        os.path.join(
            RESULTS_PATH,
            "outer_mean_sd_results.csv"
        ),
        index=False
    )


    # --------------------------------------------------------
    # Pooled OOF predictions from all five saved test folds
    # --------------------------------------------------------

    prediction_frames = []

    for fold in range(1, OUTER_FOLDS + 1):

        prediction_path = os.path.join(
            MODEL_PATH,
            f"outer_fold_{fold}",
            "outer_test_predictions.csv"
        )

        if not os.path.exists(prediction_path):
            raise FileNotFoundError(
                f"Missing predictions for outer fold {fold}:\n"
                f"{prediction_path}"
            )

        prediction_frames.append(
            pd.read_csv(prediction_path)
        )

    oof_df = pd.concat(
        prediction_frames,
        ignore_index=True
    )

    if len(oof_df) != len(master_df):
        raise RuntimeError(
            f"Expected {len(master_df)} OOF rows, "
            f"found {len(oof_df)}."
        )

    if oof_df["filepath"].nunique() != len(master_df):
        raise RuntimeError(
            "An image appears more than once among outer test predictions."
        )

    pooled = calculate_metrics(
        oof_df["label"].to_numpy(dtype=int),
        oof_df["probability_melanoma"].to_numpy(dtype=float)
    )

    oof_df.to_csv(
        os.path.join(
            RESULTS_PATH,
            "pooled_oof_predictions.csv"
        ),
        index=False
    )

    print("\n")
    print("=" * 70)
    print("POOLED OUT-OF-FOLD RESULTS")
    print("=" * 70)

    for metric in metric_names:
        print(
            f"{metric:12s}: {pooled[metric]:.4f}"
        )

    print("\nOOF Confusion matrix:")
    print(pooled["confusion_matrix"])

    print("\nSaved results folder:")
    print(RESULTS_PATH)

print("\nCell finished.")