# ============================================================
# CAM ABLATION EXPERIMENT
# EfficientNetB3 + CAM vs EfficientNetB3 without CAM
# One outer fold per execution
# ============================================================

import os
import gc
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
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
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ---------------------- CONFIGURATION ------------------------

UMCG_DIR = Path("/content/drive/MyDrive/UMCG")

PROJECT_DIR = (
    UMCG_DIR / "NestedCV_CAM_FineTuneSelection"
)

SPLITS_DIR = PROJECT_DIR / "splits"

INNER_SEARCH_CSV = (
    PROJECT_DIR / "inner_search_progress.csv"
)

PARTIAL_RESULTS_CSV = (
    PROJECT_DIR / "outer_fold_results_partial.csv"
)

# New experiment folder; existing results are not overwritten.
RESULTS_DIR = UMCG_DIR / "CAM_Ablation_Nested"

IMG_SIZE = 188
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
CAM_REDUCTION_RATIO = 24

# Change this to 1, 2, 3, 4, or 5 before each execution.
OUTER_FOLD_TO_RUN = 1

# False = reuse predictions already completed for this fold/model.
# True = train the selected fold/model again.
FORCE_RERUN = False

# Save model files as well as predictions.
SAVE_MODELS = True

FINE_TUNE_CANDIDATES = [100, 150, 200]

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

assert 1 <= OUTER_FOLD_TO_RUN <= 5, (
    "OUTER_FOLD_TO_RUN must be between 1 and 5."
)

assert UMCG_DIR.exists(), f"Dataset folder not found: {UMCG_DIR}"
assert INNER_SEARCH_CSV.exists(), (
    f"Missing inner-search results: {INNER_SEARCH_CSV}"
)

print("TensorFlow version:", tf.__version__)
print("Dataset folder:", UMCG_DIR)
print("Experiment output:", RESULTS_DIR)
print("Outer fold:", OUTER_FOLD_TO_RUN)


# ---------------------- REPRODUCIBILITY ----------------------

def set_seed(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


# ---------------------- FIND IMAGE FILES ---------------------

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

basename_lookup = {}

for class_folder in [
    UMCG_DIR / "melanoma",
    UMCG_DIR / "non_melanoma"
]:
    if class_folder.exists():
        for image_path in class_folder.rglob("*"):
            if image_path.is_file() and (
                image_path.suffix.lower() in IMAGE_EXTENSIONS
            ):
                basename_lookup[image_path.name.lower()] = str(
                    image_path.resolve()
                )
                basename_lookup[image_path.stem.lower()] = str(
                    image_path.resolve()
                )


def resolve_image_path(value):
    """Resolve absolute paths, relative paths, or image filenames."""

    raw_path = str(value).strip()
    candidate = Path(raw_path)

    if candidate.is_file():
        return str(candidate.resolve())

    candidate_under_dataset = UMCG_DIR / raw_path

    if candidate_under_dataset.is_file():
        return str(candidate_under_dataset.resolve())

    # Handle paths recorded from another Colab session.
    basename = candidate.name.lower()

    if basename in basename_lookup:
        return basename_lookup[basename]

    stem = candidate.stem.lower()

    if stem in basename_lookup:
        return basename_lookup[stem]

    raise FileNotFoundError(
        f"Could not locate image '{raw_path}'. "
        f"Check the paths in your split CSV."
    )


def convert_label(value, image_path):
    """
    Label convention:
      0 = non_melanoma
      1 = melanoma
    """

    if pd.notna(value):
        try:
            number = float(value)

            if number in (0.0, 1.0):
                return int(number)

        except (TypeError, ValueError):
            pass

        text = str(value).strip().lower()
        text = text.replace("-", "_").replace(" ", "_")

        if text in {"0", "0.0", "non_melanoma", "nonmelanoma",
                    "non_melanocytic"}:
            return 0

        if text in {"1", "1.0", "melanoma", "mel"}:
            return 1

        if "non" in text and "melanoma" in text:
            return 0

        if "melanoma" in text:
            return 1

    # Infer from the class folder only if the CSV label is unavailable.
    parent_name = Path(image_path).parent.name.lower()

    if parent_name == "non_melanoma":
        return 0

    if parent_name == "melanoma":
        return 1

    raise ValueError(
        f"Unable to interpret label '{value}' for image '{image_path}'."
    )


def load_split(csv_path):
    """Load split CSV with flexible file-path and label column names."""

    if not csv_path.exists():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]

    lower_to_original = {
        c.lower(): c for c in df.columns
    }

    path_candidates = [
        "filepath", "file_path", "image_path", "path",
        "filename", "file_name", "image", "image_name",
        "image_id", "relative_path"
    ]

    label_candidates = [
        "label", "target", "class", "class_name",
        "diagnosis", "category", "y"
    ]

    path_col = next(
        (
            lower_to_original[c]
            for c in path_candidates
            if c in lower_to_original
        ),
        None
    )

    label_col = next(
        (
            lower_to_original[c]
            for c in label_candidates
            if c in lower_to_original
        ),
        None
    )

    if path_col is None:
        raise ValueError(
            f"Cannot identify image path column in {csv_path}.\n"
            f"Columns found: {list(df.columns)}"
        )

    resolved_paths = [
        resolve_image_path(v) for v in df[path_col]
    ]

    if label_col is None:
        labels = [
            convert_label(None, image_path)
            for image_path in resolved_paths
        ]
    else:
        labels = [
            convert_label(v, image_path)
            for v, image_path in zip(df[label_col], resolved_paths)
        ]

    output = pd.DataFrame({
        "filepath": resolved_paths,
        "label": labels
    })

    if output["filepath"].duplicated().any():
        duplicates = output.loc[
            output["filepath"].duplicated(), "filepath"
        ].tolist()

        raise ValueError(
            f"Duplicate image paths found in {csv_path}: {duplicates[:5]}"
        )

    output["label"] = output["label"].astype("float32")

    return output.reset_index(drop=True)


# ---------------- SELECT DEPTH AND EPOCH BUDGET ---------------

def select_training_config(outer_fold):
    """
    Prefer the previously recorded selected depth and refit epochs.
    If unavailable, choose the depth with the highest mean inner
    validation ROC-AUC and use the median best epoch for that depth.
    """

    selected_depth = None
    selected_epochs = None

    if PARTIAL_RESULTS_CSV.exists():
        partial = pd.read_csv(PARTIAL_RESULTS_CSV)
        partial.columns = [
            str(c).strip().lower() for c in partial.columns
        ]

        if "outer_fold" in partial.columns:
            row = partial[
                pd.to_numeric(
                    partial["outer_fold"], errors="coerce"
                ) == outer_fold
            ]

            if not row.empty:
                row = row.iloc[-1]

                if "selected_fine_tune_layers" in partial.columns:
                    value = pd.to_numeric(
                        pd.Series([
                            row["selected_fine_tune_layers"]
                        ]),
                        errors="coerce"
                    ).iloc[0]

                    if pd.notna(value):
                        selected_depth = int(value)

                if "selected_refit_epochs" in partial.columns:
                    value = pd.to_numeric(
                        pd.Series([
                            row["selected_refit_epochs"]
                        ]),
                        errors="coerce"
                    ).iloc[0]

                    if pd.notna(value) and int(value) > 0:
                        selected_epochs = int(value)

    search = pd.read_csv(INNER_SEARCH_CSV)
    search.columns = [str(c).strip().lower() for c in search.columns]

    required = {
        "outer_fold",
        "inner_fold",
        "fine_tune_layers",
        "best_epoch"
    }

    missing = required - set(search.columns)

    if missing:
        raise ValueError(
            f"Missing columns in inner_search_progress.csv: {missing}\n"
            f"Columns found: {list(search.columns)}"
        )

    search["outer_fold"] = pd.to_numeric(
        search["outer_fold"], errors="coerce"
    )
    search["inner_fold"] = pd.to_numeric(
        search["inner_fold"], errors="coerce"
    )
    search["fine_tune_layers"] = pd.to_numeric(
        search["fine_tune_layers"], errors="coerce"
    )
    search["best_epoch"] = pd.to_numeric(
        search["best_epoch"], errors="coerce"
    )

    fold_search = search[
        (search["outer_fold"] == outer_fold)
        & search["fine_tune_layers"].isin(FINE_TUNE_CANDIDATES)
    ].copy()

    if fold_search.empty:
        raise ValueError(
            f"No candidate fine-tuning results found for outer fold "
            f"{outer_fold}."
        )

    auc_col = next(
        (
            c for c in [
                "best_val_roc_auc",
                "best_val_auc",
                "val_roc_auc"
            ]
            if c in fold_search.columns
        ),
        None
    )

    if selected_depth is None:
        if auc_col is None:
            raise ValueError(
                "Cannot select fine-tuning depth: no validation AUC column "
                "was found in inner_search_progress.csv."
            )

        fold_search[auc_col] = pd.to_numeric(
            fold_search[auc_col], errors="coerce"
        )

        mean_auc = (
            fold_search.groupby("fine_tune_layers")[auc_col]
            .mean()
            .dropna()
        )

        if mean_auc.empty:
            raise ValueError(
                f"No valid validation AUC values for outer fold {outer_fold}."
            )

        selected_depth = int(mean_auc.idxmax())

    if selected_epochs is None:
        chosen_rows = fold_search[
            fold_search["fine_tune_layers"] == selected_depth
        ].dropna(subset=["best_epoch"])

        if chosen_rows.empty:
            raise ValueError(
                f"No best_epoch values for fold {outer_fold}, "
                f"fine-tuning depth {selected_depth}."
            )

        # Use one best epoch value per inner fold, then take the median.
        epochs_per_inner_fold = (
            chosen_rows.groupby("inner_fold")["best_epoch"].first()
        )

        selected_epochs = max(
            1,
            int(round(epochs_per_inner_fold.median()))
        )

    return int(selected_depth), int(selected_epochs)


# ---------------------- BUILD MODEL ---------------------------

def build_model(use_cam, fine_tune_layers):
    """
    Both models use EfficientNetB3 and the same sigmoid classification
    head. The only intended architectural difference is the CAM block.

    CAM implementation: channel squeeze-and-excitation-style attention,
    with reduction ratio 24 (1536 channels -> 64 hidden units for B3).
    """

    inputs = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3),
        name="image_input"
    )

    LOCAL_WEIGHTS = Path("/root/.keras/models/efficientnetb3_notop.h5")

    if not LOCAL_WEIGHTS.exists():
        raise FileNotFoundError(
            f"EfficientNetB3 weights not found: {LOCAL_WEIGHTS}"
        )

    backbone = EfficientNetB3(
        include_top=False,
        weights=None,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        name="efficientnetb3_backbone"
    )

    backbone.load_weights(str(LOCAL_WEIGHTS))

    print("Successfully loaded local EfficientNetB3 weights.")

    # Freeze the full backbone first.
    backbone.trainable = True

    for layer in backbone.layers:
        layer.trainable = False

    # Unfreeze only the final selected layers; keep BatchNorm frozen.
    for layer in backbone.layers[-fine_tune_layers:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

    # Keep BatchNormalization in inference mode during fine-tuning.
    features = backbone(inputs, training=False)

    if use_cam:
        channels = int(features.shape[-1])
        hidden_units = max(1, channels // CAM_REDUCTION_RATIO)

        channel_descriptor = layers.GlobalAveragePooling2D(
            name="cam_global_average_pooling"
        )(features)

        attention = layers.Dense(
            hidden_units,
            activation="relu",
            name="cam_reduce"
        )(channel_descriptor)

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

    pooled_features = layers.GlobalAveragePooling2D(
        name="classification_global_average_pooling"
    )(features)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="melanoma_probability"
    )(pooled_features)

    model_name = (
        "EfficientNetB3_CAM" if use_cam
        else "EfficientNetB3_without_CAM"
    )

    model = Model(inputs, outputs, name=model_name)

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy"
    )

    return model


# ---------------------- DATA GENERATORS -----------------------

def make_train_generator(train_df, seed):
    # Original augmentation policy used in the baseline.
    train_datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.20,
        height_shift_range=0.20,
        shear_range=0.20,
        zoom_range=0.20,
        horizontal_flip=True
    )

    return train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col="filepath",
        y_col=["label"],
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        class_mode="raw",
        shuffle=True,
        seed=seed,
        validate_filenames=True
    )


def make_test_generator(test_df):
    # No augmentation on the outer test fold.
    test_datagen = ImageDataGenerator()

    return test_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col="filepath",
        y_col=["label"],
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        class_mode="raw",
        shuffle=False,
        validate_filenames=True
    )


# ---------------------- METRIC CALCULATION --------------------

def calculate_metrics(y_true, y_prob):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).reshape(-1)

    y_pred = (y_prob >= 0.50).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "roc_auc": (
            roc_auc_score(y_true, y_prob)
            if len(np.unique(y_true)) == 2 else np.nan
        ),
        "pr_auc": (
            average_precision_score(y_true, y_prob)
            if len(np.unique(y_true)) == 2 else np.nan
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# ---------------------- RUN EXPERIMENT ------------------------

fold = OUTER_FOLD_TO_RUN
fold_dir = RESULTS_DIR / f"outer_fold_{fold}"
model_dir = fold_dir / "models"

fold_dir.mkdir(parents=True, exist_ok=True)
model_dir.mkdir(parents=True, exist_ok=True)

train_csv = SPLITS_DIR / f"outer_fold_{fold}" / "outer_train.csv"
test_csv = SPLITS_DIR / f"outer_fold_{fold}" / "outer_test.csv"

train_df = load_split(train_csv)
test_df = load_split(test_csv)

overlap = set(train_df["filepath"]) & set(test_df["filepath"])

if overlap:
    raise ValueError(
        f"Train/test leakage detected: {len(overlap)} overlapping images."
    )

if set(train_df["label"].unique()) != {0.0, 1.0}:
    raise ValueError("The outer training split must contain both classes.")

if set(test_df["label"].unique()) != {0.0, 1.0}:
    raise ValueError("The outer test split must contain both classes.")

selected_depth, selected_epochs = select_training_config(fold)

print("\n" + "=" * 65)
print(f"OUTER FOLD {fold}")
print("=" * 65)
print(f"Training images       : {len(train_df)}")
print(f"Outer test images     : {len(test_df)}")
print(f"Train melanoma        : {(train_df['label'] == 1).sum()}")
print(f"Train non-melanoma    : {(train_df['label'] == 0).sum()}")
print(f"Test melanoma         : {(test_df['label'] == 1).sum()}")
print(f"Test non-melanoma     : {(test_df['label'] == 0).sum()}")
print(f"Selected depth        : {selected_depth}")
print(f"Selected epoch budget : {selected_epochs}")
print("Threshold             : 0.50")


def train_or_load_predictions(
    variant,
    use_cam,
    fold_seed,
    train_df,
    test_df,
    fine_tune_depth,
    epochs
):
    prediction_path = fold_dir / f"predictions_{variant}.csv"
    model_path = model_dir / f"model_{variant}.keras"

    if prediction_path.exists() and not FORCE_RERUN:
        print(f"\nUsing saved predictions: {prediction_path}")
        return pd.read_csv(prediction_path)

    tf.keras.backend.clear_session()
    gc.collect()
    set_seed(fold_seed)

    print("\n" + "-" * 65)
    print(f"Training model: {variant}")
    print("-" * 65)

    train_generator = make_train_generator(
        train_df,
        seed=fold_seed + 100
    )

    test_generator = make_test_generator(test_df)

    model = build_model(
        use_cam=use_cam,
        fine_tune_layers=fine_tune_depth
    )

    trainable_parameters = int(
        sum(np.prod(w.shape) for w in model.trainable_weights)
    )

    print("Model:", model.name)
    print("Trainable parameters:", f"{trainable_parameters:,}")
    print("Epochs:", epochs)

    model.fit(
        train_generator,
        epochs=epochs,
        verbose=2,
        callbacks=[tf.keras.callbacks.TerminateOnNaN()]
    )

    if SAVE_MODELS:
        model.save(model_path)
        print("Saved model:", model_path)

    probabilities = model.predict(
        test_generator,
        verbose=0
    ).reshape(-1)

    if len(probabilities) != len(test_df):
        raise ValueError(
            f"Expected {len(test_df)} predictions, "
            f"got {len(probabilities)}."
        )

    predictions_df = pd.DataFrame({
        "outer_fold": fold,
        "model": variant,
        "filepath": test_df["filepath"].to_numpy(),
        "y_true": test_df["label"].astype(int).to_numpy(),
        "y_prob": probabilities,
        "y_pred": (probabilities >= 0.50).astype(int)
    })

    predictions_df.to_csv(prediction_path, index=False)
    print("Saved predictions:", prediction_path)

    del model, train_generator, test_generator
    tf.keras.backend.clear_session()
    gc.collect()

    return predictions_df

print("\nChecking CAM experiment configuration...")
print("Results directory:", RESULTS_DIR.resolve())
print("Fold directory:", fold_dir.resolve())
print("Model directory:", model_dir.resolve())
print("Training images:", len(train_df))
print("Test images:", len(test_df))
print("Selected fine-tuning layers:", selected_depth)
print("Selected epochs:", selected_epochs)
print("CAM prediction exists:",
      (fold_dir / "predictions_CAM.csv").exists())
print("No-CAM prediction exists:",
      (fold_dir / "predictions_No_CAM.csv").exists())

print("\nStarting CAM model training next...")

# Use the same fold seed and data-generator seed for both variants.
cam_predictions = train_or_load_predictions(
    variant="CAM",
    use_cam=True,
    fold_seed=1000 + fold,
    train_df=train_df,
    test_df=test_df,
    fine_tune_depth=selected_depth,
    epochs=selected_epochs
)

no_cam_predictions = train_or_load_predictions(
    variant="No_CAM",
    use_cam=False,
    fold_seed=1000 + fold,
    train_df=train_df,
    test_df=test_df,
    fine_tune_depth=selected_depth,
    epochs=selected_epochs
)


# ---------------------- SAVE FOLD METRICS --------------------

fold_rows = []

for variant, predictions in [
    ("CAM", cam_predictions),
    ("No_CAM", no_cam_predictions)
]:
    result = calculate_metrics(
        predictions["y_true"],
        predictions["y_prob"]
    )

    result.update({
        "outer_fold": fold,
        "model": variant,
        "selected_fine_tune_layers": selected_depth,
        "selected_refit_epochs": selected_epochs
    })

    fold_rows.append(result)

fold_metrics = pd.DataFrame(fold_rows)

metrics_path = fold_dir / "fold_metrics.csv"
fold_metrics.to_csv(metrics_path, index=False)

print("\n" + "=" * 65)
print(f"RESULTS FOR OUTER FOLD {fold}")
print("=" * 65)

display(
    fold_metrics[
        [
            "model",
            "accuracy",
            "sensitivity",
            "specificity",
            "precision",
            "f1",
            "roc_auc",
            "pr_auc",
            "tn",
            "fp",
            "fn",
            "tp"
        ]
    ].round(4)
)

print("\nSaved fold metrics:", metrics_path)
print("\nFold completed.")