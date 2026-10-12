# ============================================================
# UMCG - EfficientNetB3 + Sobel Edge Branch
# 5-Fold Outer CV + Validation Threshold Selection
#
# NEXT EXPERIMENT
#
# Architecture:
#   EfficientNetB3 RGB branch
#   +
#   Sobel Edge branch
#   +
#   Feature fusion
#
# Evaluation:
#   5-fold outer CV
#   -> inner train/validation split
#   -> model selection using validation AUC
#   -> threshold selection using validation Youden J
#   -> frozen model + threshold
#   -> unseen outer test
#
# IMPORTANT:
#   Outer test images are NEVER used for:
#       - training
#       - model selection
#       - threshold selection
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

import os
import random
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    precision_recall_curve,
    classification_report
)

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

os.environ["PYTHONHASHSEED"] = str(SEED)

print("TensorFlow version:", tf.__version__)
print("Num GPUs Available:", len(tf.config.list_physical_devices("GPU")))


# ============================================================
# 3. CONFIGURATION
# ============================================================

SOURCE_DIR = "/content/drive/MyDrive/UMCG"

MODEL_SAVE_DIR = "/content/drive/MyDrive/Models/clinical_threshold"

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

IMG_SIZE = 188
BATCH_SIZE = 16

EPOCHS = 100

INITIAL_LR = 1e-4

FUSION_LAYER = "block6a_expand_activation"

N_SPLITS = 5

# Inner validation percentage
VAL_SIZE = 0.20

# Melanoma class is POSITIVE
POSITIVE_CLASS = "melanoma"

# Class order is VERY IMPORTANT.
#
# 0 = non_melanoma
# 1 = melanoma
#
# This means model output directly represents
# probability of melanoma.
CLASS_NAMES = [
    "non_melanoma",
    "melanoma"
]

print("\nConfiguration")
print("-----------------------------")
print("Source:", SOURCE_DIR)
print("Image size:", IMG_SIZE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Fusion layer:", FUSION_LAYER)
print("Classes:", CLASS_NAMES)


# ============================================================
# 4. COLLECT ALL IMAGE PATHS
# ============================================================

image_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".JPG",
    ".JPEG",
    ".PNG"
)

records = []

for class_name in CLASS_NAMES:

    class_dir = os.path.join(SOURCE_DIR, class_name)

    if not os.path.exists(class_dir):
        raise FileNotFoundError(
            f"Class directory not found:\n{class_dir}"
        )

    for root, dirs, files in os.walk(class_dir):

        for file_name in files:

            if file_name.endswith(image_extensions):

                file_path = os.path.join(root, file_name)

                # Explicit label:
                # non_melanoma = 0
                # melanoma = 1

                label = 1 if class_name == "melanoma" else 0

                records.append({
                    "filepath": file_path,
                    "class": class_name,
                    "label": label
                })


df = pd.DataFrame(records)

if len(df) == 0:
    raise RuntimeError("No images were found.")

df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)


print("\nDataset")
print("-----------------------------")
print("Total images:", len(df))

print("\nClass distribution:")
print(df["class"].value_counts())

print("\nLabel distribution:")
print(df["label"].value_counts().sort_index())


# ============================================================
# 5. BASIC VALIDATION
# ============================================================

expected_total = 170

if len(df) != expected_total:

    print(
        f"\nWARNING: Expected approximately {expected_total} images "
        f"but found {len(df)}."
    )

print("\n")


# ============================================================
# 6. SOBEL EDGE FUNCTION
# ============================================================

def create_sobel_edges(image):

    """
    Convert RGB image to grayscale and calculate Sobel magnitude.

    Handles both:
        [H, W, 3]
    and
        [B, H, W, 3]
    """

    image = tf.cast(image, tf.float32)

    squeeze = False

    if image.shape.rank == 3:

        image = tf.expand_dims(image, axis=0)

        squeeze = True

    # RGB -> grayscale
    gray = tf.image.rgb_to_grayscale(image)

    # Sobel
    sobel = tf.image.sobel_edges(gray)

    # sobel shape:
    # [B, H, W, 1, 2]

    edge = tf.sqrt(
        tf.reduce_sum(
            tf.square(sobel),
            axis=-1
        )
    )

    # Normalize each image
    max_value = tf.reduce_max(
        edge,
        axis=[1, 2, 3],
        keepdims=True
    )

    edge = edge / (max_value + 1e-6)

    if squeeze:

        edge = edge[0]

    return edge


# ============================================================
# 7. CUSTOM DUAL INPUT GENERATOR
# ============================================================

class DualInputGenerator(tf.keras.utils.Sequence):

    def __init__(self, dataframe, datagen, batch_size=16,
                 shuffle=True):

        self.df = dataframe.reset_index(drop=True)

        self.datagen = datagen

        self.batch_size = batch_size

        self.shuffle = shuffle

        self.generator = self.datagen.flow_from_dataframe(

            dataframe=self.df,

            x_col="filepath",

            y_col="label",

            target_size=(IMG_SIZE, IMG_SIZE),

            color_mode="rgb",

            class_mode="raw",

            batch_size=batch_size,

            shuffle=shuffle,

            seed=SEED,

            validate_filenames=True
        )

    def __len__(self):

        return len(self.generator)

    def __getitem__(self, index):

        images, labels = self.generator[index]

        edges = []

        for image in images:

            edge = create_sobel_edges(image)

            edges.append(edge.numpy())

        edges = np.asarray(edges)

        labels = np.asarray(labels).astype(np.float32)

        labels = labels.reshape(-1, 1)

        return (
            {
                "rgb_input": images,
                "edge_input": edges
            },
            labels
        )

    def on_epoch_end(self):

        self.generator.on_epoch_end()


# ============================================================
# 8. TEST GENERATOR
# ============================================================

def create_generator(dataframe, training=False):

    if training:

        datagen = ImageDataGenerator(

            rotation_range=30,

            zoom_range=0.20,

            width_shift_range=0.20,

            height_shift_range=0.20,

            horizontal_flip=True
        )

    else:

        datagen = ImageDataGenerator()

    return DualInputGenerator(

        dataframe=dataframe,

        datagen=datagen,

        batch_size=BATCH_SIZE,

        shuffle=training
    )


# ============================================================
# 9. BUILD MODEL
# ============================================================

def build_model():

    # --------------------------------------------------------
    # RGB INPUT
    # --------------------------------------------------------

    rgb_input = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3),
        name="rgb_input"
    )

    # --------------------------------------------------------
    # EfficientNetB3
    # --------------------------------------------------------

    base_model = EfficientNetB3(

        include_top=False,

        weights="imagenet",

        input_tensor=rgb_input
    )

    # Freeze everything first
    base_model.trainable = False

    # Unfreeze final 20 non-BatchNorm layers
    trainable_count = 0

    for layer in reversed(base_model.layers):

        if isinstance(layer, layers.BatchNormalization):

            layer.trainable = False

        else:

            layer.trainable = True

            trainable_count += 1

            if trainable_count >= 20:
                break

    print(
        "EfficientNet trainable non-BN layers:",
        trainable_count
    )

    # Feature extraction
    rgb_features = base_model.get_layer(
        FUSION_LAYER
    ).output

    # --------------------------------------------------------
    # SOBEL EDGE BRANCH
    # --------------------------------------------------------

    edge_input = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 1),
        name="edge_input"
    )

    edge = layers.Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu"
    )(edge_input)

    edge = layers.MaxPooling2D(
        pool_size=(2, 2)
    )(edge)

    edge = layers.Conv2D(
        64,
        (3, 3),
        padding="same",
        activation="relu"
    )(edge)

    # --------------------------------------------------------
    # Resize edge branch to RGB feature-map size
    # --------------------------------------------------------

    target_height = rgb_features.shape[1]
    target_width = rgb_features.shape[2]

    if target_height is None or target_width is None:

        raise RuntimeError(
            "Could not determine EfficientNet feature-map size."
        )

    edge = layers.Resizing(
        target_height,
        target_width,
        interpolation="bilinear"
    )(edge)

    # --------------------------------------------------------
    # FUSION
    # --------------------------------------------------------

    fused = layers.Concatenate(
        axis=-1,
        name="feature_fusion"
    )([
        rgb_features,
        edge
    ])

    fused = layers.Conv2D(
        256,
        (3, 3),
        padding="same",
        activation="relu"
    )(fused)

    fused = layers.BatchNormalization()(fused)

    fused = layers.GlobalAveragePooling2D()(fused)

    fused = layers.Dense(
        256,
        activation="relu"
    )(fused)

    fused = layers.Dropout(
        0.5
    )(fused)

    output = layers.Dense(
        1,
        activation="sigmoid",
        name="melanoma_probability"
    )(fused)

    model = keras.Model(
        inputs={
            "rgb_input": rgb_input,
            "edge_input": edge_input
        },
        outputs=output
    )

    return model


# ============================================================
# 10. FOCAL LOSS
# ============================================================

def get_loss():

    return tf.keras.losses.BinaryFocalCrossentropy(

        gamma=2.0,

        apply_class_balancing=False
    )


# ============================================================
# 11. METRICS
# ============================================================

def calculate_metrics(y_true, y_prob, threshold):

    y_true = np.asarray(y_true).astype(int)

    y_prob = np.asarray(y_prob).reshape(-1)

    y_pred = (
        y_prob >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    f1 = (
        2 * precision * sensitivity /
        (precision + sensitivity)
        if (precision + sensitivity) > 0
        else 0.0
    )

    accuracy = (
        (tp + tn) /
        (tp + tn + fp + fn)
    )

    auc = roc_auc_score(
        y_true,
        y_prob
    )

    pr_auc = average_precision_score(
        y_true,
        y_prob
    )

    return {
        "accuracy": accuracy,
        "auc": auc,
        "pr_auc": pr_auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


# ============================================================
# 12. THRESHOLD SELECTION
# ============================================================

def select_youden_threshold(y_true, y_prob):

    """
    Select threshold using validation data ONLY.

    Youden's J:
        J = sensitivity + specificity - 1

    This finds the threshold giving the best
    sensitivity/specificity balance.
    """

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_prob
    )

    specificity = 1.0 - fpr

    youden_j = (
        tpr + specificity - 1.0
    )

    # Ignore infinity threshold
    valid = np.isfinite(thresholds)

    valid_indices = np.where(valid)[0]

    best_local_index = valid_indices[
        np.argmax(
            youden_j[valid]
        )
    ]

    threshold = thresholds[
        best_local_index
    ]

    # Keep threshold inside [0.05, 0.95]
    threshold = float(
        np.clip(
            threshold,
            0.05,
            0.95
        )
    )

    return threshold


# ============================================================
# 13. OUTER STRATIFIED K-FOLD
# ============================================================

outer_cv = StratifiedKFold(

    n_splits=N_SPLITS,

    shuffle=True,

    random_state=SEED
)


# ============================================================
# 14. STORAGE
# ============================================================

fold_results = []

all_oof_true = []
all_oof_prob = []
all_oof_prob_before = []
all_oof_paths = []
all_oof_fold = []
all_oof_threshold = []

roc_data = []
pr_data = []

threshold_curves = []


# ============================================================
# 15. OUTER CV
# ============================================================

for fold, (outer_train_idx, outer_test_idx) in enumerate(

    outer_cv.split(
        df,
        df["label"]
    ),

    start=1
):

    print("\n")
    print("=" * 70)
    print(f"                         FOLD {fold}")
    print("=" * 70)

    # --------------------------------------------------------
    # OUTER TRAIN
    # --------------------------------------------------------

    outer_train_df = df.iloc[
        outer_train_idx
    ].reset_index(drop=True)

    # --------------------------------------------------------
    # OUTER TEST
    # --------------------------------------------------------

    outer_test_df = df.iloc[
        outer_test_idx
    ].reset_index(drop=True)

    print(
        "\nOuter train:",
        len(outer_train_df)
    )

    print(
        "Outer test:",
        len(outer_test_df)
    )

    print(
        "\nOuter test class distribution:"
    )

    print(
        outer_test_df["class"].value_counts()
    )

    # --------------------------------------------------------
    # INNER TRAIN / VALIDATION SPLIT
    # --------------------------------------------------------

    inner_train_df, val_df = train_test_split(

        outer_train_df,

        test_size=VAL_SIZE,

        random_state=SEED + fold,

        stratify=outer_train_df["label"]
    )

    inner_train_df = inner_train_df.reset_index(
        drop=True
    )

    val_df = val_df.reset_index(
        drop=True
    )

    print(
        "\nInner train:",
        len(inner_train_df)
    )

    print(
        "Validation:",
        len(val_df)
    )

    print(
        "\nValidation class distribution:"
    )

    print(
        val_df["class"].value_counts()
    )

    # --------------------------------------------------------
    # GENERATORS
    # --------------------------------------------------------

    train_gen = create_generator(
        inner_train_df,
        training=True
    )

    val_gen = create_generator(
        val_df,
        training=False
    )

    test_gen = create_generator(
        outer_test_df,
        training=False
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    tf.keras.backend.clear_session()

    model = build_model()

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    n_negative = np.sum(
        inner_train_df["label"] == 0
    )

    n_positive = np.sum(
        inner_train_df["label"] == 1
    )

    total = n_negative + n_positive

    weight_negative = (
        total /
        (2.0 * n_negative)
    )

    weight_positive = (
        total /
        (2.0 * n_positive)
    )

    # Give melanoma slightly more importance
    weight_positive *= 1.5

    class_weight = {
        0: weight_negative,
        1: weight_positive
    }

    print(
        "\nClass weights:"
    )

    print(
        class_weight
    )

    # --------------------------------------------------------
    # COMPILE
    # --------------------------------------------------------

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=INITIAL_LR
        ),

        loss=get_loss(),

        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),

            tf.keras.metrics.AUC(
                name="auc"
            )
        ]
    )

    # --------------------------------------------------------
    # CALLBACKS
    # --------------------------------------------------------

    checkpoint_path = os.path.join(

        MODEL_SAVE_DIR,

        f"umcg_threshold_fold_{fold}.keras"
    )

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(

            checkpoint_path,

            monitor="val_auc",

            mode="max",

            save_best_only=True,

            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(

            monitor="val_auc",

            mode="max",

            patience=15,

            restore_best_weights=True,

            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(

            monitor="val_auc",

            mode="max",

            factor=0.5,

            patience=5,

            min_lr=1e-6,

            verbose=1
        )
    ]

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print("\nTraining...")

    history = model.fit(

        train_gen,

        validation_data=val_gen,

        epochs=EPOCHS,

        class_weight=class_weight,

        callbacks=callbacks,

        verbose=1
    )

    # --------------------------------------------------------
    # LOAD BEST MODEL
    # --------------------------------------------------------

    print(
        "\nLoading best model:"
    )

    print(
        checkpoint_path
    )

    model = keras.models.load_model(
        checkpoint_path,
        custom_objects={}
    )

    # --------------------------------------------------------
    # VALIDATION PREDICTIONS
    # --------------------------------------------------------

    print(
        "\nGenerating validation predictions..."
    )

    val_prob = model.predict(
        val_gen,
        verbose=0
    ).reshape(-1)

    val_true = val_df["label"].values.astype(int)

    # --------------------------------------------------------
    # VALIDATION AUC
    # --------------------------------------------------------

    val_auc = roc_auc_score(
        val_true,
        val_prob
    )

    val_pr_auc = average_precision_score(
        val_true,
        val_prob
    )

    # --------------------------------------------------------
    # SELECT THRESHOLD USING VALIDATION ONLY
    # --------------------------------------------------------

    threshold = select_youden_threshold(

        val_true,

        val_prob
    )

    val_metrics = calculate_metrics(

        val_true,

        val_prob,

        threshold
    )

    print(
        "\nValidation results:"
    )

    print(
        f"Validation ROC-AUC : {val_auc:.4f}"
    )

    print(
        f"Validation PR-AUC  : {val_pr_auc:.4f}"
    )

    print(
        f"Selected threshold : {threshold:.4f}"
    )

    print(
        f"Validation Sensitivity : "
        f"{val_metrics['sensitivity']:.4f}"
    )

    print(
        f"Validation Specificity : "
        f"{val_metrics['specificity']:.4f}"
    )

    # --------------------------------------------------------
    # STORE VALIDATION THRESHOLD CURVE
    # --------------------------------------------------------

    fpr_val, tpr_val, thresholds_val = roc_curve(
        val_true,
        val_prob
    )

    specificity_val = 1.0 - fpr_val

    youden_val = (
        tpr_val +
        specificity_val -
        1.0
    )

    threshold_curves.append({

        "fold": fold,

        "thresholds": thresholds_val,

        "sensitivity": tpr_val,

        "specificity": specificity_val,

        "youden_j": youden_val
    })

    # --------------------------------------------------------
    # OUTER TEST PREDICTIONS
    # --------------------------------------------------------

    print(
        "\nGenerating OUTER TEST predictions..."
    )

    test_prob = model.predict(

        test_gen,

        verbose=0

    ).reshape(-1)

    test_true = outer_test_df[
        "label"
    ].values.astype(int)

    # --------------------------------------------------------
    # TEST METRICS
    # --------------------------------------------------------

    test_metrics = calculate_metrics(

        test_true,

        test_prob,

        threshold
    )

    # --------------------------------------------------------
    # UNCALIBRATED 0.50 FOR COMPARISON
    # --------------------------------------------------------

    uncalibrated_metrics = calculate_metrics(

        test_true,

        test_prob,

        0.50
    )

    # --------------------------------------------------------
    # ROC DATA
    # --------------------------------------------------------

    fpr_test, tpr_test, _ = roc_curve(

        test_true,

        test_prob
    )

    roc_data.append({

        "fold": fold,

        "fpr": fpr_test,

        "tpr": tpr_test,

        "auc": test_metrics["auc"]
    })

    # --------------------------------------------------------
    # PR DATA
    # --------------------------------------------------------

    precision_curve, recall_curve, _ = precision_recall_curve(

        test_true,

        test_prob
    )

    pr_data.append({

        "fold": fold,

        "precision": precision_curve,

        "recall": recall_curve,

        "pr_auc": test_metrics["pr_auc"]
    })

    # --------------------------------------------------------
    # STORE OOF
    # --------------------------------------------------------

    all_oof_true.extend(
        test_true.tolist()
    )

    all_oof_prob.extend(
        test_prob.tolist()
    )

    all_oof_prob_before.extend(
        test_prob.tolist()
    )

    all_oof_paths.extend(
        outer_test_df["filepath"].tolist()
    )

    all_oof_fold.extend(
        [fold] * len(test_true)
    )

    all_oof_threshold.extend(
        [threshold] * len(test_true)
    )

    # --------------------------------------------------------
    # STORE FOLD RESULT
    # --------------------------------------------------------

    fold_results.append({

        "fold": fold,

        "threshold": threshold,

        "accuracy": test_metrics["accuracy"],

        "auc": test_metrics["auc"],

        "pr_auc": test_metrics["pr_auc"],

        "sensitivity": test_metrics["sensitivity"],

        "specificity": test_metrics["specificity"],

        "precision": test_metrics["precision"],

        "f1": test_metrics["f1"],

        "tn": test_metrics["tn"],

        "fp": test_metrics["fp"],

        "fn": test_metrics["fn"],

        "tp": test_metrics["tp"],

        "accuracy_05": uncalibrated_metrics["accuracy"],

        "sensitivity_05": uncalibrated_metrics["sensitivity"],

        "specificity_05": uncalibrated_metrics["specificity"],

        "precision_05": uncalibrated_metrics["precision"],

        "f1_05": uncalibrated_metrics["f1"]
    })

    # --------------------------------------------------------
    # PRINT FOLD RESULT
    # --------------------------------------------------------

    print("\n")
    print("-" * 60)
    print(f"FOLD {fold} RESULTS")
    print("-" * 60)

    print(
        f"Threshold      : {threshold:.4f}"
    )

    print(
        f"Accuracy       : "
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        f"ROC-AUC        : "
        f"{test_metrics['auc']:.4f}"
    )

    print(
        f"PR-AUC         : "
        f"{test_metrics['pr_auc']:.4f}"
    )

    print(
        f"Sensitivity     : "
        f"{test_metrics['sensitivity']:.4f}"
    )

    print(
        f"Specificity     : "
        f"{test_metrics['specificity']:.4f}"
    )

    print(
        f"Precision       : "
        f"{test_metrics['precision']:.4f}"
    )

    print(
        f"F1              : "
        f"{test_metrics['f1']:.4f}"
    )

    print(
        "\nConfusion Matrix:"
    )

    print(
        np.array([
            [
                test_metrics["tn"],
                test_metrics["fp"]
            ],
            [
                test_metrics["fn"],
                test_metrics["tp"]
            ]
        ])
    )

    print(
        "\nComparison with fixed 0.50:"
    )

    print(
        f"Accuracy 0.50    : "
        f"{uncalibrated_metrics['accuracy']:.4f}"
    )

    print(
        f"Sensitivity 0.50 : "
        f"{uncalibrated_metrics['sensitivity']:.4f}"
    )

    print(
        f"Specificity 0.50 : "
        f"{uncalibrated_metrics['specificity']:.4f}"
    )

    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    del model
    del train_gen
    del val_gen
    del test_gen

    tf.keras.backend.clear_session()


# ============================================================
# 16. FOLD SUMMARY
# ============================================================

results_df = pd.DataFrame(
    fold_results
)

print("\n\n")
print("=" * 70)
print("                         FOLD SUMMARY")
print("=" * 70)

print(
    results_df[
        [
            "fold",
            "threshold",
            "accuracy",
            "auc",
            "pr_auc",
            "sensitivity",
            "specificity",
            "precision",
            "f1"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 17. MEAN ± SD
# ============================================================

metric_names = [

    "accuracy",

    "auc",

    "pr_auc",

    "sensitivity",

    "specificity",

    "precision",

    "f1"
]

print("\n\n")
print("=" * 70)
print("                         FINAL SUMMARY")
print("=" * 70)

summary_rows = []

for metric in metric_names:

    mean_value = results_df[
        metric
    ].mean()

    std_value = results_df[
        metric
    ].std(ddof=1)

    summary_rows.append({

        "metric": metric,

        "mean": mean_value,

        "std": std_value
    })

    print(
        f"{metric.capitalize():15s}: "
        f"{mean_value:.4f} ± {std_value:.4f}"
    )


# ============================================================
# 18. THRESHOLD SUMMARY
# ============================================================

threshold_mean = results_df[
    "threshold"
].mean()

threshold_std = results_df[
    "threshold"
].std(ddof=1)

print("\n")
print("-" * 60)
print("Threshold Selection Summary")
print("-" * 60)

print(
    f"Mean threshold : "
    f"{threshold_mean:.4f}"
)

print(
    f"SD threshold   : "
    f"{threshold_std:.4f}"
)

for _, row in results_df.iterrows():

    print(
        f"Fold {int(row['fold'])}: "
        f"{row['threshold']:.4f}"
    )


# ============================================================
# 19. OOF VERIFICATION
# ============================================================

all_oof_true = np.asarray(
    all_oof_true
).astype(int)

all_oof_prob = np.asarray(
    all_oof_prob
).astype(float)

all_oof_prob_before = np.asarray(
    all_oof_prob_before
).astype(float)

print("\n\n")
print("=" * 70)
print("                 OOF VERIFICATION")
print("=" * 70)

print(
    "OOF samples:",
    len(all_oof_true)
)

print(
    "Expected:",
    len(df)
)

if len(all_oof_true) == len(df):

    print(
        "✓ Correct: every image has exactly "
        "one out-of-fold prediction."
    )

else:

    raise RuntimeError(
        "OOF sample count is incorrect!"
    )


# ============================================================
# 20. POOLED OOF RESULTS
# ============================================================

pooled_thresholded_pred = (
    all_oof_prob >=
    np.asarray(all_oof_threshold)
).astype(int)


pooled_accuracy = accuracy_score(

    all_oof_true,

    pooled_thresholded_pred
)

pooled_auc = roc_auc_score(

    all_oof_true,

    all_oof_prob
)

pooled_pr_auc = average_precision_score(

    all_oof_true,

    all_oof_prob
)

pooled_sensitivity = recall_score(

    all_oof_true,

    pooled_thresholded_pred,

    zero_division=0
)

pooled_precision = precision_score(

    all_oof_true,

    pooled_thresholded_pred,

    zero_division=0
)

pooled_f1 = f1_score(

    all_oof_true,

    pooled_thresholded_pred,

    zero_division=0
)

pooled_cm = confusion_matrix(

    all_oof_true,

    pooled_thresholded_pred,

    labels=[0, 1]
)

pooled_tn, pooled_fp, pooled_fn, pooled_tp = (
    pooled_cm.ravel()
)

pooled_specificity = (

    pooled_tn /

    (pooled_tn + pooled_fp)

    if (pooled_tn + pooled_fp) > 0

    else 0
)


print("\n\n")
print("=" * 70)
print("              POOLED OUT-OF-FOLD RESULTS")
print("=" * 70)

print(
    f"Pooled Accuracy       : "
    f"{pooled_accuracy:.4f}"
)

print(
    f"Pooled ROC-AUC        : "
    f"{pooled_auc:.4f}"
)

print(
    f"Pooled PR-AUC         : "
    f"{pooled_pr_auc:.4f}"
)

print(
    f"Pooled Sensitivity    : "
    f"{pooled_sensitivity:.4f}"
)

print(
    f"Pooled Specificity    : "
    f"{pooled_specificity:.4f}"
)

print(
    f"Pooled Precision      : "
    f"{pooled_precision:.4f}"
)

print(
    f"Pooled F1             : "
    f"{pooled_f1:.4f}"
)


# ============================================================
# 21. POOLED CONFUSION MATRIX
# ============================================================

print("\n")
print("Pooled Confusion Matrix")
print("--------------------------------------------")

print(
    pooled_cm
)

print(
    f"\nTN: {pooled_tn}"
)

print(
    f"FP: {pooled_fp}"
)

print(
    f"FN: {pooled_fn}"
)

print(
    f"TP: {pooled_tp}"
)


# ============================================================
# 22. SAVE OOF PREDICTIONS
# ============================================================

oof_df = pd.DataFrame({

    "filepath": all_oof_paths,

    "fold": all_oof_fold,

    "true_label": all_oof_true,

    "true_class": [
        "melanoma" if x == 1
        else "non_melanoma"
        for x in all_oof_true
    ],

    "predicted_probability": all_oof_prob,

    "threshold": all_oof_threshold,

    "predicted_label": pooled_thresholded_pred,

    "predicted_class": [
        "melanoma" if x == 1
        else "non_melanoma"
        for x in pooled_thresholded_pred
    ]
})


oof_path = (
    "/content/"
    "umcg_validation_threshold_oof_predictions.csv"
)

oof_df.to_csv(
    oof_path,
    index=False
)

print("\n")
print(
    "OOF predictions saved to:"
)

print(
    oof_path
)


# ============================================================
# 23. SAVE FOLD RESULTS
# ============================================================

fold_results_path = (
    "/content/"
    "umcg_validation_threshold_fold_results.csv"
)

results_df.to_csv(
    fold_results_path,
    index=False
)

print(
    "\nFold results saved to:"
)

print(
    fold_results_path
)


# ============================================================
# 24. POOLED ROC CURVE
# ============================================================

pooled_fpr, pooled_tpr, pooled_thresholds = roc_curve(

    all_oof_true,

    all_oof_prob
)

plt.figure(figsize=(8, 6))

plt.plot(

    pooled_fpr,

    pooled_tpr,

    linewidth=2,

    label=f"OOF ROC-AUC = {pooled_auc:.4f}"
)

plt.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    linewidth=1
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate / Sensitivity"
)

plt.title(
    "UMCG Pooled Out-of-Fold ROC Curve"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

roc_path = (
    "/content/"
    "umcg_pooled_oof_roc_curve.png"
)

plt.savefig(
    roc_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 25. POOLED PRECISION-RECALL CURVE
# ============================================================

pooled_precision_curve, pooled_recall_curve, _ = (
    precision_recall_curve(

        all_oof_true,

        all_oof_prob
    )
)

plt.figure(figsize=(8, 6))

plt.plot(

    pooled_recall_curve,

    pooled_precision_curve,

    linewidth=2,

    label=f"OOF PR-AUC = {pooled_pr_auc:.4f}"
)

plt.xlabel(
    "Recall / Sensitivity"
)

plt.ylabel(
    "Precision"
)

plt.title(
    "UMCG Pooled Out-of-Fold Precision-Recall Curve"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

pr_path = (
    "/content/"
    "umcg_pooled_oof_pr_curve.png"
)

plt.savefig(
    pr_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 26. SENSITIVITY VS SPECIFICITY
# ============================================================

threshold_values = np.linspace(
    0.05,
    0.95,
    181
)

sens_values = []
spec_values = []

for threshold in threshold_values:

    pred = (
        all_oof_prob >= threshold
    ).astype(int)

    cm = confusion_matrix(

        all_oof_true,

        pred,

        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    sens = (

        tp / (tp + fn)

        if (tp + fn) > 0

        else 0
    )

    spec = (

        tn / (tn + fp)

        if (tn + fp) > 0

        else 0
    )

    sens_values.append(sens)

    spec_values.append(spec)


plt.figure(figsize=(9, 6))

plt.plot(

    threshold_values,

    sens_values,

    linewidth=2,

    label="Sensitivity"
)

plt.plot(

    threshold_values,

    spec_values,

    linewidth=2,

    label="Specificity"
)

plt.axvline(

    threshold_mean,

    linestyle="--",

    linewidth=1,

    label=f"Mean validation threshold = {threshold_mean:.3f}"
)

plt.xlabel(
    "Decision Threshold"
)

plt.ylabel(
    "Score"
)

plt.title(
    "Sensitivity and Specificity Across Thresholds"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

threshold_plot_path = (
    "/content/"
    "umcg_sensitivity_specificity_thresholds.png"
)

plt.savefig(
    threshold_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 27. SAVE FINAL SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    summary_rows
)

summary_path = (
    "/content/"
    "umcg_validation_threshold_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


# ============================================================
# 28. FINAL OUTPUT
# ============================================================

print("\n\n")
print("=" * 70)
print("                 EXPERIMENT COMPLETED")
print("=" * 70)

print("""
Architecture:
EfficientNetB3 + Sobel Edge Branch + Feature Fusion

Evaluation:
5-fold outer cross-validation

Training:
Outer train -> inner train/validation

Model selection:
Validation ROC-AUC

Threshold selection:
Validation Youden's J

Threshold:
Different threshold per fold, selected ONLY from validation data

Outer test:
Completely unseen during training, model selection and
threshold selection

Temperature scaling:
NOT USED

This experiment tests whether a validation-derived
classification threshold can improve the sensitivity/
specificity balance without leaking information from
the outer test set.
""")

print("\n")
print("Mean ± SD")
print("--------------------------------------------")

for metric in metric_names:

    mean_value = results_df[
        metric
    ].mean()

    std_value = results_df[
        metric
    ].std(ddof=1)

    print(
        f"{metric.capitalize():15s}: "
        f"{mean_value:.4f} ± {std_value:.4f}"
    )

print("\n")
print("Pooled OOF")
print("--------------------------------------------")

print(
    f"Accuracy      : {pooled_accuracy:.4f}"
)

print(
    f"ROC-AUC       : {pooled_auc:.4f}"
)

print(
    f"PR-AUC        : {pooled_pr_auc:.4f}"
)

print(
    f"Sensitivity   : {pooled_sensitivity:.4f}"
)

print(
    f"Specificity   : {pooled_specificity:.4f}"
)

print(
    f"Precision     : {pooled_precision:.4f}"
)

print(
    f"F1            : {pooled_f1:.4f}"
)

print("\n")
print("Saved files:")
print("--------------------------------------------")
print(oof_path)
print(fold_results_path)
print(summary_path)
print(roc_path)
print(pr_path)
print(threshold_plot_path)

print("\n")
print("=" * 70)
print("                            DONE")
print("=" * 70)

print("Login complete, console log generated")