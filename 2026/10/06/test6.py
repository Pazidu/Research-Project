# ============================================================
# UMCG - FIXED THRESHOLD 0.50 EXPERIMENT
# ============================================================
#
# Architecture:
#   EfficientNetB3 RGB branch
#   +
#   Sobel Edge branch
#   +
#   Feature fusion
#
# Evaluation:
#   5-Fold Outer Cross Validation
#   Inner train/validation split
#   Validation AUC for model selection
#   OUTER TEST COMPLETELY UNSEEN
#   Fixed melanoma threshold = 0.50
#
# IMPORTANT:
#   flow_from_directory assigns:
#
#       melanoma     = 0
#       non_melanoma = 1
#
#   Therefore model sigmoid output is:
#
#       p(non_melanoma)
#
#   We convert it to:
#
#       p(melanoma) = 1 - p(non_melanoma)
#
#   Then:
#
#       p(melanoma) >= 0.50 -> melanoma
#       p(melanoma) <  0.50 -> non_melanoma
#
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

from tensorflow.keras import layers, Model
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
    precision_recall_curve
)

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow version:", tf.__version__)
print("Seed:", SEED)


# ============================================================
# 3. CONFIGURATION
# ============================================================

DATA_DIR = "/content/drive/MyDrive/UMCG"

IMG_SIZE = 188
BATCH_SIZE = 16
EPOCHS = 100

LEARNING_RATE = 1e-4

FUSION_LAYER = "block6a_expand_activation"

# Fixed threshold
FIXED_THRESHOLD = 0.50

N_SPLITS = 5

# Melanoma class index
MELANOMA_CLASS = 0
NON_MELANOMA_CLASS = 1

print("\nConfiguration")
print("--------------------------------------------")
print("DATA_DIR       :", DATA_DIR)
print("IMG_SIZE       :", IMG_SIZE)
print("BATCH_SIZE     :", BATCH_SIZE)
print("EPOCHS         :", EPOCHS)
print("LEARNING_RATE  :", LEARNING_RATE)
print("FUSION_LAYER   :", FUSION_LAYER)
print("Threshold      :", FIXED_THRESHOLD)
print("Outer folds    :", N_SPLITS)


# ============================================================
# 4. CHECK DATASET
# ============================================================

print("\nChecking dataset...")

mel_dir = os.path.join(DATA_DIR, "melanoma")
nonmel_dir = os.path.join(DATA_DIR, "non_melanoma")

if not os.path.exists(mel_dir):
    raise FileNotFoundError(f"Melanoma directory not found: {mel_dir}")

if not os.path.exists(nonmel_dir):
    raise FileNotFoundError(
        f"Non-melanoma directory not found: {nonmel_dir}"
    )

mel_files = [
    f for f in os.listdir(mel_dir)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

nonmel_files = [
    f for f in os.listdir(nonmel_dir)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print("Melanoma images     :", len(mel_files))
print("Non-melanoma images :", len(nonmel_files))
print("Total images        :", len(mel_files) + len(nonmel_files))


# ============================================================
# 5. CREATE DATAFRAME
# ============================================================

records = []

for filename in mel_files:
    records.append({
        "filepath": os.path.join(mel_dir, filename),
        "class": MELANOMA_CLASS,
        "class_name": "melanoma"
    })

for filename in nonmel_files:
    records.append({
        "filepath": os.path.join(nonmel_dir, filename),
        "class": NON_MELANOMA_CLASS,
        "class_name": "non_melanoma"
    })

df = pd.DataFrame(records)

# Shuffle once
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

print("\nDataset")
print("--------------------------------------------")
print(df["class_name"].value_counts())
print("\nTotal:", len(df))


# ============================================================
# 6. IMAGE LOADING FUNCTION
# ============================================================

def load_rgb_image(path):
    """
    Load image as RGB and resize to IMG_SIZE x IMG_SIZE.
    """

    image = tf.io.read_file(path)

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image = tf.image.resize(
        image,
        [IMG_SIZE, IMG_SIZE]
    )

    image = tf.cast(image, tf.float32)

    return image


# ============================================================
# 7. SOBEL EDGE FUNCTION
# ============================================================

def create_sobel_edges(image):
    """
    Create Sobel edge map from a single RGB image.

    Input:
        image shape = (H, W, 3)

    Output:
        edge shape = (H, W, 1)
    """

    # Convert RGB -> grayscale
    gray = tf.image.rgb_to_grayscale(image)

    # --------------------------------------------------------
    # tf.image.sobel_edges expects:
    # (batch, height, width, channels)
    #
    # Current shape:
    # (height, width, channels)
    #
    # Add batch dimension
    # --------------------------------------------------------

    gray = tf.expand_dims(
        gray,
        axis=0
    )

    # Now shape:
    # (1, H, W, 1)

    sobel = tf.image.sobel_edges(gray)

    # Shape:
    # (1, H, W, 1, 2)

    dx = sobel[..., 0]
    dy = sobel[..., 1]

    # Shape:
    # (1, H, W, 1)

    magnitude = tf.sqrt(
        tf.square(dx) +
        tf.square(dy) +
        1e-6
    )

    # Normalize
    max_value = tf.reduce_max(magnitude)

    magnitude = magnitude / (
        max_value + 1e-6
    )

    # Remove batch dimension
    magnitude = tf.squeeze(
        magnitude,
        axis=0
    )

    # Final shape:
    # (H, W, 1)

    return magnitude

# ============================================================
# 8. CUSTOM DATA GENERATOR
# ============================================================

class DualImageDataGenerator(tf.keras.utils.Sequence):

    def __init__(
        self,
        dataframe,
        batch_size=16,
        img_size=188,
        augment=False,
        shuffle=False
    ):

        self.df = dataframe.reset_index(drop=True)
        self.batch_size = batch_size
        self.img_size = img_size
        self.augment = augment
        self.shuffle = shuffle

        self.indices = np.arange(len(self.df))

        if self.augment:

            self.augmenter = ImageDataGenerator(
                rotation_range=30,
                zoom_range=0.20,
                width_shift_range=0.20,
                height_shift_range=0.20,
                horizontal_flip=True,
                fill_mode="nearest"
            )

        else:

            self.augmenter = None

        self.on_epoch_end()

    def __len__(self):

        return int(
            np.ceil(
                len(self.df) / self.batch_size
            )
        )

    def on_epoch_end(self):

        if self.shuffle:
            np.random.shuffle(self.indices)

    def __getitem__(self, index):

        batch_indices = self.indices[
            index * self.batch_size:
            (index + 1) * self.batch_size
        ]

        batch_df = self.df.iloc[batch_indices]

        rgb_images = []
        edge_images = []
        labels = []

        for _, row in batch_df.iterrows():

            image = load_rgb_image(
                row["filepath"]
            )

            # Convert tensor -> numpy for augmentation
            image_np = image.numpy()

            # ------------------------------------------------
            # AUGMENTATION
            # ------------------------------------------------

            if self.augment:

                image_np = self.augmenter.random_transform(
                    image_np
                )

            image = tf.convert_to_tensor(
                image_np,
                dtype=tf.float32
            )

            # ------------------------------------------------
            # SOBEL EDGE
            # ------------------------------------------------

            edge = create_sobel_edges(image)

            rgb_images.append(
                image.numpy()
            )

            edge_images.append(
                edge.numpy()
            )

            labels.append(
                row["class"]
            )

        rgb_images = np.array(
            rgb_images,
            dtype=np.float32
        )

        edge_images = np.array(
            edge_images,
            dtype=np.float32
        )

        labels = np.array(
            labels,
            dtype=np.float32
        )

        return (
            (
                rgb_images,
                edge_images
            ),
            labels
        )


# ============================================================
# 9. MODEL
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
    # EDGE INPUT
    # --------------------------------------------------------

    edge_input = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 1),
        name="edge_input"
    )

    # --------------------------------------------------------
    # EfficientNetB3
    # --------------------------------------------------------

    base_model = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_tensor=rgb_input
    )

    # Freeze everything initially
    base_model.trainable = False

    # --------------------------------------------------------
    # Fine-tune last 20 non-BatchNorm layers
    # --------------------------------------------------------

    trainable_count = 0

    for layer in reversed(base_model.layers):

        if isinstance(
            layer,
            layers.BatchNormalization
        ):
            layer.trainable = False

        else:

            layer.trainable = True
            trainable_count += 1

            if trainable_count >= 20:
                break

    # --------------------------------------------------------
    # RGB FEATURE
    # --------------------------------------------------------

    rgb_features = base_model.get_layer(
        FUSION_LAYER
    ).output

    # --------------------------------------------------------
    # EDGE BRANCH
    # --------------------------------------------------------

    edge = layers.Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu",
        name="edge_conv1"
    )(edge_input)

    edge = layers.MaxPooling2D(
        (2, 2),
        name="edge_pool1"
    )(edge)

    edge = layers.Conv2D(
        64,
        (3, 3),
        padding="same",
        activation="relu",
        name="edge_conv2"
    )(edge)

    # --------------------------------------------------------
    # Resize edge branch to RGB feature-map size
    # --------------------------------------------------------

    target_h = rgb_features.shape[1]
    target_w = rgb_features.shape[2]

    edge = layers.Resizing(
        target_h,
        target_w,
        interpolation="bilinear",
        name="edge_resize"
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
        (1, 1),
        padding="same",
        activation="relu",
        name="fusion_conv"
    )(fused)

    fused = layers.BatchNormalization(
        name="fusion_bn"
    )(fused)

    # --------------------------------------------------------
    # CLASSIFICATION HEAD
    # --------------------------------------------------------

    fused = layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(fused)

    fused = layers.Dense(
        256,
        activation="relu",
        name="dense_256"
    )(fused)

    fused = layers.Dropout(
        0.5,
        name="dropout"
    )(fused)

    output = layers.Dense(
        1,
        activation="sigmoid",
        name="output"
    )(fused)

    model = Model(
        inputs=[
            rgb_input,
            edge_input
        ],
        outputs=output
    )

    # --------------------------------------------------------
    # Focal Loss
    #
    # IMPORTANT:
    # Keras labels:
    #   0 = melanoma
    #   1 = non-melanoma
    #
    # --------------------------------------------------------

    focal_loss = tf.keras.losses.BinaryFocalCrossentropy(
        gamma=2.0,
        apply_class_balancing=False
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=focal_loss,
        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),
            tf.keras.metrics.AUC(
                name="auc"
            )
        ]
    )

    return model


# ============================================================
# 10. TEST MODEL CREATION
# ============================================================

print("\nBuilding test model...")

test_model = build_model()

print(
    "Total parameters:",
    test_model.count_params()
)

del test_model

tf.keras.backend.clear_session()


# ============================================================
# 11. METRIC FUNCTION
# ============================================================

def calculate_metrics(
    y_true_melanoma,
    p_melanoma,
    threshold=0.50
):

    # --------------------------------------------------------
    # Binary prediction
    #
    # 1 = melanoma
    # 0 = non-melanoma
    # --------------------------------------------------------

    y_pred = (
        p_melanoma >= threshold
    ).astype(int)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true_melanoma,
        y_pred
    )

    sensitivity = recall_score(
        y_true_melanoma,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    specificity = recall_score(
        y_true_melanoma,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    precision = precision_score(
        y_true_melanoma,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_true_melanoma,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    # ROC-AUC
    try:

        auc = roc_auc_score(
            y_true_melanoma,
            p_melanoma
        )

    except:

        auc = np.nan

    # PR-AUC
    try:

        pr_auc = average_precision_score(
            y_true_melanoma,
            p_melanoma
        )

    except:

        pr_auc = np.nan

    cm = confusion_matrix(
        y_true_melanoma,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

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
        "tp": tp,
        "y_pred": y_pred
    }


# ============================================================
# 12. OUTER 5-FOLD CROSS VALIDATION
# ============================================================

print("\n")
print("=" * 70)
print("STARTING 5-FOLD OUTER CROSS VALIDATION")
print("=" * 70)

X = df["filepath"].values

# IMPORTANT:
# Convert original class labels:
#
# 0 = melanoma
# 1 = non-melanoma
#
# into:
#
# 1 = melanoma
# 0 = non-melanoma
#
# for evaluation.

y_original = df["class"].values

y_melanoma = (
    y_original == MELANOMA_CLASS
).astype(int)


outer_cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)


fold_results = []

# OOF storage
oof_true = []
oof_prob = []
oof_pred = []

# Store file paths too
oof_paths = []

# Store fold numbers
oof_folds = []


# ============================================================
# 13. FOLD LOOP
# ============================================================

for fold, (outer_train_idx, outer_test_idx) in enumerate(
    outer_cv.split(X, y_melanoma),
    start=1
):

    print("\n")
    print("=" * 70)
    print(f"                         FOLD {fold}")
    print("=" * 70)

    # --------------------------------------------------------
    # Clear old model/session
    # --------------------------------------------------------

    tf.keras.backend.clear_session()

    # --------------------------------------------------------
    # OUTER TRAIN / TEST
    # --------------------------------------------------------

    outer_train_df = df.iloc[
        outer_train_idx
    ].reset_index(drop=True)

    outer_test_df = df.iloc[
        outer_test_idx
    ].reset_index(drop=True)

    print("\nOuter training images :", len(outer_train_df))
    print("Outer test images     :", len(outer_test_df))

    # --------------------------------------------------------
    # Inner train/validation split
    #
    # IMPORTANT:
    # Outer test remains completely untouched.
    # --------------------------------------------------------

    train_df, val_df = train_test_split(
        outer_train_df,
        test_size=0.20,
        random_state=SEED + fold,
        stratify=outer_train_df["class"]
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    print("Inner training images :", len(train_df))
    print("Validation images     :", len(val_df))

    # --------------------------------------------------------
    # CLASS DISTRIBUTION
    # --------------------------------------------------------

    print("\nTraining distribution:")
    print(
        train_df["class_name"].value_counts()
    )

    print("\nValidation distribution:")
    print(
        val_df["class_name"].value_counts()
    )

    print("\nOuter test distribution:")
    print(
        outer_test_df["class_name"].value_counts()
    )

    # --------------------------------------------------------
    # GENERATORS
    # --------------------------------------------------------

    train_generator = DualImageDataGenerator(
        train_df,
        batch_size=BATCH_SIZE,
        img_size=IMG_SIZE,
        augment=True,
        shuffle=True
    )

    val_generator = DualImageDataGenerator(
        val_df,
        batch_size=BATCH_SIZE,
        img_size=IMG_SIZE,
        augment=False,
        shuffle=False
    )

    test_generator = DualImageDataGenerator(
        outer_test_df,
        batch_size=BATCH_SIZE,
        img_size=IMG_SIZE,
        augment=False,
        shuffle=False
    )

    # --------------------------------------------------------
    # BUILD MODEL
    # --------------------------------------------------------

    model = build_model()

    print(
        "\nTrainable parameters:",
        np.sum([
            np.prod(v.shape)
            for v in model.trainable_variables
        ])
    )

    # --------------------------------------------------------
    # CHECKPOINT PATH
    # --------------------------------------------------------

    checkpoint_path = (
        f"/content/umcg_fixed05_fold_{fold}.weights.h5"
    )

    # --------------------------------------------------------
    # CALLBACKS
    # --------------------------------------------------------

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        checkpoint_path,
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        save_weights_only=True,
        verbose=1
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=15,
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_auc",
        mode="max",
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print("\nStarting training...")

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=[
            checkpoint,
            early_stopping,
            reduce_lr
        ],
        verbose=1
    )

    # --------------------------------------------------------
    # LOAD BEST MODEL
    # --------------------------------------------------------

    if os.path.exists(checkpoint_path):

        model.load_weights(
            checkpoint_path
        )

        print(
            "\nBest validation-AUC weights loaded."
        )

    # --------------------------------------------------------
    # VALIDATION PREDICTION
    # --------------------------------------------------------

    print("\nEvaluating validation set...")

    val_outputs = model.predict(
        val_generator,
        verbose=0
    ).reshape(-1)

    # Model output = p(non_melanoma)
    #
    # Convert to p(melanoma)

    val_p_melanoma = (
        1.0 - val_outputs
    )

    val_y_melanoma = (
        val_df["class"].values == MELANOMA_CLASS
    ).astype(int)

    # --------------------------------------------------------
    # VALIDATION AUC
    # --------------------------------------------------------

    val_auc = roc_auc_score(
        val_y_melanoma,
        val_p_melanoma
    )

    print(
        f"Validation ROC-AUC: {val_auc:.4f}"
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # NO THRESHOLD SELECTION
    #
    # Fixed threshold = 0.50
    # --------------------------------------------------------

    val_metrics = calculate_metrics(
        val_y_melanoma,
        val_p_melanoma,
        threshold=FIXED_THRESHOLD
    )

    print("\nValidation metrics @ 0.50")
    print("--------------------------------------------")
    print(
        f"Accuracy     : {val_metrics['accuracy']:.4f}"
    )
    print(
        f"Sensitivity  : {val_metrics['sensitivity']:.4f}"
    )
    print(
        f"Specificity  : {val_metrics['specificity']:.4f}"
    )
    print(
        f"Precision    : {val_metrics['precision']:.4f}"
    )
    print(
        f"F1           : {val_metrics['f1']:.4f}"
    )

    # --------------------------------------------------------
    # OUTER TEST PREDICTION
    # --------------------------------------------------------

    print("\nEvaluating UNSEEN outer test set...")

    test_outputs = model.predict(
        test_generator,
        verbose=0
    ).reshape(-1)

    # --------------------------------------------------------
    # Convert:
    #
    # p(non-melanoma)
    #
    # to:
    #
    # p(melanoma)
    # --------------------------------------------------------

    test_p_melanoma = (
        1.0 - test_outputs
    )

    test_y_melanoma = (
        outer_test_df["class"].values == MELANOMA_CLASS
    ).astype(int)

    # --------------------------------------------------------
    # FIXED 0.50 THRESHOLD
    # --------------------------------------------------------

    test_metrics = calculate_metrics(
        test_y_melanoma,
        test_p_melanoma,
        threshold=FIXED_THRESHOLD
    )

    # --------------------------------------------------------
    # PRINT FOLD RESULTS
    # --------------------------------------------------------

    print("\n")
    print("-" * 70)
    print(f"FOLD {fold} RESULTS @ FIXED THRESHOLD 0.50")
    print("-" * 70)

    print(
        f"Accuracy       : {test_metrics['accuracy']:.4f}"
    )

    print(
        f"ROC-AUC        : {test_metrics['auc']:.4f}"
    )

    print(
        f"PR-AUC         : {test_metrics['pr_auc']:.4f}"
    )

    print(
        f"Sensitivity     : {test_metrics['sensitivity']:.4f}"
    )

    print(
        f"Specificity     : {test_metrics['specificity']:.4f}"
    )

    print(
        f"Precision       : {test_metrics['precision']:.4f}"
    )

    print(
        f"F1              : {test_metrics['f1']:.4f}"
    )

    print(
        f"TN              : {test_metrics['tn']}"
    )

    print(
        f"FP              : {test_metrics['fp']}"
    )

    print(
        f"FN              : {test_metrics['fn']}"
    )

    print(
        f"TP              : {test_metrics['tp']}"
    )

    # --------------------------------------------------------
    # STORE FOLD RESULTS
    # --------------------------------------------------------

    fold_results.append({
        "fold": fold,
        "threshold": FIXED_THRESHOLD,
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
        "tp": test_metrics["tp"]
    })

    # --------------------------------------------------------
    # STORE OOF PREDICTIONS
    # --------------------------------------------------------

    oof_true.extend(
        test_y_melanoma.tolist()
    )

    oof_prob.extend(
        test_p_melanoma.tolist()
    )

    oof_pred.extend(
        test_metrics["y_pred"].tolist()
    )

    oof_paths.extend(
        outer_test_df["filepath"].tolist()
    )

    oof_folds.extend(
        [fold] * len(outer_test_df)
    )

    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    del model
    del train_generator
    del val_generator
    del test_generator

    tf.keras.backend.clear_session()

    print(
        f"\nFold {fold} completed."
    )


# ============================================================
# 14. FOLD RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    fold_results
)

print("\n")
print("=" * 70)
print("                         FOLD SUMMARY")
print("=" * 70)

display(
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
    ].round(4)
)


# ============================================================
# 15. MEAN ± SD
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

print("\n")
print("=" * 70)
print("                         FINAL SUMMARY")
print("=" * 70)

for metric in metric_names:

    mean_value = results_df[
        metric
    ].mean()

    std_value = results_df[
        metric
    ].std()

    print(
        f"{metric.capitalize():15s}: "
        f"{mean_value:.4f} ± {std_value:.4f}"
    )


# ============================================================
# 16. OOF VERIFICATION
# ============================================================

print("\n")
print("-" * 45)
print("OOF verification")
print("-" * 45)

print(
    "OOF samples:",
    len(oof_true)
)

print(
    "Expected:",
    len(df)
)

if len(oof_true) == len(df):

    print(
        "✓ Correct: every image has exactly one "
        "out-of-fold prediction."
    )

else:

    print(
        "✗ ERROR: OOF sample count does not match dataset."
    )


# ============================================================
# 17. POOLED OOF RESULTS
# ============================================================

oof_true = np.array(
    oof_true
).astype(int)

oof_prob = np.array(
    oof_prob
).astype(float)

oof_pred = np.array(
    oof_pred
).astype(int)


# ------------------------------------------------------------
# Pooled metrics
# ------------------------------------------------------------

pooled_accuracy = accuracy_score(
    oof_true,
    oof_pred
)

pooled_auc = roc_auc_score(
    oof_true,
    oof_prob
)

pooled_pr_auc = average_precision_score(
    oof_true,
    oof_prob
)

pooled_sensitivity = recall_score(
    oof_true,
    oof_pred,
    pos_label=1,
    zero_division=0
)

pooled_specificity = recall_score(
    oof_true,
    oof_pred,
    pos_label=0,
    zero_division=0
)

pooled_precision = precision_score(
    oof_true,
    oof_pred,
    pos_label=1,
    zero_division=0
)

pooled_f1 = f1_score(
    oof_true,
    oof_pred,
    pos_label=1,
    zero_division=0
)

pooled_cm = confusion_matrix(
    oof_true,
    oof_pred,
    labels=[0, 1]
)

pooled_tn, pooled_fp, pooled_fn, pooled_tp = (
    pooled_cm.ravel()
)


# ============================================================
# 18. PRINT POOLED RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("                  POOLED OUT-OF-FOLD RESULTS")
print("=" * 70)

print(
    f"Pooled Accuracy    : {pooled_accuracy:.4f}"
)

print(
    f"Pooled ROC-AUC     : {pooled_auc:.4f}"
)

print(
    f"Pooled PR-AUC      : {pooled_pr_auc:.4f}"
)

print(
    f"Pooled Sensitivity : {pooled_sensitivity:.4f}"
)

print(
    f"Pooled Specificity : {pooled_specificity:.4f}"
)

print(
    f"Pooled Precision   : {pooled_precision:.4f}"
)

print(
    f"Pooled F1          : {pooled_f1:.4f}"
)

print("\nPooled Confusion Matrix")
print("--------------------------------------------")

print(
    f"TN: {pooled_tn}"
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

print("\nConfusion matrix:")
print(pooled_cm)


# ============================================================
# 19. SAVE OOF RESULTS
# ============================================================

oof_df = pd.DataFrame({
    "filepath": oof_paths,
    "fold": oof_folds,
    "true_melanoma": oof_true,
    "p_melanoma": oof_prob,
    "predicted_melanoma": oof_pred,
    "threshold": FIXED_THRESHOLD
})

oof_csv_path = (
    "/content/umcg_fixed05_oof_predictions.csv"
)

oof_df.to_csv(
    oof_csv_path,
    index=False
)

print(
    "\nOOF predictions saved to:"
)

print(
    oof_csv_path
)


# ============================================================
# 20. SAVE FOLD RESULTS
# ============================================================

fold_csv_path = (
    "/content/umcg_fixed05_fold_results.csv"
)

results_df.to_csv(
    fold_csv_path,
    index=False
)

print(
    "\nFold results saved to:"
)

print(
    fold_csv_path
)


# ============================================================
# 21. ROC CURVE
# ============================================================

fpr, tpr, roc_thresholds = roc_curve(
    oof_true,
    oof_prob
)

plt.figure(
    figsize=(7, 6)
)

plt.plot(
    fpr,
    tpr,
    label=f"OOF ROC-AUC = {pooled_auc:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "UMCG - Pooled Out-of-Fold ROC Curve"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.show()


# ============================================================
# 22. PRECISION-RECALL CURVE
# ============================================================

precision_curve, recall_curve, pr_thresholds = (
    precision_recall_curve(
        oof_true,
        oof_prob
    )
)

plt.figure(
    figsize=(7, 6)
)

plt.plot(
    recall_curve,
    precision_curve,
    label=f"PR-AUC = {pooled_pr_auc:.4f}"
)

plt.xlabel(
    "Recall / Sensitivity"
)

plt.ylabel(
    "Precision"
)

plt.title(
    "UMCG - Pooled Out-of-Fold Precision-Recall Curve"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.show()


# ============================================================
# 23. CONFUSION MATRIX PLOT
# ============================================================

plt.figure(
    figsize=(6, 5)
)

plt.imshow(
    pooled_cm
)

plt.title(
    "UMCG - Pooled OOF Confusion Matrix"
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "True Class"
)

plt.xticks(
    [0, 1],
    ["Non-Melanoma", "Melanoma"]
)

plt.yticks(
    [0, 1],
    ["Non-Melanoma", "Melanoma"]
)

for i in range(2):

    for j in range(2):

        plt.text(
            j,
            i,
            pooled_cm[i, j],
            ha="center",
            va="center",
            fontsize=16
        )

plt.colorbar()

plt.tight_layout()

plt.show()


# ============================================================
# 24. FINAL IMPORTANT CHECK
# ============================================================

print("\n")
print("=" * 70)
print("                 EXPERIMENT COMPLETED")
print("=" * 70)

print("\nFixed threshold:")
print(FIXED_THRESHOLD)

print("\nMean ± SD:")
print(
    f"Accuracy      : "
    f"{results_df['accuracy'].mean():.4f} ± "
    f"{results_df['accuracy'].std():.4f}"
)

print(
    f"ROC-AUC       : "
    f"{results_df['auc'].mean():.4f} ± "
    f"{results_df['auc'].std():.4f}"
)

print(
    f"Sensitivity   : "
    f"{results_df['sensitivity'].mean():.4f} ± "
    f"{results_df['sensitivity'].std():.4f}"
)

print(
    f"Specificity   : "
    f"{results_df['specificity'].mean():.4f} ± "
    f"{results_df['specificity'].std():.4f}"
)

print(
    f"Precision     : "
    f"{results_df['precision'].mean():.4f} ± "
    f"{results_df['precision'].std():.4f}"
)

print(
    f"F1            : "
    f"{results_df['f1'].mean():.4f} ± "
    f"{results_df['f1'].std():.4f}"
)

print("\nPooled OOF:")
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

print("\nDone.")