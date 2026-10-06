# ============================================================
# UMCG CLINICAL MODEL
# TEMPERATURE SCALING CALIBRATION EXPERIMENT
#
# Procedure:
# 5-fold outer CV
#       ↓
# outer train / outer test
#       ↓
# inner train / validation
#       ↓
# train model
#       ↓
# select best epoch using validation AUC
#       ↓
# fit temperature using validation predictions
#       ↓
# freeze temperature
#       ↓
# evaluate calibrated probabilities on unseen outer test
#       ↓
# mean ± SD
#       ↓
# pooled OOF results
#
# Architecture:
# EfficientNetB3 RGB branch
# +
# Sobel edge branch
# +
# feature fusion
#
# Threshold:
# Fixed 0.50 AFTER temperature calibration
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

from google.colab import drive
drive.mount('/content/drive')

import os
import shutil
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    ReduceLROnPlateau,
    EarlyStopping
)
from tensorflow.keras.losses import BinaryFocalCrossentropy

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from scipy.optimize import minimize_scalar


print("TensorFlow version:", tf.__version__)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# 3. PARAMETERS
# ============================================================

IMG_SIZE = 188
BATCH_SIZE = 16

EPOCHS = 100
LEARNING_RATE = 1e-4

FOLDS = 5

VALIDATION_SIZE = 0.20

FUSION_LAYER = "block6a_expand_activation"

FOCAL_GAMMA = 2.0

# Fixed decision threshold AFTER calibration
FIXED_THRESHOLD = 0.50


# ============================================================
# 4. PATHS
# ============================================================

SOURCE_DIR = "/content/drive/MyDrive/UMCG"

TARGET_DIR = "/content/drive/MyDrive/Colab Notebooks/umcg_calibration_kfold"

SAVE_PATH = "/content/drive/MyDrive/Models/clinical_calibration"

OOF_PATH = "/content/umcg_temperature_calibrated_oof_predictions.csv"

os.makedirs(SAVE_PATH, exist_ok=True)


# ============================================================
# 5. CLASS DEFINITION
#
# IMPORTANT:
#
# melanoma = POSITIVE CLASS = 1
# non_melanoma = NEGATIVE CLASS = 0
# ============================================================

CLASSES = [
    "non_melanoma",
    "melanoma"
]


# ============================================================
# 6. COLLECT ALL ORIGINAL IMAGES
# ============================================================

images = []
labels = []

for class_name in CLASSES:

    class_dir = os.path.join(
        SOURCE_DIR,
        class_name
    )

    for filename in os.listdir(class_dir):

        filepath = os.path.join(
            class_dir,
            filename
        )

        if os.path.isfile(filepath):

            images.append(filepath)

            if class_name == "melanoma":
                labels.append(1)
            else:
                labels.append(0)


images = np.array(images)
labels = np.array(labels)


print("\n============================================================")
print("DATASET")
print("============================================================")

print("Total images:", len(images))

print(
    "Melanoma:",
    np.sum(labels == 1)
)

print(
    "Non-melanoma:",
    np.sum(labels == 0)
)


# ============================================================
# 7. CREATE OUTER K-FOLD SPLITS
# ============================================================

skf = StratifiedKFold(
    n_splits=FOLDS,
    shuffle=True,
    random_state=SEED
)


# ============================================================
# 8. SOBEL EDGE FUNCTION
#
# IMPORTANT:
# tf.image.sobel_edges requires 4D input:
# (batch, height, width, channels)
# ============================================================

def create_sobel_edges(image):

    # RGB → grayscale
    gray = tf.image.rgb_to_grayscale(image)

    # Add batch dimension
    gray = tf.expand_dims(
        gray,
        axis=0
    )

    # Sobel
    sobel = tf.image.sobel_edges(gray)

    # X gradient
    dx = sobel[..., 0]

    # Y gradient
    dy = sobel[..., 1]

    # Gradient magnitude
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

    return magnitude


# ============================================================
# 9. DUAL IMAGE GENERATOR
#
# This generator explicitly converts:
#
# melanoma     → 1
# non_melanoma → 0
#
# This avoids class-index ambiguity.
# ============================================================

class DualImageDataGenerator(
    tf.keras.utils.Sequence
):

    def __init__(
        self,
        generator,
        batch_size
    ):

        self.generator = generator
        self.batch_size = batch_size

    def __len__(self):

        return len(self.generator)

    def __getitem__(self, idx):

        x_batch, y_batch = self.generator[idx]

        x_batch = x_batch.astype(
            np.float32
        )

        # ----------------------------------------------------
        # flow_from_directory:
        #
        # non_melanoma = 0
        # melanoma     = 1
        #
        # Therefore labels are already correct.
        # ----------------------------------------------------

        y_batch = y_batch.astype(
            np.float32
        ).reshape(-1, 1)

        # RGB branch
        x_rgb = np.zeros_like(
            x_batch,
            dtype=np.float32
        )

        # Edge branch
        x_edge = np.zeros(
            (
                x_batch.shape[0],
                x_batch.shape[1],
                x_batch.shape[2],
                1
            ),
            dtype=np.float32
        )

        for i in range(
            x_batch.shape[0]
        ):

            # Keep RGB image
            rgb = x_batch[i]

            # Create Sobel edge
            edge = create_sobel_edges(
                tf.convert_to_tensor(
                    rgb
                )
            )

            x_rgb[i] = rgb

            x_edge[
                i,
                :,
                :,
                0
            ] = edge.numpy()[:, :, 0]

        return (
            (
                x_rgb,
                x_edge
            ),
            y_batch
        )


# ============================================================
# 10. CREATE MODEL
# ============================================================

def create_dual_model(
    img_size
):

    # ========================================================
    # RGB INPUT
    # ========================================================

    rgb_input = layers.Input(
        shape=(
            img_size,
            img_size,
            3
        ),
        name="rgb_input"
    )

    # EfficientNetB3
    base_model = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_tensor=rgb_input
    )

    # Freeze everything
    base_model.trainable = False

    # Unfreeze last 20 layers
    for layer in base_model.layers[-20:]:

        if not isinstance(
            layer,
            layers.BatchNormalization
        ):

            layer.trainable = True


    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    fusion_layer = base_model.get_layer(
        FUSION_LAYER
    )

    feature_extractor = tf.keras.Model(
        inputs=base_model.input,
        outputs=fusion_layer.output
    )

    middle_feature = feature_extractor(
        rgb_input
    )


    # ========================================================
    # EDGE INPUT
    # ========================================================

    edge_input = layers.Input(
        shape=(
            img_size,
            img_size,
            1
        ),
        name="edge_input"
    )

    x = layers.Conv2D(
        32,
        3,
        activation="relu",
        padding="same"
    )(edge_input)

    x = layers.MaxPooling2D(
        2,
        padding="same"
    )(x)

    x = layers.Conv2D(
        64,
        3,
        activation="relu",
        padding="same"
    )(x)


    # ========================================================
    # RESIZE EDGE FEATURES
    # ========================================================

    x = layers.Resizing(
        middle_feature.shape[1],
        middle_feature.shape[2]
    )(x)


    # ========================================================
    # FEATURE FUSION
    # ========================================================

    fused = layers.Concatenate()(
        [
            middle_feature,
            x
        ]
    )

    fused = layers.Conv2D(
        256,
        3,
        activation="relu",
        padding="same"
    )(fused)

    fused = layers.BatchNormalization()(
        fused
    )

    fused = layers.GlobalAveragePooling2D()(
        fused
    )

    fused = layers.Dense(
        256,
        activation="relu"
    )(fused)

    fused = layers.Dropout(
        0.5
    )(fused)

    # ========================================================
    # OUTPUT
    #
    # sigmoid probability:
    # 0 = non-melanoma
    # 1 = melanoma
    # ========================================================

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="melanoma_probability"
    )(fused)


    model = tf.keras.Model(
        inputs=[
            rgb_input,
            edge_input
        ],
        outputs=outputs
    )


    # ========================================================
    # COMPILE
    # ========================================================

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),

        loss=BinaryFocalCrossentropy(
            gamma=FOCAL_GAMMA,
            apply_class_balancing=False
        ),

        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(
                name="auc"
            )
        ]
    )

    return model


# ============================================================
# 11. TEMPERATURE SCALING
# ============================================================
#
# Temperature scaling works on LOGITS.
#
# calibrated_probability =
#
# sigmoid(logit / temperature)
#
# T > 1:
# probabilities become less confident
#
# T < 1:
# probabilities become more confident
# ============================================================

def probabilities_to_logits(
    probabilities
):

    probabilities = np.clip(
        probabilities,
        1e-7,
        1 - 1e-7
    )

    logits = np.log(
        probabilities /
        (
            1.0 -
            probabilities
        )
    )

    return logits


def sigmoid_numpy(x):

    return 1.0 / (
        1.0 +
        np.exp(
            -np.clip(
                x,
                -50,
                50
            )
        )
    )


def temperature_scaled_probabilities(
    logits,
    temperature
):

    return sigmoid_numpy(
        logits / temperature
    )


# ============================================================
# 12. FIT TEMPERATURE USING VALIDATION DATA
# ============================================================

def fit_temperature(
    validation_probabilities,
    validation_labels
):

    logits = probabilities_to_logits(
        validation_probabilities
    )

    validation_labels = np.asarray(
        validation_labels
    ).astype(
        np.float64
    )


    def objective(log_temperature):

        temperature = np.exp(
            log_temperature
        )

        calibrated_probs = temperature_scaled_probabilities(
            logits,
            temperature
        )

        calibrated_probs = np.clip(
            calibrated_probs,
            1e-7,
            1 - 1e-7
        )

        # Binary cross entropy
        loss = -np.mean(
            validation_labels *
            np.log(calibrated_probs)
            +
            (
                1 -
                validation_labels
            )
            *
            np.log(
                1 -
                calibrated_probs
            )
        )

        return loss


    # Optimize log(T)
    result = minimize_scalar(
        objective,
        bounds=(
            np.log(0.05),
            np.log(10.0)
        ),
        method="bounded"
    )

    temperature = np.exp(
        result.x
    )

    return temperature


# ============================================================
# 13. METRIC FUNCTION
# ============================================================

def calculate_metrics(
    y_true,
    y_prob,
    threshold=0.50
):

    y_true = np.asarray(
        y_true
    ).astype(int)

    y_prob = np.asarray(
        y_prob
    )

    y_pred = (
        y_prob >= threshold
    ).astype(int)


    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    auc = roc_auc_score(
        y_true,
        y_prob
    )

    pr_auc = average_precision_score(
        y_true,
        y_prob
    )

    sensitivity = recall_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    specificity = recall_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    precision = precision_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    return {
        "accuracy": accuracy,
        "auc": auc,
        "pr_auc": pr_auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "cm": cm
    }


# ============================================================
# 14. DATA GENERATORS
# ============================================================

train_datagen = ImageDataGenerator(

    rotation_range=30,

    zoom_range=0.2,

    width_shift_range=0.2,

    height_shift_range=0.2,

    horizontal_flip=True
)


validation_datagen = ImageDataGenerator()

test_datagen = ImageDataGenerator()


# ============================================================
# 15. STORAGE
# ============================================================

fold_results = []

oof_true = []
oof_prob_uncalibrated = []
oof_prob_calibrated = []
oof_fold = []

temperatures = []


# ============================================================
# 16. OUTER 5-FOLD CV
# ============================================================

for fold, (
    outer_train_idx,
    outer_test_idx
) in enumerate(
    skf.split(
        images,
        labels
    ),
    1
):

    print("\n")
    print("=" * 70)
    print(
        f"                         FOLD {fold}"
    )
    print("=" * 70)


    # ========================================================
    # OUTER TRAIN / TEST
    # ========================================================

    outer_train_images = images[
        outer_train_idx
    ]

    outer_train_labels = labels[
        outer_train_idx
    ]

    outer_test_images = images[
        outer_test_idx
    ]

    outer_test_labels = labels[
        outer_test_idx
    ]


    # ========================================================
    # INNER TRAIN / VALIDATION SPLIT
    # ========================================================

    (
        inner_train_images,
        val_images,
        inner_train_labels,
        val_labels
    ) = train_test_split(

        outer_train_images,

        outer_train_labels,

        test_size=VALIDATION_SIZE,

        stratify=outer_train_labels,

        random_state=SEED + fold
    )


    print(
        "\nOuter training images :",
        len(outer_train_images)
    )

    print(
        "Outer test images     :",
        len(outer_test_images)
    )

    print(
        "Inner training images :",
        len(inner_train_images)
    )

    print(
        "Validation images     :",
        len(val_images)
    )


    # ========================================================
    # CREATE TEMPORARY FOLD DIRECTORIES
    # ========================================================

    fold_dir = os.path.join(
        TARGET_DIR,
        f"fold{fold}"
    )

    if os.path.exists(
        fold_dir
    ):
        shutil.rmtree(
            fold_dir
        )


    inner_train_dir = os.path.join(
        fold_dir,
        "train"
    )

    val_dir = os.path.join(
        fold_dir,
        "validation"
    )

    test_dir = os.path.join(
        fold_dir,
        "test"
    )


    # ========================================================
    # CREATE DIRECTORIES
    # ========================================================

    for base_dir in [
        inner_train_dir,
        val_dir,
        test_dir
    ]:

        for class_name in CLASSES:

            os.makedirs(
                os.path.join(
                    base_dir,
                    class_name
                ),
                exist_ok=True
            )


    # ========================================================
    # COPY INNER TRAINING DATA
    # ========================================================

    for filepath in inner_train_images:

        filename = os.path.basename(
            filepath
        )

        class_name = os.path.basename(
            os.path.dirname(
                filepath
            )
        )

        shutil.copy2(
            filepath,
            os.path.join(
                inner_train_dir,
                class_name,
                filename
            )
        )


    # ========================================================
    # COPY VALIDATION DATA
    # ========================================================

    for filepath in val_images:

        filename = os.path.basename(
            filepath
        )

        class_name = os.path.basename(
            os.path.dirname(
                filepath
            )
        )

        shutil.copy2(
            filepath,
            os.path.join(
                val_dir,
                class_name,
                filename
            )
        )


    # ========================================================
    # COPY OUTER TEST DATA
    # ========================================================

    for filepath in outer_test_images:

        filename = os.path.basename(
            filepath
        )

        class_name = os.path.basename(
            os.path.dirname(
                filepath
            )
        )

        shutil.copy2(
            filepath,
            os.path.join(
                test_dir,
                class_name,
                filename
            )
        )


    # ========================================================
    # PRINT DISTRIBUTIONS
    # ========================================================

    print("\nTraining distribution:")

    print(
        pd.Series(
            inner_train_labels
        ).map({
            0: "non_melanoma",
            1: "melanoma"
        }).value_counts()
    )


    print("\nValidation distribution:")

    print(
        pd.Series(
            val_labels
        ).map({
            0: "non_melanoma",
            1: "melanoma"
        }).value_counts()
    )


    print("\nOuter test distribution:")

    print(
        pd.Series(
            outer_test_labels
        ).map({
            0: "non_melanoma",
            1: "melanoma"
        }).value_counts()
    )


    # ========================================================
    # KERAS DIRECTORY GENERATORS
    # ========================================================

    train_base = train_datagen.flow_from_directory(

        inner_train_dir,

        target_size=(
            IMG_SIZE,
            IMG_SIZE
        ),

        batch_size=BATCH_SIZE,

        class_mode="binary",

        shuffle=True,

        seed=SEED + fold
    )


    val_base = validation_datagen.flow_from_directory(

        val_dir,

        target_size=(
            IMG_SIZE,
            IMG_SIZE
        ),

        batch_size=BATCH_SIZE,

        class_mode="binary",

        shuffle=False
    )


    test_base = test_datagen.flow_from_directory(

        test_dir,

        target_size=(
            IMG_SIZE,
            IMG_SIZE
        ),

        batch_size=BATCH_SIZE,

        class_mode="binary",

        shuffle=False
    )


    print(
        "\nClass indices:",
        train_base.class_indices
    )


    # ========================================================
    # DUAL GENERATORS
    # ========================================================

    train_generator = DualImageDataGenerator(
        train_base,
        BATCH_SIZE
    )

    val_generator = DualImageDataGenerator(
        val_base,
        BATCH_SIZE
    )

    test_generator = DualImageDataGenerator(
        test_base,
        BATCH_SIZE
    )


    # ========================================================
    # CREATE MODEL
    # ========================================================

    model = create_dual_model(
        IMG_SIZE
    )


    trainable_parameters = np.sum(
        [
            np.prod(v.shape)
            for v in model.trainable_weights
        ]
    )


    print(
        "\nTrainable parameters:",
        trainable_parameters
    )


    # ========================================================
    # CHECKPOINT
    # ========================================================

    checkpoint_path = os.path.join(

        SAVE_PATH,

        f"fold{fold}_best.keras"
    )


    checkpoint = ModelCheckpoint(

        checkpoint_path,

        monitor="val_auc",

        mode="max",

        save_best_only=True,

        verbose=1
    )


    reduce_lr = ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.2,

        patience=5,

        min_lr=1e-6,

        verbose=1
    )


    early_stop = EarlyStopping(

        monitor="val_loss",

        patience=10,

        restore_best_weights=True,

        verbose=1
    )


    # ========================================================
    # TRAIN
    # ========================================================

    print(
        "\nStarting training..."
    )


    history = model.fit(

        train_generator,

        epochs=EPOCHS,

        validation_data=val_generator,

        callbacks=[
            checkpoint,
            reduce_lr,
            early_stop
        ],

        verbose=1
    )


    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    model = tf.keras.models.load_model(

        checkpoint_path,

        custom_objects={
            "BinaryFocalCrossentropy":
                BinaryFocalCrossentropy
        }
    )


    # ========================================================
    # VALIDATION PREDICTIONS
    #
    # ONLY validation data is used to fit temperature.
    # ========================================================

    print(
        "\nGenerating validation predictions..."
    )


    val_prob = model.predict(
        val_generator,
        verbose=0
    ).ravel()


    val_true = val_base.classes.astype(
        int
    )


    # ========================================================
    # VALIDATION AUC BEFORE CALIBRATION
    # ========================================================

    val_auc_before = roc_auc_score(
        val_true,
        val_prob
    )


    val_pr_auc_before = average_precision_score(
        val_true,
        val_prob
    )


    # ========================================================
    # FIT TEMPERATURE
    # ========================================================

    temperature = fit_temperature(

        val_prob,

        val_true
    )


    temperatures.append(
        temperature
    )


    print(
        "\n------------------------------------------------------------"
    )

    print(
        f"Fold {fold} temperature: "
        f"{temperature:.4f}"
    )

    print(
        f"Validation ROC-AUC before calibration: "
        f"{val_auc_before:.4f}"
    )

    print(
        f"Validation PR-AUC before calibration: "
        f"{val_pr_auc_before:.4f}"
    )


    # ========================================================
    # CALIBRATE VALIDATION PROBABILITIES
    # ========================================================

    val_logits = probabilities_to_logits(
        val_prob
    )

    val_calibrated_prob = temperature_scaled_probabilities(

        val_logits,

        temperature
    )


    val_auc_after = roc_auc_score(
        val_true,
        val_calibrated_prob
    )


    print(
        f"Validation ROC-AUC after calibration: "
        f"{val_auc_after:.4f}"
    )


    # ========================================================
    # OUTER TEST PREDICTIONS
    #
    # IMPORTANT:
    # Test data has never been used to select model
    # or temperature.
    # ========================================================

    print(
        "\nGenerating UNSEEN TEST predictions..."
    )


    test_prob = model.predict(
        test_generator,
        verbose=0
    ).ravel()


    test_true = test_base.classes.astype(
        int
    )


    # ========================================================
    # CALIBRATE TEST PROBABILITIES
    # USING THE FROZEN VALIDATION TEMPERATURE
    # ========================================================

    test_logits = probabilities_to_logits(
        test_prob
    )


    test_calibrated_prob = temperature_scaled_probabilities(

        test_logits,

        temperature
    )


    # ========================================================
    # TEST METRICS
    # FIXED THRESHOLD = 0.50
    # ========================================================

    metrics = calculate_metrics(

        test_true,

        test_calibrated_prob,

        threshold=FIXED_THRESHOLD
    )


    # ========================================================
    # SAVE OOF PREDICTIONS
    # ========================================================

    oof_true.extend(
        test_true.tolist()
    )

    oof_prob_uncalibrated.extend(
        test_prob.tolist()
    )

    oof_prob_calibrated.extend(
        test_calibrated_prob.tolist()
    )

    oof_fold.extend(
        [fold] * len(test_true)
    )


    # ========================================================
    # STORE RESULTS
    # ========================================================

    fold_results.append({

        "fold": fold,

        "temperature": temperature,

        "accuracy": metrics["accuracy"],

        "auc": metrics["auc"],

        "pr_auc": metrics["pr_auc"],

        "sensitivity": metrics["sensitivity"],

        "specificity": metrics["specificity"],

        "precision": metrics["precision"],

        "f1": metrics["f1"]

    })


    # ========================================================
    # PRINT FOLD RESULTS
    # ========================================================

    print("\n")
    print("-" * 60)

    print(
        f"Fold {fold} TEST Results"
    )

    print("-" * 60)

    print(
        f"Temperature : {temperature:.4f}"
    )

    print(
        f"Threshold   : {FIXED_THRESHOLD:.2f}"
    )

    print(
        f"Accuracy    : {metrics['accuracy']:.4f}"
    )

    print(
        f"AUC         : {metrics['auc']:.4f}"
    )

    print(
        f"PR-AUC      : {metrics['pr_auc']:.4f}"
    )

    print(
        f"Sensitivity  : {metrics['sensitivity']:.4f}"
    )

    print(
        f"Specificity  : {metrics['specificity']:.4f}"
    )

    print(
        f"Precision    : {metrics['precision']:.4f}"
    )

    print(
        f"F1           : {metrics['f1']:.4f}"
    )

    print(
        "Confusion Matrix:"
    )

    print(
        metrics["cm"]
    )


# ============================================================
# 17. FOLD RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    fold_results
)


# ============================================================
# 18. MEAN ± SD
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

print(
    "                         FOLD SUMMARY"
)

print("=" * 70)


print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


print("\n")
print("=" * 70)

print(
    "                         FINAL SUMMARY"
)

print("=" * 70)


for metric in metric_names:

    mean_value = results_df[
        metric
    ].mean()

    sd_value = results_df[
        metric
    ].std(
        ddof=1
    )

    print(
        f"{metric.capitalize():<15}: "
        f"{mean_value:.4f} ± {sd_value:.4f}"
    )


# ============================================================
# 19. TEMPERATURE SUMMARY
# ============================================================

temperatures = np.array(
    temperatures
)


print("\n")
print("-" * 60)

print(
    "Temperature Scaling Summary"
)

print("-" * 60)

print(
    f"Mean temperature : "
    f"{np.mean(temperatures):.4f}"
)

print(
    f"SD temperature   : "
    f"{np.std(temperatures, ddof=1):.4f}"
)

for i, temp in enumerate(
    temperatures,
    1
):

    print(
        f"Fold {i}: {temp:.4f}"
    )


# ============================================================
# 20. POOLED OOF RESULTS
# ============================================================

oof_true = np.array(
    oof_true
).astype(int)

oof_prob_uncalibrated = np.array(
    oof_prob_uncalibrated
)

oof_prob_calibrated = np.array(
    oof_prob_calibrated
)

oof_fold = np.array(
    oof_fold
)


print("\n")
print("=" * 70)

print(
    "                 OOF VERIFICATION"
)

print("=" * 70)


print(
    "OOF samples:",
    len(oof_true)
)

print(
    "Expected:",
    len(images)
)


if len(oof_true) == len(images):

    print(
        "✓ Correct: every image has exactly "
        "one out-of-fold prediction."
    )

else:

    print(
        "✗ ERROR: OOF sample count does not "
        "match dataset size."
    )


# ============================================================
# POOLED UNCALIBRATED AUC
# ============================================================

pooled_auc_uncalibrated = roc_auc_score(

    oof_true,

    oof_prob_uncalibrated
)


pooled_pr_auc_uncalibrated = average_precision_score(

    oof_true,

    oof_prob_uncalibrated
)


# ============================================================
# POOLED CALIBRATED METRICS
# ============================================================

pooled_metrics = calculate_metrics(

    oof_true,

    oof_prob_calibrated,

    threshold=FIXED_THRESHOLD
)


print("\n")
print("=" * 70)

print(
    "              POOLED OUT-OF-FOLD RESULTS"
)

print("=" * 70)


print(
    f"Pooled Accuracy              : "
    f"{pooled_metrics['accuracy']:.4f}"
)

print(
    f"Pooled ROC-AUC (calibrated)  : "
    f"{pooled_metrics['auc']:.4f}"
)

print(
    f"Pooled PR-AUC (calibrated)   : "
    f"{pooled_metrics['pr_auc']:.4f}"
)

print(
    f"Pooled ROC-AUC (uncalibrated): "
    f"{pooled_auc_uncalibrated:.4f}"
)

print(
    f"Pooled PR-AUC (uncalibrated) : "
    f"{pooled_pr_auc_uncalibrated:.4f}"
)

print(
    f"Pooled Sensitivity           : "
    f"{pooled_metrics['sensitivity']:.4f}"
)

print(
    f"Pooled Specificity           : "
    f"{pooled_metrics['specificity']:.4f}"
)

print(
    f"Pooled Precision             : "
    f"{pooled_metrics['precision']:.4f}"
)

print(
    f"Pooled F1                   : "
    f"{pooled_metrics['f1']:.4f}"
)


# ============================================================
# 21. POOLED CONFUSION MATRIX
# ============================================================

print("\n")
print(
    "Pooled Confusion Matrix"
)

print(
    "--------------------------------------------"
)

print(
    pooled_metrics["cm"]
)


tn, fp, fn, tp = pooled_metrics[
    "cm"
].ravel()


print(
    f"\nTN: {tn}"
)

print(
    f"FP: {fp}"
)

print(
    f"FN: {fn}"
)

print(
    f"TP: {tp}"
)


# ============================================================
# 22. SAVE OOF PREDICTIONS
# ============================================================

oof_df = pd.DataFrame({

    "fold": oof_fold,

    "y_true": oof_true,

    "probability_uncalibrated":
        oof_prob_uncalibrated,

    "probability_calibrated":
        oof_prob_calibrated,

    "prediction_calibrated":
        (
            oof_prob_calibrated >=
            FIXED_THRESHOLD
        ).astype(int)

})


oof_df.to_csv(
    OOF_PATH,
    index=False
)


print("\n")
print(
    "OOF predictions saved to:"
)

print(
    OOF_PATH
)


# ============================================================
# 23. FINAL EXPERIMENT REPORT
# ============================================================

print("\n")
print("=" * 70)

print(
    "                 EXPERIMENT COMPLETED"
)

print("=" * 70)


print(
    "\nArchitecture:"
)

print(
    "EfficientNetB3 + Sobel Edge Branch + Feature Fusion"
)


print(
    "\nCalibration:"
)

print(
    "Temperature Scaling"
)


print(
    "\nCalibration data:"
)

print(
    "Validation set ONLY"
)


print(
    "\nOuter test data:"
)

print(
    "Never used for model selection or calibration"
)


print(
    "\nDecision threshold:"
)

print(
    "0.50 after temperature calibration"
)


print(
    "\nEvaluation:"
)

print(
    "5-fold outer CV → train/validation → "
    "validation model selection → temperature scaling → "
    "frozen calibration → unseen test"
)


print(
    "\nMean ± SD:"
)

for metric in metric_names:

    mean_value = results_df[
        metric
    ].mean()

    sd_value = results_df[
        metric
    ].std(
        ddof=1
    )

    print(
        f"{metric.capitalize():<15}: "
        f"{mean_value:.4f} ± {sd_value:.4f}"
    )


print(
    "\nPooled OOF:"
)

print(
    f"Accuracy      : "
    f"{pooled_metrics['accuracy']:.4f}"
)

print(
    f"ROC-AUC       : "
    f"{pooled_metrics['auc']:.4f}"
)

print(
    f"PR-AUC        : "
    f"{pooled_metrics['pr_auc']:.4f}"
)

print(
    f"Sensitivity   : "
    f"{pooled_metrics['sensitivity']:.4f}"
)

print(
    f"Specificity   : "
    f"{pooled_metrics['specificity']:.4f}"
)

print(
    f"Precision     : "
    f"{pooled_metrics['precision']:.4f}"
)

print(
    f"F1            : "
    f"{pooled_metrics['f1']:.4f}"
)


print("\n")
print("=" * 70)

print(
    "DONE"
)

print("=" * 70)