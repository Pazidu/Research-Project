# ============================================================
# UMCG CLINICAL MELANOMA CLASSIFICATION
#
# NEXT EXPERIMENT
#
# 5-FOLD OUTER CV
#     -> TRAIN / VALIDATION
#     -> VALIDATION MODEL SELECTION
#     -> VALIDATION THRESHOLD SELECTION
#     -> FROZEN MODEL + FROZEN THRESHOLD
#     -> UNSEEN OUTER TEST
#     -> MEAN ± SD
#     -> CORRECT POOLED OOF RESULTS
#     -> ROC / PR CURVES
#
# Architecture:
#     EfficientNetB3 RGB branch
#             +
#        Sobel Edge branch
#             +
#          Fusion
#
# Loss:
#     Binary Focal Crossentropy
#
# ============================================================


# ============================================================
# 1. MOUNT GOOGLE DRIVE
# ============================================================

from google.colab import drive
drive.mount('/content/drive')


# ============================================================
# 2. IMPORTS
# ============================================================

import os
import shutil
import random

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    precision_recall_curve
)

from tensorflow.keras import layers

from tensorflow.keras.applications import EfficientNetB3

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    ReduceLROnPlateau,
    EarlyStopping
)

from tensorflow.keras.applications.efficientnet import preprocess_input

from tensorflow.keras.losses import BinaryFocalCrossentropy


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow version:", tf.__version__)


# ============================================================
# 4. PARAMETERS
# ============================================================

IMG_SIZE = 188

BATCH_SIZE = 16

EPOCHS = 100

LEARNING_RATE = 1e-4

OUTER_FOLDS = 5

# ------------------------------------------------------------
# Inner validation split
#
# Outer train = 136 images
#
# 80% -> training
# 20% -> validation
#
# ------------------------------------------------------------

VALIDATION_SIZE = 0.20

# ------------------------------------------------------------
# EfficientNet fusion layer
# ------------------------------------------------------------

FUSION_LAYER = "block6a_expand_activation"

# ------------------------------------------------------------
# Focal loss
# ------------------------------------------------------------

FOCAL_GAMMA = 2.0

# ------------------------------------------------------------
# Additional melanoma weighting
# ------------------------------------------------------------

MELANOMA_WEIGHT_MULTIPLIER = 1.5

# ------------------------------------------------------------
# Threshold candidates
#
# Dense threshold grid gives more precise threshold selection.
# ------------------------------------------------------------

THRESHOLDS = np.round(
    np.arange(0.20, 0.81, 0.01),
    2
)

# ------------------------------------------------------------
# Clinical threshold strategy
#
# Select threshold that:
#
#   1. achieves validation sensitivity >= 80%
#   2. among those, highest specificity
#   3. F1 as tie-breaker
# ------------------------------------------------------------

TARGET_SENSITIVITY = 0.80


# ============================================================
# 5. PATHS
# ============================================================

SOURCE_DIR = "/content/drive/MyDrive/UMCG"

TARGET_DIR = "/content/drive/MyDrive/Colab Notebooks/kfolddata_next"

SAVE_PATH = "/content/drive/MyDrive/Models/clinical_dual_next"

os.makedirs(SAVE_PATH, exist_ok=True)

CLASSES = [
    "melanoma",
    "non_melanoma"
]


# ============================================================
# 6. COLLECT ORIGINAL DATA
# ============================================================

images = []

labels = []

for class_index, class_name in enumerate(CLASSES):

    class_dir = os.path.join(
        SOURCE_DIR,
        class_name
    )

    if not os.path.exists(class_dir):

        raise FileNotFoundError(
            f"Class directory not found: {class_dir}"
        )

    for image_name in sorted(os.listdir(class_dir)):

        image_path = os.path.join(
            class_dir,
            image_name
        )

        if os.path.isfile(image_path):

            images.append(image_path)

            labels.append(class_index)


images = np.array(images)

labels = np.array(labels)


print("\n============================================================")
print("DATASET")
print("============================================================")

print("Total images:", len(images))

print(
    "Melanoma:",
    np.sum(labels == 0)
)

print(
    "Non-melanoma:",
    np.sum(labels == 1)
)


# ============================================================
# 7. CREATE OUTER 5-FOLD SPLITS
# ============================================================

skf = StratifiedKFold(
    n_splits=OUTER_FOLDS,
    shuffle=True,
    random_state=SEED
)


# ============================================================
# 8. REMOVE OLD GENERATED FOLD DATA
# ============================================================

if os.path.exists(TARGET_DIR):

    shutil.rmtree(TARGET_DIR)


os.makedirs(TARGET_DIR)


# ============================================================
# 9. CREATE OUTER FOLD DATASETS
# ============================================================

print("\nCreating outer folds...")


for fold, (train_idx, test_idx) in enumerate(
    skf.split(images, labels),
    1
):

    fold_dir = os.path.join(
        TARGET_DIR,
        f"fold{fold}"
    )

    train_dir = os.path.join(
        fold_dir,
        "outer_train"
    )

    test_dir = os.path.join(
        fold_dir,
        "test"
    )

    os.makedirs(train_dir, exist_ok=True)

    os.makedirs(test_dir, exist_ok=True)


    # --------------------------------------------------------
    # Outer training data
    # --------------------------------------------------------

    for index in train_idx:

        source = images[index]

        class_name = CLASSES[labels[index]]

        destination_dir = os.path.join(
            train_dir,
            class_name
        )

        os.makedirs(
            destination_dir,
            exist_ok=True
        )

        shutil.copy2(
            source,
            destination_dir
        )


    # --------------------------------------------------------
    # Completely unseen outer test data
    # --------------------------------------------------------

    for index in test_idx:

        source = images[index]

        class_name = CLASSES[labels[index]]

        destination_dir = os.path.join(
            test_dir,
            class_name
        )

        os.makedirs(
            destination_dir,
            exist_ok=True
        )

        shutil.copy2(
            source,
            destination_dir
        )


print("Outer folds created.")


# ============================================================
# 10. EDGE MAP FUNCTION
# ============================================================

def add_edge_map(image):

    image = tf.cast(
        image,
        tf.float32
    )

    image = preprocess_input(
        image
    )

    image_exp = tf.expand_dims(
        image,
        axis=0
    )

    gray = tf.image.rgb_to_grayscale(
        image_exp
    )

    sobel = tf.image.sobel_edges(
        gray
    )

    edge = tf.sqrt(
        tf.reduce_sum(
            tf.square(sobel),
            axis=-1
        )
    )[0]

    edge = edge / (
        tf.reduce_max(edge) + 1e-6
    )

    return image, edge


# ============================================================
# 11. DUAL IMAGE DATA GENERATOR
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

        y_batch = y_batch.reshape(
            -1,
            1
        )

        x_rgb = np.zeros_like(
            x_batch,
            dtype=np.float32
        )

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

            rgb, edge = add_edge_map(
                x_batch[i]
            )

            x_rgb[i] = rgb.numpy()

            x_edge[
                i,
                :,
                :,
                0
            ] = edge.numpy()[
                :,
                :,
                0
            ]


        return (
            x_rgb,
            x_edge
        ), y_batch


    def on_epoch_end(self):

        if hasattr(
            self.generator,
            "on_epoch_end"
        ):

            self.generator.on_epoch_end()


# ============================================================
# 12. CREATE MODEL
# ============================================================

def create_dual_model(
    img_size
):

    # ========================================================
    # RGB BRANCH
    # ========================================================

    rgb_input = layers.Input(
        shape=(
            img_size,
            img_size,
            3
        ),
        name="rgb_input"
    )


    base_model = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_tensor=rgb_input
    )


    # --------------------------------------------------------
    # Freeze EfficientNet initially
    # --------------------------------------------------------

    base_model.trainable = False


    # --------------------------------------------------------
    # Fine-tune last 20 layers
    # --------------------------------------------------------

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
    # EDGE BRANCH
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

    target_h = int(
        middle_feature.shape[1]
    )

    target_w = int(
        middle_feature.shape[2]
    )


    x = layers.Resizing(
        target_h,
        target_w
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


    outputs = layers.Dense(
        1,
        activation="sigmoid"
    )(fused)


    # ========================================================
    # FINAL MODEL
    # ========================================================

    model = tf.keras.Model(
        inputs=[
            rgb_input,
            edge_input
        ],
        outputs=outputs
    )


    # ========================================================
    # FOCAL LOSS
    # ========================================================

    loss = BinaryFocalCrossentropy(
        gamma=FOCAL_GAMMA,
        apply_class_balancing=False
    )


    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),

        loss=loss,

        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(
                name="auc"
            )
        ]
    )


    return model


# ============================================================
# 13. IMAGE GENERATORS
# ============================================================

train_gen_base = ImageDataGenerator(

    rotation_range=30,

    zoom_range=0.2,

    width_shift_range=0.2,

    height_shift_range=0.2,

    horizontal_flip=True
)


validation_test_gen = ImageDataGenerator()


# ============================================================
# 14. STORAGE
# ============================================================

fold_results = []

all_oof_true = []

all_oof_prob = []

all_oof_pred = []

all_oof_fold = []

selected_thresholds = []


# ============================================================
# 15. OUTER 5-FOLD EXPERIMENT
# ============================================================

for fold in range(
    1,
    OUTER_FOLDS + 1
):


    print("\n")
    print("=" * 70)

    print(
        f"                    OUTER FOLD {fold}"
    )

    print("=" * 70)


    # ========================================================
    # PATHS
    # ========================================================

    outer_train_dir = os.path.join(
        TARGET_DIR,
        f"fold{fold}",
        "outer_train"
    )


    test_dir = os.path.join(
        TARGET_DIR,
        f"fold{fold}",
        "test"
    )


    # ========================================================
    # CREATE TRAIN / VALIDATION SPLIT
    # ========================================================

    train_images = []

    train_labels = []


    for class_index, class_name in enumerate(
        CLASSES
    ):

        class_dir = os.path.join(
            outer_train_dir,
            class_name
        )


        for image_name in sorted(
            os.listdir(class_dir)
        ):

            image_path = os.path.join(
                class_dir,
                image_name
            )

            train_images.append(
                image_path
            )

            train_labels.append(
                class_index
            )


    train_images = np.array(
        train_images
    )

    train_labels = np.array(
        train_labels
    )


    inner_train_images, validation_images, \
    inner_train_labels, validation_labels = train_test_split(

        train_images,

        train_labels,

        test_size=VALIDATION_SIZE,

        stratify=train_labels,

        random_state=SEED
    )


    # ========================================================
    # CREATE TEMPORARY TRAIN / VALIDATION DIRECTORIES
    # ========================================================

    fold_work_dir = os.path.join(
        TARGET_DIR,
        f"fold{fold}",
        "working"
    )


    inner_train_dir = os.path.join(
        fold_work_dir,
        "train"
    )


    validation_dir = os.path.join(
        fold_work_dir,
        "validation"
    )


    if os.path.exists(
        fold_work_dir
    ):

        shutil.rmtree(
            fold_work_dir
        )


    os.makedirs(
        inner_train_dir
    )

    os.makedirs(
        validation_dir
    )


    # --------------------------------------------------------
    # Copy training images
    # --------------------------------------------------------

    for path, label in zip(
        inner_train_images,
        inner_train_labels
    ):

        class_name = CLASSES[label]

        destination = os.path.join(
            inner_train_dir,
            class_name
        )

        os.makedirs(
            destination,
            exist_ok=True
        )

        shutil.copy2(
            path,
            destination
        )


    # --------------------------------------------------------
    # Copy validation images
    # --------------------------------------------------------

    for path, label in zip(
        validation_images,
        validation_labels
    ):

        class_name = CLASSES[label]

        destination = os.path.join(
            validation_dir,
            class_name
        )

        os.makedirs(
            destination,
            exist_ok=True
        )

        shutil.copy2(
            path,
            destination
        )


    # ========================================================
    # GENERATORS
    # ========================================================

    train_set_base = train_gen_base.flow_from_directory(

        inner_train_dir,

        target_size=(
            IMG_SIZE,
            IMG_SIZE
        ),

        batch_size=BATCH_SIZE,

        class_mode="binary",

        shuffle=True,

        seed=SEED
    )


    validation_set_base = validation_test_gen.flow_from_directory(

        validation_dir,

        target_size=(
            IMG_SIZE,
            IMG_SIZE
        ),

        batch_size=BATCH_SIZE,

        class_mode="binary",

        shuffle=False
    )


    test_set_base = validation_test_gen.flow_from_directory(

        test_dir,

        target_size=(
            IMG_SIZE,
            IMG_SIZE
        ),

        batch_size=BATCH_SIZE,

        class_mode="binary",

        shuffle=False
    )


    train_set = DualImageDataGenerator(
        train_set_base,
        BATCH_SIZE
    )


    validation_set = DualImageDataGenerator(
        validation_set_base,
        BATCH_SIZE
    )


    test_set = DualImageDataGenerator(
        test_set_base,
        BATCH_SIZE
    )


    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    class_weight_values = compute_class_weight(

        class_weight="balanced",

        classes=np.unique(
            train_labels
        ),

        y=train_labels
    )


    class_weight_dict = {

        i: float(weight)

        for i, weight
        in enumerate(
            class_weight_values
        )
    }


    # --------------------------------------------------------
    # Boost melanoma class
    #
    # class 0 = melanoma
    # --------------------------------------------------------

    class_weight_dict[0] *= (
        MELANOMA_WEIGHT_MULTIPLIER
    )


    print(
        "\nClass weights:",
        class_weight_dict
    )


    # ========================================================
    # CREATE MODEL
    # ========================================================

    model = create_dual_model(
        IMG_SIZE
    )


    # ========================================================
    # CHECKPOINT
    #
    # IMPORTANT:
    #
    # We use validation AUC.
    #
    # OUTER TEST IS NEVER USED HERE.
    # ========================================================

    checkpoint_path = os.path.join(

        SAVE_PATH,

        f"best_fold{fold}_{FUSION_LAYER}.keras"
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
        "\nTraining Fold",
        fold
    )


    history = model.fit(

        train_set,

        epochs=EPOCHS,

        validation_data=validation_set,

        class_weight=class_weight_dict,

        callbacks=[
            checkpoint,
            reduce_lr,
            early_stop
        ],

        verbose=1
    )


    # ========================================================
    # LOAD BEST VALIDATION MODEL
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
    # IMPORTANT:
    #
    # Threshold is selected ONLY here.
    # ========================================================

    validation_prob = model.predict(

        validation_set,

        steps=len(validation_set),

        verbose=0
    ).ravel()


    validation_true = (
        validation_set_base.classes
    )


    # ========================================================
    # VALIDATION AUC
    # ========================================================

    validation_auc = roc_auc_score(

        validation_true,

        validation_prob
    )


    # ========================================================
    # SELECT VALIDATION THRESHOLD
    #
    # Requirement:
    #
    # sensitivity >= 80%
    #
    # Then:
    # highest specificity
    # Then:
    # highest F1
    # ========================================================

    threshold_candidates = []


    for threshold in THRESHOLDS:

        validation_pred = (
            validation_prob >= threshold
        ).astype(int)


        # ----------------------------------------------------
        # IMPORTANT:
        #
        # Class 0 = melanoma
        #
        # We calculate melanoma as positive class.
        # ----------------------------------------------------

        sensitivity = recall_score(

            validation_true,

            validation_pred,

            pos_label=0,

            zero_division=0
        )


        specificity = recall_score(

            validation_true,

            validation_pred,

            pos_label=1,

            zero_division=0
        )


        precision = precision_score(

            validation_true,

            validation_pred,

            pos_label=0,

            zero_division=0
        )


        f1 = f1_score(

            validation_true,

            validation_pred,

            pos_label=0,

            zero_division=0
        )


        threshold_candidates.append({

            "threshold":
                threshold,

            "sensitivity":
                sensitivity,

            "specificity":
                specificity,

            "precision":
                precision,

            "f1":
                f1
        })


    valid_thresholds = [

        row

        for row
        in threshold_candidates

        if row["sensitivity"]
        >= TARGET_SENSITIVITY
    ]


    # --------------------------------------------------------
    # If no threshold reaches 80% sensitivity,
    # select threshold with highest sensitivity.
    # --------------------------------------------------------

    if len(valid_thresholds) == 0:

        selected_row = max(

            threshold_candidates,

            key=lambda x: (
                x["sensitivity"],
                x["specificity"],
                x["f1"]
            )
        )

        print(
            "\nWARNING:"
            " No validation threshold reached "
            "80% sensitivity."
        )

    else:

        selected_row = max(

            valid_thresholds,

            key=lambda x: (
                x["specificity"],
                x["f1"],
                x["sensitivity"]
            )
        )


    selected_threshold = float(
        selected_row["threshold"]
    )


    selected_thresholds.append(
        selected_threshold
    )


    print("\n--------------------------------------------")

    print(
        f"Fold {fold} Validation Results"
    )

    print("--------------------------------------------")

    print(
        f"Validation AUC       : "
        f"{validation_auc:.4f}"
    )

    print(
        f"Selected Threshold   : "
        f"{selected_threshold:.2f}"
    )

    print(
        f"Validation Sensitivity: "
        f"{selected_row['sensitivity']:.4f}"
    )

    print(
        f"Validation Specificity: "
        f"{selected_row['specificity']:.4f}"
    )

    print(
        f"Validation F1         : "
        f"{selected_row['f1']:.4f}"
    )


    # ========================================================
    # OUTER TEST PREDICTIONS
    #
    # THE MODEL AND THRESHOLD ARE NOW FROZEN.
    # ========================================================

    test_prob = model.predict(

        test_set,

        steps=len(test_set),

        verbose=0
    ).ravel()


    test_true = (
        test_set_base.classes
    )


    # ========================================================
    # TEST AUC
    #
    # AUC uses raw probabilities.
    # ========================================================

    test_auc = roc_auc_score(

        test_true,

        test_prob
    )


    # ========================================================
    # TEST CLASSIFICATION
    # ========================================================

    test_pred = (

        test_prob >= selected_threshold

    ).astype(int)


    # ========================================================
    # CONFUSION MATRIX
    #
    # Labels:
    #
    # 1 = non-melanoma
    # 0 = melanoma
    #
    # sklearn confusion matrix:
    #
    # [[TN, FP],
    #  [FN, TP]]
    #
    # because we explicitly arrange labels [1, 0].
    # ========================================================

    tn, fp, fn, tp = confusion_matrix(

        test_true,

        test_pred,

        labels=[1, 0]

    ).ravel()


    # ========================================================
    # TEST METRICS
    # ========================================================

    test_accuracy = accuracy_score(

        test_true,

        test_pred
    )


    test_sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )


    test_specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )


    test_precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )


    test_f1 = f1_score(

        test_true,

        test_pred,

        pos_label=0,

        zero_division=0
    )


    # ========================================================
    # SAVE OOF PREDICTIONS
    #
    # These are predictions from models that NEVER trained
    # on the corresponding outer test images.
    # ========================================================

    all_oof_true.extend(
        test_true.tolist()
    )

    all_oof_prob.extend(
        test_prob.tolist()
    )

    all_oof_pred.extend(
        test_pred.tolist()
    )

    all_oof_fold.extend(
        [fold] * len(test_true)
    )


    # ========================================================
    # STORE FOLD RESULTS
    # ========================================================

    fold_results.append({

        "fold":
            fold,

        "threshold":
            selected_threshold,

        "accuracy":
            test_accuracy,

        "auc":
            test_auc,

        "sensitivity":
            test_sensitivity,

        "specificity":
            test_specificity,

        "precision":
            test_precision,

        "f1":
            test_f1,

        "tn":
            tn,

        "fp":
            fp,

        "fn":
            fn,

        "tp":
            tp
    })


    # ========================================================
    # PRINT TEST RESULTS
    # ========================================================

    print("\n--------------------------------------------")

    print(
        f"Fold {fold} TEST Results"
    )

    print("--------------------------------------------")

    print(
        f"Threshold   : "
        f"{selected_threshold:.2f}"
    )

    print(
        f"Accuracy    : "
        f"{test_accuracy:.4f}"
    )

    print(
        f"AUC         : "
        f"{test_auc:.4f}"
    )

    print(
        f"Sensitivity  : "
        f"{test_sensitivity:.4f}"
    )

    print(
        f"Specificity  : "
        f"{test_specificity:.4f}"
    )

    print(
        f"Precision    : "
        f"{test_precision:.4f}"
    )

    print(
        f"F1           : "
        f"{test_f1:.4f}"
    )

    print(
        f"Confusion Matrix -> "
        f"TN:{tn} "
        f"FP:{fp} "
        f"FN:{fn} "
        f"TP:{tp}"
    )


# ============================================================
# 16. CONVERT OOF ARRAYS
# ============================================================

all_oof_true = np.array(
    all_oof_true
)

all_oof_prob = np.array(
    all_oof_prob
)

all_oof_pred = np.array(
    all_oof_pred
)

all_oof_fold = np.array(
    all_oof_fold
)


# ============================================================
# 17. MEAN ± SD
# ============================================================

results_df = pd.DataFrame(
    fold_results
)


metric_names = [
    "accuracy",
    "auc",
    "sensitivity",
    "specificity",
    "precision",
    "f1"
]


print("\n")
print("=" * 70)

print(
    "                    FINAL SUMMARY"
)

print("=" * 70)


for metric in metric_names:

    mean_value = results_df[
        metric
    ].mean()

    std_value = results_df[
        metric
    ].std(
        ddof=1
    )

    print(
        f"{metric.capitalize():<15}: "
        f"{mean_value:.4f} ± {std_value:.4f}"
    )


# ============================================================
# 18. THRESHOLD SUMMARY
# ============================================================

print("\n")
print("--------------------------------------------")

print(
    "Validation-selected thresholds"
)

print("--------------------------------------------")


for row in fold_results:

    print(
        f"Fold {row['fold']}: "
        f"{row['threshold']:.2f}"
    )


print(
    f"\nMean threshold: "
    f"{np.mean(selected_thresholds):.2f}"
)


print(
    f"SD threshold  : "
    f"{np.std(selected_thresholds, ddof=1):.2f}"
)


# ============================================================
# 19. CORRECT POOLED OOF RESULTS
# ============================================================

print("\n")
print("=" * 70)

print(
    "              POOLED OUT-OF-FOLD RESULTS"
)

print("=" * 70)


# ------------------------------------------------------------
# IMPORTANT:
#
# AUC uses ALL OOF probabilities.
#
# It does NOT use thresholded predictions.
# ------------------------------------------------------------

pooled_auc = roc_auc_score(

    all_oof_true,

    all_oof_prob
)


pooled_pr_auc = average_precision_score(

    all_oof_true,

    all_oof_prob,

    pos_label=0
)


# ------------------------------------------------------------
# Pooled classification
#
# Each prediction already used its own fold's
# validation-selected frozen threshold.
#
# Therefore we do NOT apply the mean threshold here.
# ------------------------------------------------------------

pooled_accuracy = accuracy_score(

    all_oof_true,

    all_oof_pred
)


pooled_sensitivity = recall_score(

    all_oof_true,

    all_oof_pred,

    pos_label=0,

    zero_division=0
)


pooled_specificity = recall_score(

    all_oof_true,

    all_oof_pred,

    pos_label=1,

    zero_division=0
)


pooled_precision = precision_score(

    all_oof_true,

    all_oof_pred,

    pos_label=0,

    zero_division=0
)


pooled_f1 = f1_score(

    all_oof_true,

    all_oof_pred,

    pos_label=0,

    zero_division=0
)


pooled_tn, pooled_fp, \
pooled_fn, pooled_tp = confusion_matrix(

    all_oof_true,

    all_oof_pred,

    labels=[1, 0]

).ravel()


print(
    f"Pooled Accuracy    : "
    f"{pooled_accuracy:.4f}"
)


print(
    f"Pooled ROC-AUC     : "
    f"{pooled_auc:.4f}"
)


print(
    f"Pooled PR-AUC      : "
    f"{pooled_pr_auc:.4f}"
)


print(
    f"Pooled Sensitivity : "
    f"{pooled_sensitivity:.4f}"
)


print(
    f"Pooled Specificity : "
    f"{pooled_specificity:.4f}"
)


print(
    f"Pooled Precision   : "
    f"{pooled_precision:.4f}"
)


print(
    f"Pooled F1          : "
    f"{pooled_f1:.4f}"
)


print(
    f"Pooled Confusion Matrix -> "
    f"TN:{pooled_tn} "
    f"FP:{pooled_fp} "
    f"FN:{pooled_fn} "
    f"TP:{pooled_tp}"
)


# ============================================================
# 20. VERIFY NUMBER OF OOF SAMPLES
# ============================================================

print("\n")
print("--------------------------------------------")

print(
    "OOF verification"
)

print("--------------------------------------------")

print(
    "OOF samples:",
    len(all_oof_true)
)

print(
    "Expected:",
    len(images)
)


if len(all_oof_true) == len(images):

    print(
        "✓ Correct: every image has exactly "
        "one out-of-fold prediction."
    )

else:

    print(
        "WARNING: OOF sample count does not "
        "match original dataset."
    )


# ============================================================
# 21. FOLD SUMMARY TABLE
# ============================================================

print("\n")
print("=" * 70)

print(
    "                    FOLD SUMMARY"
)

print("=" * 70)


print(
    results_df[
        [
            "fold",
            "threshold",
            "accuracy",
            "auc",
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
# 22. SAVE RESULTS CSV
# ============================================================

results_csv_path = os.path.join(

    SAVE_PATH,

    "clinical_next_fold_results.csv"
)


results_df.to_csv(

    results_csv_path,

    index=False
)


# ============================================================
# 23. SAVE OOF PREDICTIONS
# ============================================================

oof_df = pd.DataFrame({

    "fold":
        all_oof_fold,

    "true_label":
        all_oof_true,

    "predicted_probability":
        all_oof_prob,

    "predicted_label":
        all_oof_pred

})


oof_csv_path = os.path.join(

    SAVE_PATH,

    "clinical_next_oof_predictions.csv"
)


oof_df.to_csv(

    oof_csv_path,

    index=False
)


# ============================================================
# 24. POOLED ROC CURVE
# ============================================================

fpr, tpr, roc_thresholds = roc_curve(

    all_oof_true,

    all_oof_prob,

    pos_label=0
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
    "True Positive Rate / Sensitivity"
)

plt.title(
    "Pooled Out-of-Fold ROC Curve"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.show()


# ============================================================
# 25. POOLED PRECISION-RECALL CURVE
# ============================================================

pr_precision, pr_recall, pr_thresholds = precision_recall_curve(

    all_oof_true,

    all_oof_prob,

    pos_label=0
)


plt.figure(
    figsize=(7, 6)
)


plt.plot(

    pr_recall,

    pr_precision,

    label=f"PR-AUC = {pooled_pr_auc:.4f}"
)


plt.xlabel(
    "Recall / Sensitivity"
)

plt.ylabel(
    "Precision"
)

plt.title(
    "Pooled Out-of-Fold Precision-Recall Curve"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.show()


# ============================================================
# 26. POOLED CONFUSION MATRIX
# ============================================================

cm = np.array([

    [pooled_tn, pooled_fp],

    [pooled_fn, pooled_tp]

])


plt.figure(
    figsize=(6, 5)
)


plt.imshow(
    cm
)


plt.xticks(
    [0, 1],
    [
        "Non-melanoma",
        "Melanoma"
    ]
)


plt.yticks(
    [0, 1],
    [
        "Non-melanoma",
        "Melanoma"
    ]
)


plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)

plt.title(
    "Pooled Out-of-Fold Confusion Matrix"
)


for i in range(2):

    for j in range(2):

        plt.text(

            j,

            i,

            str(cm[i, j]),

            ha="center",

            va="center"
        )


plt.colorbar()

plt.show()


# ============================================================
# 27. FINAL EXPERIMENT INFORMATION
# ============================================================

print("\n")
print("=" * 70)

print(
    "                  EXPERIMENT COMPLETED"
)

print("=" * 70)


print(
    """
Evaluation procedure:

5-fold outer cross-validation
        ↓
Outer training / outer test split
        ↓
Inner train / validation split
        ↓
Train EfficientNetB3 + Edge Branch
        ↓
Model selection using validation AUC
        ↓
Threshold selection using validation data
        ↓
Freeze model + threshold
        ↓
Unseen outer test evaluation
        ↓
Mean ± SD
        ↓
Correct pooled out-of-fold predictions
        ↓
Pooled ROC-AUC / PR-AUC
        ↓
ROC / PR / Confusion Matrix
"""
)


print(
    "The outer test sets were NOT used for:"
)

print(
    "  - model selection"
)

print(
    "  - epoch selection"
)

print(
    "  - threshold selection"
)

print(
    "  - hyperparameter selection"
)


print(
    "\nResults saved to:"
)

print(
    SAVE_PATH
)

print(
    "\nFold results:"
)

print(
    results_csv_path
)

print(
    "\nOOF predictions:"
)

print(
    oof_csv_path
)

print(
    "\nDone."
)