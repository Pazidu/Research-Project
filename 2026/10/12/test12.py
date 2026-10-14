# ============================================================
# UMCG MELANOMA DETECTION
# CLEAN 5-FOLD BASELINE
#
# EfficientNet-B3 + Channel Attention Module
#
# Dataset:
# /content/drive/MyDrive/UMCG
# ├── melanoma       -> 70 images
# └── non_melanoma   -> 100 images
#
# This ONE CELL:
# 1. Checks the original dataset
# 2. Creates stratified 5-fold outer splits
# 3. Creates 80/20 train-validation split inside each fold
# 4. Builds EfficientNet-B3 + CAM
# 5. Trains 100 epochs
# 6. Selects best model by validation accuracy
# 7. Evaluates unseen outer test at threshold 0.50
# 8. Calculates Accuracy/Sensitivity/Specificity/
#    Precision/F1/ROC-AUC/PR-AUC
# 9. Calculates 5-fold Mean ± SD
# 10. Calculates pooled OOF results
# 11. Saves models, splits, predictions, histories,
#     and results to Google Drive
# ============================================================


# ============================================================
# 1. MOUNT GOOGLE DRIVE
# ============================================================

from google.colab import drive
drive.mount("/content/drive")

# ============================================================
# 2. IMPORTS
# ============================================================

import os
import gc
import random
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split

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

from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# 3. SETTINGS
# ============================================================

SEED = 42
IMAGE_SIZE = 188
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.0001
NUM_FOLDS = 5

# ------------------------------------------------------------
# Controlled baseline choice.
#
# The paper says the number of fine-tuned convolutional
# layers was selected experimentally, but does not specify
# the exact number.
# ------------------------------------------------------------

FINE_TUNE_LAYERS = 50

# ------------------------------------------------------------
# Original dataset
# ------------------------------------------------------------

DATASET_PATH = ("/content/drive/MyDrive/UMCG")

# ------------------------------------------------------------
# Results directory
# ------------------------------------------------------------

RESULTS_PATH = os.path.join(
    DATASET_PATH,
    "CAM_Baseline_5Fold_Finetune50_Corrected"
)

os.makedirs(
    RESULTS_PATH,
    exist_ok=True
)


# ------------------------------------------------------------
# Fold split directory
# ------------------------------------------------------------

SPLIT_PATH = os.path.join(
    RESULTS_PATH,
    "splits"
)

os.makedirs(
    SPLIT_PATH,
    exist_ok=True
)


# ------------------------------------------------------------
# Model directory
# ------------------------------------------------------------

MODEL_PATH = os.path.join(
    RESULTS_PATH,
    "models"
)

os.makedirs(
    MODEL_PATH,
    exist_ok=True
)


# ============================================================
# 4. SET RANDOM SEEDS
# ============================================================

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)

np.random.seed(SEED)

tf.random.set_seed(SEED)


# ============================================================
# 5. CHECK GPU
# ============================================================

print("=" * 70)
print("ENVIRONMENT")
print("=" * 70)

print(
    "TensorFlow version:",
    tf.__version__
)

gpus = tf.config.list_physical_devices(
    "GPU"
)

print(
    "GPU devices:",
    gpus
)

if gpus:

    try:

        for gpu in gpus:

            tf.config.experimental.set_memory_growth(
                gpu,
                True
            )

    except Exception as e:

        print(
            "GPU memory-growth warning:",
            e
        )

else:

    print(
        "WARNING: No GPU detected."
    )


# ============================================================
# 6. DATASET PATHS
# ============================================================

MELANOMA_PATH = os.path.join(
    DATASET_PATH,
    "melanoma"
)

NON_MELANOMA_PATH = os.path.join(
    DATASET_PATH,
    "non_melanoma"
)


# ============================================================
# 7. CHECK DATASET
# ============================================================

print("\n")
print("=" * 70)
print("CHECKING ORIGINAL UMCG DATASET")
print("=" * 70)

print(
    "\nDataset:",
    DATASET_PATH
)

print(
    "Dataset exists:",
    os.path.exists(DATASET_PATH)
)

print(
    "Melanoma folder:",
    os.path.exists(MELANOMA_PATH)
)

print(
    "Non-melanoma folder:",
    os.path.exists(NON_MELANOMA_PATH)
)


if not os.path.exists(MELANOMA_PATH):

    raise FileNotFoundError(
        f"Melanoma folder not found:\n{MELANOMA_PATH}"
    )


if not os.path.exists(NON_MELANOMA_PATH):

    raise FileNotFoundError(
        f"Non-melanoma folder not found:\n{NON_MELANOMA_PATH}"
    )


# ============================================================
# 8. COLLECT IMAGE FILES
# ============================================================

VALID_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)


def get_image_files(folder):

    files = []

    for filename in sorted(
        os.listdir(folder)
    ):

        filepath = os.path.join(
            folder,
            filename
        )

        if not os.path.isfile(
            filepath
        ):

            continue

        if filename.lower().endswith(
            VALID_EXTENSIONS
        ):

            files.append(
                filepath
            )

    return files


melanoma_files = get_image_files(
    MELANOMA_PATH
)

non_melanoma_files = get_image_files(
    NON_MELANOMA_PATH
)


print("\nImage counts:")

print(
    "Melanoma     :",
    len(melanoma_files)
)

print(
    "Non-melanoma :",
    len(non_melanoma_files)
)

print(
    "Total        :",
    len(melanoma_files)
    + len(non_melanoma_files)
)


# ============================================================
# 9. VERIFY EXPECTED DATASET
# ============================================================

if len(melanoma_files) != 70:

    print(
        "\nWARNING:"
        f" Expected 70 melanoma images, "
        f"found {len(melanoma_files)}."
    )


if len(non_melanoma_files) != 100:

    print(
        "\nWARNING:"
        f" Expected 100 non-melanoma images, "
        f"found {len(non_melanoma_files)}."
    )


if (
    len(melanoma_files)
    + len(non_melanoma_files)
) != 170:

    print(
        "\nWARNING:"
        " Expected 170 total images."
    )


# ============================================================
# 10. BUILD MASTER DATAFRAME
# ============================================================

# IMPORTANT:
#
# label 0 = non_melanoma
# label 1 = melanoma
#
# Therefore sigmoid output represents melanoma probability.


records = []


for filepath in non_melanoma_files:

    records.append({

        "filepath": filepath,

        "label": 0,

        "class_name": "non_melanoma"

    })


for filepath in melanoma_files:

    records.append({

        "filepath": filepath,

        "label": 1,

        "class_name": "melanoma"

    })


master_df = pd.DataFrame(
    records
)


# Shuffle once before creating folds
master_df = master_df.sample(

    frac=1,

    random_state=SEED

).reset_index(
    drop=True
)


print("\n")
print("=" * 70)
print("MASTER DATASET")
print("=" * 70)

print(
    master_df[
        "class_name"
    ].value_counts()
)

print(
    "\nTotal:",
    len(master_df)
)


# ============================================================
# 11. SAVE MASTER DATASET
# ============================================================

master_csv = os.path.join(
    SPLIT_PATH,
    "master_dataset.csv"
)

master_df.to_csv(
    master_csv,
    index=False
)


# ============================================================
# 12. CREATE STRATIFIED 5-FOLD SPLITS
# ============================================================

print("\n")
print("=" * 70)
print("CREATING STRATIFIED 5-FOLD SPLITS")
print("=" * 70)


skf = StratifiedKFold(

    n_splits=NUM_FOLDS,

    shuffle=True,

    random_state=SEED
)


fold_information = []


for fold, (
    train_indices,
    test_indices
) in enumerate(

    skf.split(
        master_df["filepath"],
        master_df["label"]
    ),

    start=1

):

    outer_train_df = (
        master_df
        .iloc[train_indices]
        .copy()
        .reset_index(drop=True)
    )

    outer_test_df = (
        master_df
        .iloc[test_indices]
        .copy()
        .reset_index(drop=True)
    )


    # --------------------------------------------------------
    # Create fold directory
    # --------------------------------------------------------

    fold_dir = os.path.join(

        SPLIT_PATH,

        f"fold{fold}"

    )

    os.makedirs(
        fold_dir,
        exist_ok=True
    )


    # --------------------------------------------------------
    # Save outer split
    # --------------------------------------------------------

    outer_train_df.to_csv(

        os.path.join(
            fold_dir,
            "outer_train.csv"
        ),

        index=False
    )


    outer_test_df.to_csv(

        os.path.join(
            fold_dir,
            "outer_test.csv"
        ),

        index=False
    )


    # --------------------------------------------------------
    # Print fold information
    # --------------------------------------------------------

    print(
        f"\nFold {fold}"
    )

    print(
        "Outer train:",
        len(outer_train_df)
    )

    print(
        "Outer test :",
        len(outer_test_df)
    )

    print(
        "Train melanoma:",
        (
            outer_train_df["label"] == 1
        ).sum()
    )

    print(
        "Train non-melanoma:",
        (
            outer_train_df["label"] == 0
        ).sum()
    )

    print(
        "Test melanoma:",
        (
            outer_test_df["label"] == 1
        ).sum()
    )

    print(
        "Test non-melanoma:",
        (
            outer_test_df["label"] == 0
        ).sum()
    )


    fold_information.append({

        "fold": fold,

        "outer_train": len(
            outer_train_df
        ),

        "outer_test": len(
            outer_test_df
        ),

        "train_melanoma": int(
            (outer_train_df["label"] == 1).sum()
        ),

        "train_non_melanoma": int(
            (outer_train_df["label"] == 0).sum()
        ),

        "test_melanoma": int(
            (outer_test_df["label"] == 1).sum()
        ),

        "test_non_melanoma": int(
            (outer_test_df["label"] == 0).sum()
        )
    })


fold_information_df = pd.DataFrame(
    fold_information
)


fold_information_df.to_csv(

    os.path.join(
        SPLIT_PATH,
        "fold_information.csv"
    ),

    index=False
)


# ============================================================
# 13. CHECK EACH IMAGE APPEARS IN OUTER TEST ONCE
# ============================================================

all_test_paths = []


for fold in range(
    1,
    NUM_FOLDS + 1
):

    fold_test_csv = os.path.join(

        SPLIT_PATH,

        f"fold{fold}",

        "outer_test.csv"

    )

    fold_test_df = pd.read_csv(
        fold_test_csv
    )

    all_test_paths.extend(
        fold_test_df["filepath"].tolist()
    )


unique_test_paths = set(
    all_test_paths
)


print("\n")
print("=" * 70)
print("5-FOLD SPLIT VERIFICATION")
print("=" * 70)

print(
    "Total outer test assignments:",
    len(all_test_paths)
)

print(
    "Unique images in outer tests:",
    len(unique_test_paths)
)


if len(all_test_paths) != 170:

    raise RuntimeError(
        "Outer test assignments do not equal 170."
    )


if len(unique_test_paths) != 170:

    raise RuntimeError(
        "Some images appear in more than one outer test fold."
    )


print(
    "\nSUCCESS:"
    " Every image appears exactly once"
    " as an outer test image."
)


# ============================================================
# 14. CHANNEL ATTENTION MODEL
# Corrected EfficientNet-B3 Fine-Tuning
# ============================================================

def create_model():

    # --------------------------------------------------------
    # 1. INPUT
    # --------------------------------------------------------

    inputs = layers.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        name="input_image"
    )


    # --------------------------------------------------------
    # 2. EFFICIENTNET-B3 PRETRAINED ON IMAGENET
    # --------------------------------------------------------

    base_model = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs
    )


    # --------------------------------------------------------
    # 3. FREEZE ALL EFFICIENTNET LAYERS FIRST
    # --------------------------------------------------------

    base_model.trainable = True

    for layer in base_model.layers:
        layer.trainable = False


    # --------------------------------------------------------
    # 4. UNFREEZE ONLY THE LAST SELECTED LAYERS
    # --------------------------------------------------------

    for layer in base_model.layers[-FINE_TUNE_LAYERS:]:

        # Keep Batch Normalization layers frozen
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True


    # --------------------------------------------------------
    # 5. VERIFY FINE-TUNING CONFIGURATION
    # --------------------------------------------------------

    trainable_layer_count = sum(
        1 for layer in base_model.layers
        if layer.trainable
    )

    trainable_parameter_count = sum(
        int(np.prod(weight.shape))
        for weight in base_model.trainable_weights
    )

    print("\n" + "=" * 60)
    print("EFFICIENTNET-B3 FINE-TUNING CHECK")
    print("=" * 60)

    print(
        "EfficientNet trainable:",
        base_model.trainable
    )

    print(
        "Requested fine-tuning depth:",
        FINE_TUNE_LAYERS
    )

    print(
        "Trainable backbone layers:",
        trainable_layer_count
    )

    print(
        "Trainable backbone parameters:",
        trainable_parameter_count
    )

    assert trainable_parameter_count > 0, (
        "ERROR: No trainable EfficientNet parameters found."
    )


    # --------------------------------------------------------
    # 6. LAST EFFICIENTNET FEATURE MAP
    # --------------------------------------------------------

    x = base_model.output

    channels = int(x.shape[-1])


    # --------------------------------------------------------
    # 7. CHANNEL ATTENTION MODULE
    #
    # Paper reduction ratio: r = 24
    # EfficientNet-B3 channels: C = 1536
    # Reduced channels: C / r = 64
    # --------------------------------------------------------

    reduction_ratio = 24

    reduced_channels = channels // reduction_ratio

    print("\nChannel Attention Module")
    print("Channels C:", channels)
    print("Reduction ratio r:", reduction_ratio)
    print("Reduced channels C/r:", reduced_channels)


    # --------------------------------------------------------
    # 8. GLOBAL AVERAGE POOLING FOR ATTENTION
    # --------------------------------------------------------

    attention = layers.GlobalAveragePooling2D(
        name="cam_gap"
    )(x)


    # --------------------------------------------------------
    # 9. RESHAPE
    # --------------------------------------------------------

    attention = layers.Reshape(
        (1, 1, channels),
        name="cam_reshape"
    )(attention)


    # --------------------------------------------------------
    # 10. FIRST FULLY CONNECTED LAYER
    # --------------------------------------------------------

    attention = layers.Dense(
        reduced_channels,
        activation="swish",
        kernel_initializer="he_normal",
        use_bias=False,
        name="cam_fc_reduced"
    )(attention)


    # --------------------------------------------------------
    # 11. SECOND FULLY CONNECTED LAYER
    # --------------------------------------------------------

    attention = layers.Dense(
        channels,
        activation="sigmoid",
        kernel_initializer="he_normal",
        use_bias=False,
        name="cam_fc_channels"
    )(attention)


    # --------------------------------------------------------
    # 12. APPLY CHANNEL ATTENTION
    # --------------------------------------------------------

    x = layers.Multiply(
        name="channel_attention"
    )([
        x,
        attention
    ])


    # --------------------------------------------------------
    # 13. FINAL GLOBAL AVERAGE POOLING
    # --------------------------------------------------------

    x = layers.GlobalAveragePooling2D(
        name="final_gap"
    )(x)


    # --------------------------------------------------------
    # 14. MELANOMA CLASSIFIER
    #
    # Label 0 = non_melanoma
    # Label 1 = melanoma
    # --------------------------------------------------------

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="melanoma_probability"
    )(x)


    # --------------------------------------------------------
    # 15. BUILD MODEL
    # --------------------------------------------------------

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="EfficientNetB3_CAM_UMCG"
    )


    # --------------------------------------------------------
    # 16. COMPILE MODEL
    # --------------------------------------------------------

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )


    # --------------------------------------------------------
    # 17. VERIFY COMPLETE MODEL
    # --------------------------------------------------------

    print("\nComplete model trainable parameters:")

    print(
        sum(
            int(np.prod(weight.shape))
            for weight in model.trainable_weights
        )
    )

    print("\nModel created successfully.")

    return model


# ============================================================
# 15. METRIC FUNCTION
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold=0.5
):

    # --------------------------------------------------------
    # Convert probabilities to predictions
    # --------------------------------------------------------

    predictions = (

        probabilities >= threshold

    ).astype(int)


    # --------------------------------------------------------
    # Confusion matrix
    #
    # [[TN, FP],
    #  [FN, TP]]
    # --------------------------------------------------------

    cm = confusion_matrix(

        y_true,

        predictions,

        labels=[0, 1]

    )

    tn, fp, fn, tp = cm.ravel()


    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    accuracy = accuracy_score(

        y_true,

        predictions

    )


    # --------------------------------------------------------
    # Sensitivity
    #
    # TP / (TP + FN)
    # --------------------------------------------------------

    sensitivity = recall_score(

        y_true,

        predictions,

        zero_division=0

    )


    # --------------------------------------------------------
    # Specificity
    #
    # TN / (TN + FP)
    # --------------------------------------------------------

    specificity = (

        tn / (tn + fp)

        if (tn + fp) > 0

        else 0.0

    )


    # --------------------------------------------------------
    # Precision
    # --------------------------------------------------------

    precision = precision_score(

        y_true,

        predictions,

        zero_division=0

    )


    # --------------------------------------------------------
    # F1
    # --------------------------------------------------------

    f1 = f1_score(

        y_true,

        predictions,

        zero_division=0

    )


    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    roc_auc = roc_auc_score(

        y_true,

        probabilities

    )


    # --------------------------------------------------------
    # PR-AUC
    # --------------------------------------------------------

    pr_auc = average_precision_score(

        y_true,

        probabilities

    )


    return {

        "accuracy": accuracy,

        "sensitivity": sensitivity,

        "specificity": specificity,

        "precision": precision,

        "f1": f1,

        "roc_auc": roc_auc,

        "pr_auc": pr_auc,

        "tn": tn,

        "fp": fp,

        "fn": fn,

        "tp": tp,

        "confusion_matrix": cm,

        "predictions": predictions

    }


# ============================================================
# 16. STORAGE
# ============================================================

fold_results = []

all_oof_true = []

all_oof_probabilities = []

all_oof_predictions = []

all_oof_paths = []

all_histories = []


# ============================================================
# 17. TRAIN ALL 5 FOLDS
# ============================================================

for fold in range(

    1,

    NUM_FOLDS + 1

):

    print("\n\n")
    print("=" * 70)
    print(
        f"                     FOLD {fold} / {NUM_FOLDS}"
    )
    print("=" * 70)


    # --------------------------------------------------------
    # Reset random seeds for this fold
    # --------------------------------------------------------

    fold_seed = SEED + fold

    random.seed(
        fold_seed
    )

    np.random.seed(
        fold_seed
    )

    tf.random.set_seed(
        fold_seed
    )


    # --------------------------------------------------------
    # Load outer split
    # --------------------------------------------------------

    fold_dir = os.path.join(

        SPLIT_PATH,

        f"fold{fold}"

    )


    outer_train_df = pd.read_csv(

        os.path.join(
            fold_dir,
            "outer_train.csv"
        )

    )


    outer_test_df = pd.read_csv(

        os.path.join(
            fold_dir,
            "outer_test.csv"
        )

    )


    # --------------------------------------------------------
    # Inner train / validation split
    #
    # 136 outer-training images
    #     ↓
    # 108 training
    #  28 validation
    # --------------------------------------------------------

    inner_train_df, validation_df = train_test_split(

        outer_train_df,

        test_size=0.20,

        stratify=outer_train_df["label"],

        random_state=SEED

    )


    inner_train_df = (
        inner_train_df
        .reset_index(drop=True)
    )

    validation_df = (
        validation_df
        .reset_index(drop=True)
    )

    outer_test_df = (
        outer_test_df
        .reset_index(drop=True)
    )


    # --------------------------------------------------------
    # Save inner split
    # --------------------------------------------------------

    inner_train_df.to_csv(

        os.path.join(
            fold_dir,
            "inner_train.csv"
        ),

        index=False

    )


    validation_df.to_csv(

        os.path.join(
            fold_dir,
            "validation.csv"
        ),

        index=False

    )


    # --------------------------------------------------------
    # Print split
    # --------------------------------------------------------

    print("\nData split:")

    print(
        "Training   :",
        len(inner_train_df)
    )

    print(
        "Validation :",
        len(validation_df)
    )

    print(
        "Outer Test :",
        len(outer_test_df)
    )

    print("\nTraining classes:")

    print(
        inner_train_df[
            "class_name"
        ].value_counts()
    )

    print("\nValidation classes:")

    print(
        validation_df[
            "class_name"
        ].value_counts()
    )

    print("\nTest classes:")

    print(
        outer_test_df[
            "class_name"
        ].value_counts()
    )


    # ========================================================
    # 18. DATA GENERATORS
    # ========================================================

    # --------------------------------------------------------
    # Training augmentation ONLY
    # --------------------------------------------------------

    train_datagen = ImageDataGenerator(

        rotation_range=10,

        width_shift_range=0.2,

        height_shift_range=0.2,

        shear_range=0.2,

        zoom_range=0.2,

        horizontal_flip=True

    )


    # --------------------------------------------------------
    # Validation/test: NO augmentation
    # --------------------------------------------------------

    validation_datagen = (
        ImageDataGenerator()
    )

    test_datagen = (
        ImageDataGenerator()
    )


    # --------------------------------------------------------
    # Training generator
    # --------------------------------------------------------

    train_generator = (
        train_datagen.flow_from_dataframe(

            dataframe=inner_train_df,

            x_col="filepath",

            y_col="label",

            target_size=(

                IMAGE_SIZE,

                IMAGE_SIZE

            ),

            color_mode="rgb",

            class_mode="raw",

            batch_size=BATCH_SIZE,

            shuffle=True,

            seed=fold_seed,

            interpolation="bicubic"

        )
    )


    # --------------------------------------------------------
    # Validation generator
    # --------------------------------------------------------

    validation_generator = (
        validation_datagen.flow_from_dataframe(

            dataframe=validation_df,

            x_col="filepath",

            y_col="label",

            target_size=(

                IMAGE_SIZE,

                IMAGE_SIZE

            ),

            color_mode="rgb",

            class_mode="raw",

            batch_size=BATCH_SIZE,

            shuffle=False,

            interpolation="bicubic"

        )
    )


    # --------------------------------------------------------
    # Outer test generator
    # --------------------------------------------------------

    test_generator = (
        test_datagen.flow_from_dataframe(

            dataframe=outer_test_df,

            x_col="filepath",

            y_col="label",

            target_size=(

                IMAGE_SIZE,

                IMAGE_SIZE

            ),

            color_mode="rgb",

            class_mode="raw",

            batch_size=BATCH_SIZE,

            shuffle=False,

            interpolation="bicubic"

        )
    )


    # ========================================================
    # 19. CREATE MODEL
    # ========================================================

    model = create_model()


    # --------------------------------------------------------
    # Print model information
    # --------------------------------------------------------

    if fold == 1:

        print("\n")
        print("=" * 70)
        print("MODEL CONFIGURATION")
        print("=" * 70)

        print(
            "Architecture : EfficientNet-B3 + CAM"
        )

        print(
            "Input        :",
            f"{IMAGE_SIZE} x {IMAGE_SIZE} x 3"
        )

        print(
            "CAM ratio r  :",
            24
        )

        print(
            "C            :",
            1536
        )

        print(
            "C/r          :",
            64
        )

        print(
            "Fine-tuned layers:",
            FINE_TUNE_LAYERS
        )

        print(
            "Optimizer    : Adam"
        )

        print(
            "Learning rate:",
            LEARNING_RATE
        )

        print(
            "Loss         : Binary Cross-Entropy"
        )

        print(
            "Batch size   :",
            BATCH_SIZE
        )

        print(
            "Epochs       :",
            EPOCHS
        )


    # ========================================================
    # 20. MODEL DIRECTORY
    # ========================================================

    fold_model_dir = os.path.join(

        MODEL_PATH,

        f"fold{fold}"

    )

    os.makedirs(

        fold_model_dir,

        exist_ok=True

    )


    checkpoint_path = os.path.join(

        fold_model_dir,

        "best_model.keras"

    )


    # ========================================================
    # 21. CHECKPOINT
    # ========================================================

    checkpoint = tf.keras.callbacks.ModelCheckpoint(

        filepath=checkpoint_path,

        monitor="val_accuracy",

        mode="max",

        save_best_only=True,

        save_weights_only=False,

        verbose=1

    )


    # ========================================================
    # 22. TRAIN
    #
    # Static 100 epochs as specified in the paper.
    # ========================================================

    print("\n")
    print("-" * 70)
    print(
        f"STARTING TRAINING - FOLD {fold}"
    )
    print("-" * 70)


    history = model.fit(

        train_generator,

        validation_data=validation_generator,

        epochs=EPOCHS,

        callbacks=[

            checkpoint

        ],

        verbose=1

    )


    # ========================================================
    # 23. SAVE TRAINING HISTORY
    # ========================================================

    history_df = pd.DataFrame(
        history.history
    )

    history_df.insert(

        0,

        "epoch",

        np.arange(
            1,
            len(history_df) + 1
        )

    )


    history_df.to_csv(

        os.path.join(

            fold_model_dir,

            "training_history.csv"

        ),

        index=False

    )


    # --------------------------------------------------------
    # Save training curves
    # --------------------------------------------------------

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(

        history.history[
            "accuracy"
        ],

        label="Training Accuracy"

    )

    plt.plot(

        history.history[
            "val_accuracy"
        ],

        label="Validation Accuracy"

    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Accuracy"
    )

    plt.title(
        f"Fold {fold} Accuracy"
    )

    plt.legend()

    plt.grid()

    plt.tight_layout()

    plt.savefig(

        os.path.join(

            fold_model_dir,

            "accuracy_curve.png"

        ),

        dpi=200

    )

    plt.close()


    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(

        history.history[
            "loss"
        ],

        label="Training Loss"

    )

    plt.plot(

        history.history[
            "val_loss"
        ],

        label="Validation Loss"

    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Loss"
    )

    plt.title(
        f"Fold {fold} Loss"
    )

    plt.legend()

    plt.grid()

    plt.tight_layout()

    plt.savefig(

        os.path.join(

            fold_model_dir,

            "loss_curve.png"

        ),

        dpi=200

    )

    plt.close()


    # ========================================================
    # 24. LOAD BEST VALIDATION MODEL
    # ========================================================

    print("\n")
    print(
        "Loading best validation model..."
    )

    del model

    tf.keras.backend.clear_session()

    gc.collect()


    model = tf.keras.models.load_model(

        checkpoint_path,

        compile=False

    )


    print(
        "Best model loaded."
    )


    # ========================================================
    # 25. VALIDATION PREDICTIONS
    # ========================================================

    validation_generator.reset()

    validation_probabilities = (

        model.predict(

            validation_generator,

            verbose=1

        ).ravel()

    )


    validation_true = (

        validation_generator.labels
        .astype(int)

    )


    # ========================================================
    # 26. VALIDATION AUC
    # ========================================================

    validation_auc = roc_auc_score(

        validation_true,

        validation_probabilities

    )


    # --------------------------------------------------------
    # Best validation accuracy from training history
    # --------------------------------------------------------

    best_val_accuracy = max(

        history.history[
            "val_accuracy"
        ]

    )


    best_epoch = (

        np.argmax(

            history.history[
                "val_accuracy"
            ]

        ) + 1

    )


    print("\n")
    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy:.4f}"
    )

    print(
        f"Best epoch: {best_epoch}"
    )

    print(
        f"Validation ROC-AUC: "
        f"{validation_auc:.4f}"
    )


    # ========================================================
    # 27. OUTER TEST PREDICTIONS
    #
    # The outer test set has NOT been used for:
    # - training
    # - augmentation tuning
    # - model selection
    # - threshold selection
    #
    # Threshold = 0.50 for the baseline.
    # ========================================================

    test_generator.reset()

    test_probabilities = (

        model.predict(

            test_generator,

            verbose=1

        ).ravel()

    )


    test_true = (

        test_generator.labels
        .astype(int)

    )


    # --------------------------------------------------------
    # Standard sigmoid threshold
    # --------------------------------------------------------

    BASELINE_THRESHOLD = 0.50


    # ========================================================
    # 28. TEST METRICS
    # ========================================================

    result = calculate_metrics(

        test_true,

        test_probabilities,

        threshold=BASELINE_THRESHOLD

    )


    # ========================================================
    # 29. PRINT FOLD RESULT
    # ========================================================

    print("\n")
    print("=" * 70)
    print(
        f"FOLD {fold} TEST RESULTS"
    )
    print("=" * 70)

    print(
        f"Threshold    : "
        f"{BASELINE_THRESHOLD:.2f}"
    )

    print(
        f"Accuracy     : "
        f"{result['accuracy']:.4f}"
    )

    print(
        f"Sensitivity  : "
        f"{result['sensitivity']:.4f}"
    )

    print(
        f"Specificity  : "
        f"{result['specificity']:.4f}"
    )

    print(
        f"Precision    : "
        f"{result['precision']:.4f}"
    )

    print(
        f"F1 Score     : "
        f"{result['f1']:.4f}"
    )

    print(
        f"ROC-AUC      : "
        f"{result['roc_auc']:.4f}"
    )

    print(
        f"PR-AUC       : "
        f"{result['pr_auc']:.4f}"
    )

    print("\nConfusion Matrix:")

    print(
        result["confusion_matrix"]
    )

    print(
        "\nTN:",
        result["tn"]
    )

    print(
        "FP:",
        result["fp"]
    )

    print(
        "FN:",
        result["fn"]
    )

    print(
        "TP:",
        result["tp"]
    )


    # ========================================================
    # 30. SAVE FOLD PREDICTIONS
    # ========================================================

    fold_predictions_df = outer_test_df.copy()

    fold_predictions_df[
        "probability_melanoma"
    ] = test_probabilities

    fold_predictions_df[
        "prediction"
    ] = result["predictions"]

    fold_predictions_df[
        "correct"
    ] = (

        fold_predictions_df[
            "prediction"
        ]
        ==
        fold_predictions_df[
            "label"
        ]

    )


    fold_predictions_df.to_csv(

        os.path.join(

            fold_model_dir,

            "test_predictions.csv"

        ),

        index=False

    )


    # ========================================================
    # 31. STORE FOLD RESULTS
    # ========================================================

    fold_results.append({

        "fold": fold,

        "best_epoch": best_epoch,

        "best_val_accuracy":
            best_val_accuracy,

        "validation_roc_auc":
            validation_auc,

        "threshold":
            BASELINE_THRESHOLD,

        "accuracy":
            result["accuracy"],

        "sensitivity":
            result["sensitivity"],

        "specificity":
            result["specificity"],

        "precision":
            result["precision"],

        "f1":
            result["f1"],

        "roc_auc":
            result["roc_auc"],

        "pr_auc":
            result["pr_auc"],

        "tn":
            result["tn"],

        "fp":
            result["fp"],

        "fn":
            result["fn"],

        "tp":
            result["tp"]
    })


    # ========================================================
    # 32. STORE OOF PREDICTIONS
    # ========================================================

    all_oof_true.extend(

        test_true.tolist()

    )

    all_oof_probabilities.extend(

        test_probabilities.tolist()

    )

    all_oof_predictions.extend(

        result["predictions"].tolist()

    )

    all_oof_paths.extend(

        outer_test_df[
            "filepath"
        ].tolist()

    )


    # ========================================================
    # 33. SAVE BEST MODEL COPY
    # ========================================================

    final_model_path = os.path.join(

        fold_model_dir,

        "best_model_final.keras"

    )


    # The loaded model is the best checkpoint,
    # so save a separate final copy.

    model.save(

        final_model_path

    )


    print(
        "\nSaved model:"
    )

    print(
        final_model_path
    )


    # ========================================================
    # 34. CLEAN MEMORY
    # ========================================================

    del model

    del history

    del train_generator

    del validation_generator

    del test_generator

    tf.keras.backend.clear_session()

    gc.collect()


# ============================================================
# 35. RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    fold_results
)


results_csv = os.path.join(

    RESULTS_PATH,

    "fold_results.csv"

)


results_df.to_csv(

    results_csv,

    index=False

)


# ============================================================
# 36. DISPLAY ALL FOLD RESULTS
# ============================================================

print("\n\n")
print("=" * 70)
print("ALL 5 FOLD RESULTS")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# 37. MEAN ± STANDARD DEVIATION
# ============================================================

metrics_for_summary = [

    "accuracy",

    "sensitivity",

    "specificity",

    "precision",

    "f1",

    "roc_auc",

    "pr_auc"

]


summary_records = []


print("\n")
print("=" * 70)
print("5-FOLD MEAN ± SD")
print("=" * 70)


for metric in metrics_for_summary:

    values = results_df[
        metric
    ].astype(float).values


    mean_value = np.mean(
        values
    )


    std_value = np.std(

        values,

        ddof=1

    )


    print(

        f"{metric:12s}: "
        f"{mean_value:.4f} ± "
        f"{std_value:.4f}"

    )


    summary_records.append({

        "metric": metric,

        "mean": mean_value,

        "sd": std_value,

        "formatted":
            f"{mean_value:.4f} ± "
            f"{std_value:.4f}"

    })


summary_df = pd.DataFrame(
    summary_records
)


summary_csv = os.path.join(

    RESULTS_PATH,

    "mean_sd_results.csv"

)


summary_df.to_csv(

    summary_csv,

    index=False

)


# ============================================================
# 38. POOLED OUT-OF-FOLD RESULTS
# ============================================================

all_oof_true = np.array(
    all_oof_true
)

all_oof_probabilities = np.array(
    all_oof_probabilities
)

all_oof_predictions = np.array(
    all_oof_predictions
)

all_oof_paths = np.array(
    all_oof_paths
)


# ------------------------------------------------------------
# Verify 170 OOF predictions
# ------------------------------------------------------------

if len(all_oof_true) != 170:

    raise RuntimeError(

        "Expected 170 OOF predictions, "
        f"got {len(all_oof_true)}."

    )


# ============================================================
# OOF METRICS
# ============================================================

oof_accuracy = accuracy_score(

    all_oof_true,

    all_oof_predictions

)


oof_sensitivity = recall_score(

    all_oof_true,

    all_oof_predictions,

    zero_division=0

)


oof_precision = precision_score(

    all_oof_true,

    all_oof_predictions,

    zero_division=0

)


oof_f1 = f1_score(

    all_oof_true,

    all_oof_predictions,

    zero_division=0

)


oof_roc_auc = roc_auc_score(

    all_oof_true,

    all_oof_probabilities

)


oof_pr_auc = average_precision_score(

    all_oof_true,

    all_oof_probabilities

)


oof_cm = confusion_matrix(

    all_oof_true,

    all_oof_predictions,

    labels=[0, 1]

)


oof_tn, oof_fp, oof_fn, oof_tp = (

    oof_cm.ravel()

)


oof_specificity = (

    oof_tn /
    (oof_tn + oof_fp)

    if (oof_tn + oof_fp) > 0

    else 0.0

)


# ============================================================
# 39. PRINT OOF RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("POOLED OUT-OF-FOLD RESULTS")
print("=" * 70)

print(
    f"Accuracy     : {oof_accuracy:.4f}"
)

print(
    f"Sensitivity  : {oof_sensitivity:.4f}"
)

print(
    f"Specificity  : {oof_specificity:.4f}"
)

print(
    f"Precision    : {oof_precision:.4f}"
)

print(
    f"F1 Score     : {oof_f1:.4f}"
)

print(
    f"ROC-AUC      : {oof_roc_auc:.4f}"
)

print(
    f"PR-AUC       : {oof_pr_auc:.4f}"
)

print("\nOOF Confusion Matrix:")

print(
    oof_cm
)

print(
    "\nTN:",
    oof_tn
)

print(
    "FP:",
    oof_fp
)

print(
    "FN:",
    oof_fn
)

print(
    "TP:",
    oof_tp
)


# ============================================================
# 40. SAVE OOF PREDICTIONS
# ============================================================

oof_df = pd.DataFrame({

    "filepath":
        all_oof_paths,

    "true_label":
        all_oof_true,

    "probability_melanoma":
        all_oof_probabilities,

    "prediction":
        all_oof_predictions,

    "correct":
        (
            all_oof_true
            ==
            all_oof_predictions
        )

})


oof_csv = os.path.join(

    RESULTS_PATH,

    "pooled_oof_predictions.csv"

)


oof_df.to_csv(

    oof_csv,

    index=False

)


# ============================================================
# 41. SAVE POOLED METRICS
# ============================================================

pooled_metrics_df = pd.DataFrame({

    "metric": [

        "accuracy",

        "sensitivity",

        "specificity",

        "precision",

        "f1",

        "roc_auc",

        "pr_auc"

    ],

    "value": [

        oof_accuracy,

        oof_sensitivity,

        oof_specificity,

        oof_precision,

        oof_f1,

        oof_roc_auc,

        oof_pr_auc

    ]

})


pooled_csv = os.path.join(

    RESULTS_PATH,

    "pooled_oof_metrics.csv"

)


pooled_metrics_df.to_csv(

    pooled_csv,

    index=False

)


# ============================================================
# 42. FINAL SUMMARY FILE
# ============================================================

configuration_df = pd.DataFrame({

    "parameter": [

        "dataset",

        "total_images",

        "melanoma_images",

        "non_melanoma_images",

        "outer_folds",

        "inner_validation_split",

        "image_size",

        "model",

        "channel_attention",

        "channel_attention_reduction_ratio",

        "channel_count",

        "reduced_channels",

        "fine_tune_layers",

        "optimizer",

        "learning_rate",

        "loss",

        "batch_size",

        "epochs",

        "classification_threshold"

    ],

    "value": [

        DATASET_PATH,

        170,

        70,

        100,

        NUM_FOLDS,

        "20% of outer training set",

        "188 x 188",

        "EfficientNet-B3",

        "Yes",

        24,

        1536,

        64,

        FINE_TUNE_LAYERS,

        "Adam",

        LEARNING_RATE,

        "Binary Cross-Entropy",

        BATCH_SIZE,

        EPOCHS,

        0.50

    ]

})


configuration_csv = os.path.join(

    RESULTS_PATH,

    "experiment_configuration.csv"

)


configuration_df.to_csv(

    configuration_csv,

    index=False

)


# ============================================================
# 43. FINAL COMPLETION MESSAGE
# ============================================================

print("\n\n")
print("=" * 70)
print("BASELINE EXPERIMENT COMPLETE")
print("=" * 70)


print("\nResults directory:")

print(
    RESULTS_PATH
)


print("\nImportant saved files:")

print(
    "1.",
    results_csv
)

print(
    "2.",
    summary_csv
)

print(
    "3.",
    pooled_csv
)

print(
    "4.",
    oof_csv
)

print(
    "5.",
    configuration_csv
)


print("\nModels:")

for fold in range(

    1,

    NUM_FOLDS + 1

):

    print(

        f"Fold {fold}:",

        os.path.join(

            MODEL_PATH,

            f"fold{fold}",

            "best_model_final.keras"

        )

    )


print("\n")
print("=" * 70)
print("FINAL 5-FOLD MEAN ± SD")
print("=" * 70)


for _, row in summary_df.iterrows():

    print(

        f"{row['metric']:12s}: "
        f"{row['formatted']}"

    )


print("\n")
print("=" * 70)
print("FINAL POOLED OOF RESULTS")
print("=" * 70)

print(
    f"Accuracy     : {oof_accuracy:.4f}"
)

print(
    f"Sensitivity  : {oof_sensitivity:.4f}"
)

print(
    f"Specificity  : {oof_specificity:.4f}"
)

print(
    f"Precision     : {oof_precision:.4f}"
)

print(
    f"F1 Score      : {oof_f1:.4f}"
)

print(
    f"ROC-AUC       : {oof_roc_auc:.4f}"
)

print(
    f"PR-AUC        : {oof_pr_auc:.4f}"
)

print("\n")
print("All done.")