# ============================================================
# RECOVER FOLD 1 RESULTS
# No retraining required
# ============================================================

import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# SETTINGS
# ============================================================

SEED = 42
IMAGE_SIZE = 188
BATCH_SIZE = 16

DATASET_PATH = "/content/drive/MyDrive/UMCG"

FOLD_NUMBER = 1

FOLD_DIR = os.path.join(
    DATASET_PATH,
    "kfolddata",
    f"fold{FOLD_NUMBER}"
)

MODEL_PATH = os.path.join(
    DATASET_PATH,
    "models",
    f"fold{FOLD_NUMBER}",
    "best_model.keras"
)


# ============================================================
# CHECK MODEL
# ============================================================

print("=" * 60)
print("FOLD 1 RECOVERY")
print("=" * 60)

print("\nModel:")
print(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Saved model not found:\n{MODEL_PATH}"
    )

print("Model exists: True")


# ============================================================
# LOAD DATA
# ============================================================

train_csv = os.path.join(
    FOLD_DIR,
    "train.csv"
)

test_csv = os.path.join(
    FOLD_DIR,
    "test.csv"
)

outer_train_df = pd.read_csv(train_csv)
outer_test_df = pd.read_csv(test_csv)


# ============================================================
# RECREATE EXACT SAME INNER SPLIT
# ============================================================

inner_train_df, valid_df = train_test_split(

    outer_train_df,

    test_size=0.20,

    stratify=outer_train_df["label"],

    random_state=SEED
)

inner_train_df = inner_train_df.reset_index(drop=True)
valid_df = valid_df.reset_index(drop=True)
outer_test_df = outer_test_df.reset_index(drop=True)


print("\nData:")
print("Training   :", len(inner_train_df))
print("Validation :", len(valid_df))
print("Outer Test :", len(outer_test_df))


# ============================================================
# CREATE VALIDATION / TEST GENERATORS
# ============================================================

valid_datagen = ImageDataGenerator()
test_datagen = ImageDataGenerator()


validation_generator = valid_datagen.flow_from_dataframe(

    dataframe=valid_df,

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


test_generator = test_datagen.flow_from_dataframe(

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


# ============================================================
# LOAD SAVED BEST MODEL
# ============================================================

print("\nLoading best model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully.")


# ============================================================
# VALIDATION PREDICTIONS
# ============================================================

validation_generator.reset()

validation_probabilities = model.predict(
    validation_generator,
    verbose=1
).ravel()

validation_true = (
    validation_generator.labels
    .astype(int)
)


# ============================================================
# FIND THRESHOLD FROM VALIDATION ONLY
# ============================================================

fpr, tpr, thresholds = roc_curve(
    validation_true,
    validation_probabilities
)

youden_j = tpr - fpr

best_index = np.argmax(
    youden_j
)

best_threshold = thresholds[
    best_index
]


print("\nBest validation threshold:")
print(
    f"{best_threshold:.4f}"
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

test_generator.reset()

test_probabilities = model.predict(
    test_generator,
    verbose=1
).ravel()

test_true = (
    test_generator.labels
    .astype(int)
)


# ============================================================
# APPLY VALIDATION THRESHOLD TO TEST
# ============================================================

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    test_true,
    test_predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    test_true,
    test_predictions
)

sensitivity = recall_score(
    test_true,
    test_predictions,
    zero_division=0
)

specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0
)

precision = precision_score(
    test_true,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    test_true,
    test_predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    test_true,
    test_probabilities
)

pr_auc = average_precision_score(
    test_true,
    test_probabilities
)


# ============================================================
# RESULTS
# ============================================================

print("\n")
print("=" * 60)
print("FOLD 1 FINAL RESULTS")
print("=" * 60)

print(
    f"Threshold    : {best_threshold:.4f}"
)

print(
    f"Accuracy     : {accuracy:.4f}"
)

print(
    f"Sensitivity  : {sensitivity:.4f}"
)

print(
    f"Specificity  : {specificity:.4f}"
)

print(
    f"Precision    : {precision:.4f}"
)

print(
    f"F1 Score     : {f1:.4f}"
)

print(
    f"ROC-AUC      : {roc_auc:.4f}"
)

print(
    f"PR-AUC       : {pr_auc:.4f}"
)

print("\nConfusion Matrix:")
print(cm)

print("\nTN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

# ============================================================
# FOLDS 2-5 + FINAL 5-FOLD RESULTS
# SELF-CONTAINED VERSION
# ============================================================

import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf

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
# 1. SETTINGS
# ============================================================

SEED = 42

IMAGE_SIZE = 188
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.0001

# Keep this the same as the Fold 1 run
FINE_TUNE_LAYERS = 50

DATASET_PATH = "/content/drive/MyDrive/UMCG"

FOLD_PATH = os.path.join(
    DATASET_PATH,
    "kfolddata"
)

MODEL_BASE_PATH = os.path.join(
    DATASET_PATH,
    "models"
)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# 3. CHANNEL ATTENTION MODEL
# ============================================================

def create_model():

    inputs = layers.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        name="input_image"
    )

    # --------------------------------------------------------
    # EfficientNet-B3
    # --------------------------------------------------------

    base_model = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs
    )

    # --------------------------------------------------------
    # Freeze backbone
    # --------------------------------------------------------

    base_model.trainable = False

    # --------------------------------------------------------
    # Fine-tune last layers
    # --------------------------------------------------------

    for layer in base_model.layers[-FINE_TUNE_LAYERS:]:

        if not isinstance(
            layer,
            layers.BatchNormalization
        ):
            layer.trainable = True

    # --------------------------------------------------------
    # Feature map
    # --------------------------------------------------------

    x = base_model.output

    # EfficientNet-B3 has 1536 output channels
    C = int(x.shape[-1])

    # Paper: r = 24
    r = 24

    reduced_channels = C // r

    # --------------------------------------------------------
    # Channel Attention Module
    # --------------------------------------------------------

    attention = layers.GlobalAveragePooling2D(
        name="cam_gap"
    )(x)

    attention = layers.Reshape(
        (1, 1, C),
        name="cam_reshape"
    )(attention)

    attention = layers.Dense(
        reduced_channels,
        activation="swish",
        kernel_initializer="he_normal",
        use_bias=False,
        name="cam_fc_1"
    )(attention)

    attention = layers.Dense(
        C,
        activation="sigmoid",
        kernel_initializer="he_normal",
        use_bias=False,
        name="cam_fc_2"
    )(attention)

    # Element-wise multiplication
    x = layers.Multiply(
        name="channel_attention"
    )([x, attention])

    # --------------------------------------------------------
    # GAP
    # --------------------------------------------------------

    x = layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)

    # --------------------------------------------------------
    # Binary output
    #
    # 0 = non_melanoma
    # 1 = melanoma
    # --------------------------------------------------------

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="melanoma_probability"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="EfficientNetB3_CAM_UMCG"
    )

    # --------------------------------------------------------
    # Compile
    # --------------------------------------------------------

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ============================================================
# 4. DATA GENERATORS
# ============================================================

def create_generators(
    train_df,
    valid_df,
    test_df,
    seed
):

    # Training augmentation only
    train_datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True
    )

    # No augmentation for validation/test
    valid_datagen = ImageDataGenerator()
    test_datagen = ImageDataGenerator()

    train_generator = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col="filepath",
        y_col="label",
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        color_mode="rgb",
        class_mode="raw",
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=seed,
        interpolation="bicubic"
    )

    validation_generator = valid_datagen.flow_from_dataframe(
        dataframe=valid_df,
        x_col="filepath",
        y_col="label",
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        color_mode="rgb",
        class_mode="raw",
        batch_size=BATCH_SIZE,
        shuffle=False,
        interpolation="bicubic"
    )

    test_generator = test_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col="filepath",
        y_col="label",
        target_size=(IMAGE_SIZE, IMAGE_SIZE),
        color_mode="rgb",
        class_mode="raw",
        batch_size=BATCH_SIZE,
        shuffle=False,
        interpolation="bicubic"
    )

    return (
        train_generator,
        validation_generator,
        test_generator
    )


# ============================================================
# 5. FIND VALIDATION THRESHOLD
# ============================================================

def find_threshold(
    y_true,
    probabilities
):

    fpr, tpr, thresholds = roc_curve(
        y_true,
        probabilities
    )

    youden_j = tpr - fpr

    best_index = np.argmax(
        youden_j
    )

    return float(
        thresholds[best_index]
    )


# ============================================================
# 6. CALCULATE METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    sensitivity = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_true,
        probabilities
    )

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
        "confusion_matrix": cm,
        "predictions": predictions
    }


# ============================================================
# 7. STORAGE
# ============================================================

all_fold_results = []

all_oof_true = []
all_oof_probabilities = []
all_oof_predictions = []


# ============================================================
# 8. RECOVER FOLD 1 FROM SAVED MODEL
# ============================================================

print("=" * 70)
print("RECOVERING FOLD 1")
print("=" * 70)

fold = 1

fold_dir = os.path.join(
    FOLD_PATH,
    f"fold{fold}"
)

train_csv = os.path.join(
    fold_dir,
    "train.csv"
)

test_csv = os.path.join(
    fold_dir,
    "test.csv"
)

model_path = os.path.join(
    MODEL_BASE_PATH,
    f"fold{fold}",
    "best_model.keras"
)


if not os.path.exists(model_path):

    raise FileNotFoundError(
        "\nFold 1 saved model was not found:\n"
        + model_path
        + "\n\n"
        "You will need to retrain Fold 1."
    )


outer_train_df = pd.read_csv(
    train_csv
)

outer_test_df = pd.read_csv(
    test_csv
)


# Same inner split used for Fold 1
inner_train_df, valid_df = train_test_split(
    outer_train_df,
    test_size=0.20,
    stratify=outer_train_df["label"],
    random_state=SEED
)

inner_train_df = inner_train_df.reset_index(
    drop=True
)

valid_df = valid_df.reset_index(
    drop=True
)

outer_test_df = outer_test_df.reset_index(
    drop=True
)


# Generators
_, validation_generator, test_generator = create_generators(
    inner_train_df,
    valid_df,
    outer_test_df,
    SEED
)


# Load model
model = tf.keras.models.load_model(
    model_path,
    compile=False
)


# Validation prediction
validation_generator.reset()

validation_probabilities = model.predict(
    validation_generator,
    verbose=1
).ravel()

validation_true = (
    validation_generator.labels
    .astype(int)
)


# Validation threshold
fold_threshold = find_threshold(
    validation_true,
    validation_probabilities
)


# Test prediction
test_generator.reset()

test_probabilities = model.predict(
    test_generator,
    verbose=1
).ravel()

test_true = (
    test_generator.labels
    .astype(int)
)


# Fold 1 metrics
result = calculate_metrics(
    test_true,
    test_probabilities,
    fold_threshold
)

all_fold_results.append({
    "fold": 1,
    "threshold": fold_threshold,
    "accuracy": result["accuracy"],
    "sensitivity": result["sensitivity"],
    "specificity": result["specificity"],
    "precision": result["precision"],
    "f1": result["f1"],
    "roc_auc": result["roc_auc"],
    "pr_auc": result["pr_auc"]
})


all_oof_true.extend(
    test_true.tolist()
)

all_oof_probabilities.extend(
    test_probabilities.tolist()
)

all_oof_predictions.extend(
    result["predictions"].tolist()
)


print("\nFold 1 recovered.")

print(
    f"Threshold   : {fold_threshold:.4f}"
)

print(
    f"Accuracy    : {result['accuracy']:.4f}"
)

print(
    f"ROC-AUC     : {result['roc_auc']:.4f}"
)

print(
    "Confusion Matrix:"
)

print(
    result["confusion_matrix"]
)


# Free memory
del model

tf.keras.backend.clear_session()


# ============================================================
# 9. TRAIN FOLDS 2-5
# ============================================================

for fold in range(2, 6):

    print("\n\n")
    print("=" * 70)
    print(f"                         FOLD {fold}")
    print("=" * 70)


    # --------------------------------------------------------
    # Fold seed
    # --------------------------------------------------------

    fold_seed = SEED + fold

    random.seed(fold_seed)
    np.random.seed(fold_seed)
    tf.random.set_seed(fold_seed)


    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    fold_dir = os.path.join(
        FOLD_PATH,
        f"fold{fold}"
    )

    train_csv = os.path.join(
        fold_dir,
        "train.csv"
    )

    test_csv = os.path.join(
        fold_dir,
        "test.csv"
    )


    print("\nFold directory:")
    print(fold_dir)


    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    if not os.path.exists(train_csv):

        raise FileNotFoundError(
            f"Train CSV not found:\n{train_csv}"
        )

    if not os.path.exists(test_csv):

        raise FileNotFoundError(
            f"Test CSV not found:\n{test_csv}"
        )


    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    outer_train_df = pd.read_csv(
        train_csv
    )

    outer_test_df = pd.read_csv(
        test_csv
    )


    # --------------------------------------------------------
    # Inner train / validation split
    # --------------------------------------------------------

    inner_train_df, valid_df = train_test_split(

        outer_train_df,

        test_size=0.20,

        stratify=outer_train_df["label"],

        random_state=SEED
    )


    inner_train_df = inner_train_df.reset_index(
        drop=True
    )

    valid_df = valid_df.reset_index(
        drop=True
    )

    outer_test_df = outer_test_df.reset_index(
        drop=True
    )


    print("\nDataset:")
    print(
        "Training   :",
        len(inner_train_df)
    )

    print(
        "Validation :",
        len(valid_df)
    )

    print(
        "Outer Test :",
        len(outer_test_df)
    )


    # --------------------------------------------------------
    # Generators
    # --------------------------------------------------------

    (
        train_generator,
        validation_generator,
        test_generator
    ) = create_generators(

        inner_train_df,

        valid_df,

        outer_test_df,

        fold_seed
    )


    # ========================================================
    # CREATE MODEL
    # ========================================================

    model = create_model()


    # ========================================================
    # MODEL DIRECTORY
    # ========================================================

    model_dir = os.path.join(
        MODEL_BASE_PATH,
        f"fold{fold}"
    )

    os.makedirs(
        model_dir,
        exist_ok=True
    )


    checkpoint_path = os.path.join(
        model_dir,
        "best_model.keras"
    )


    # ========================================================
    # CHECKPOINT
    # ========================================================

    checkpoint = tf.keras.callbacks.ModelCheckpoint(

        filepath=checkpoint_path,

        monitor="val_accuracy",

        mode="max",

        save_best_only=True,

        verbose=1
    )


    # ========================================================
    # TRAIN
    # ========================================================

    print("\nStarting training...")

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
    # LOAD BEST VALIDATION MODEL
    # ========================================================

    print("\nLoading best validation model...")

    model = tf.keras.models.load_model(
        checkpoint_path,
        compile=False
    )


    # ========================================================
    # VALIDATION PREDICTIONS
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
    # VALIDATION THRESHOLD
    # ========================================================

    fold_threshold = find_threshold(

        validation_true,

        validation_probabilities
    )


    print(
        f"\nValidation threshold: "
        f"{fold_threshold:.4f}"
    )


    # ========================================================
    # OUTER TEST PREDICTIONS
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


    # ========================================================
    # FINAL FOLD METRICS
    # ========================================================

    result = calculate_metrics(

        test_true,

        test_probabilities,

        fold_threshold
    )


    print("\n")
    print("-" * 60)
    print(f"FOLD {fold} RESULTS")
    print("-" * 60)

    print(
        f"Threshold    : "
        f"{fold_threshold:.4f}"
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


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    all_fold_results.append({

        "fold": fold,

        "threshold": fold_threshold,

        "accuracy": result["accuracy"],

        "sensitivity": result["sensitivity"],

        "specificity": result["specificity"],

        "precision": result["precision"],

        "f1": result["f1"],

        "roc_auc": result["roc_auc"],

        "pr_auc": result["pr_auc"]
    })


    # ========================================================
    # SAVE OOF PREDICTIONS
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


    # ========================================================
    # SAVE MODEL
    # ========================================================

    final_model_path = os.path.join(
        model_dir,
        "best_model_final.keras"
    )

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
    # CLEAR MEMORY
    # ========================================================

    del model
    del history

    tf.keras.backend.clear_session()


# ============================================================
# 10. ALL FOLD RESULTS
# ============================================================

results_df = pd.DataFrame(
    all_fold_results
)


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
# 11. MEAN ± SD
# ============================================================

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
print("5-FOLD MEAN ± SD")
print("=" * 70)


for metric in metric_names:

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


# ============================================================
# 12. POOLED OOF RESULTS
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


print("\n")
print("=" * 70)
print("POOLED OUT-OF-FOLD RESULTS")
print("=" * 70)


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
    oof_tn / (oof_tn + oof_fp)
    if (oof_tn + oof_fp) > 0
    else 0
)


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

print("\nOOF Confusion Matrix:")

print(
    oof_cm
)


# ============================================================
# 13. SAVE RESULTS CSV
# ============================================================

results_csv = os.path.join(
    MODEL_BASE_PATH,
    "cam_corrected_5fold_results.csv"
)

results_df.to_csv(
    results_csv,
    index=False
)


print("\n")
print("=" * 70)
print("COMPLETE")
print("=" * 70)

print(
    "Results saved to:"
)

print(
    results_csv
)