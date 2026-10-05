# ============================================================
# CLINICAL MELANOMA EXPERIMENT
#
# EXPERIMENT:
# 5-FOLD OUTER CV
# TRAIN -> VALIDATION -> UNSEEN TEST
#
# THRESHOLD STRATEGY:
#   Validation sensitivity >= 80%
#   Among those thresholds, choose highest specificity
#
# IMPORTANT:
#   Outer test is NEVER used for:
#       - model selection
#       - early stopping
#       - threshold selection
#
# POSITIVE CLASS:
#   melanoma = 1
#   non_melanoma = 0
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

from google.colab import drive
drive.mount('/content/drive')

import os
import shutil
import random
import gc

import numpy as np
import tensorflow as tf

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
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
# 2. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

os.environ["TF_DETERMINISTIC_OPS"] = "1"

print("TensorFlow version:", tf.__version__)


# ============================================================
# 3. PARAMETERS
# ============================================================

IMG_SIZE = 188

BATCH_SIZE = 16

EPOCHS = 100

LEARNING_RATE = 1e-4

FOLDS = 5

VALIDATION_SIZE = 0.20


# ============================================================
# SAME ARCHITECTURE AS PREVIOUS EXPERIMENT
# ============================================================

FUSION_LAYER = "block6a_expand_activation"


# ============================================================
# FOCAL LOSS
# ============================================================

FOCAL_GAMMA = 2.0


# ============================================================
# MELANOMA CLASS WEIGHT
# ============================================================

MELANOMA_WEIGHT_MULTIPLIER = 1.5


# ============================================================
# NEW THRESHOLD STRATEGY
#
# First requirement:
#
#       Sensitivity >= 80%
#
# Then:
#
#       choose threshold with highest specificity
#
# If multiple thresholds have the same specificity,
# choose the one with the highest F1.
# ============================================================

TARGET_SENSITIVITY = 0.80

THRESHOLD_MIN = 0.05

THRESHOLD_MAX = 0.95

THRESHOLD_STEP = 0.01


# ============================================================
# 4. PATHS
# ============================================================

SOURCE_DIR = "/content/drive/MyDrive/UMCG"

TARGET_DIR = "/content/drive/MyDrive/Colab Notebooks/kfolddata"

# NEW experiment folder
SAVE_PATH = (
    "/content/drive/MyDrive/Models/"
    "clinical_dual_sensitivity80"
)

os.makedirs(
    SAVE_PATH,
    exist_ok=True
)


# ============================================================
# 5. LOAD DATASET
# ============================================================

CLASSES = [
    "melanoma",
    "non_melanoma"
]

images = []

labels = []


for cls in CLASSES:

    class_dir = os.path.join(
        SOURCE_DIR,
        cls
    )

    for img_name in sorted(
        os.listdir(class_dir)
    ):

        img_path = os.path.join(
            class_dir,
            img_name
        )

        if os.path.isfile(img_path):

            images.append(
                img_path
            )

            # Clinical label
            #
            # melanoma = 1
            # non-melanoma = 0

            if cls == "melanoma":

                labels.append(1)

            else:

                labels.append(0)


images = np.array(images)

labels = np.array(labels)


print("\n")
print("=" * 70)
print("DATASET")
print("=" * 70)

print(
    "Total images:",
    len(images)
)

print(
    "Melanoma:",
    np.sum(labels == 1)
)

print(
    "Non-melanoma:",
    np.sum(labels == 0)
)


# ============================================================
# 6. CREATE 5 OUTER FOLDS
# ============================================================

skf = StratifiedKFold(
    n_splits=FOLDS,
    shuffle=True,
    random_state=SEED
)


# ============================================================
# RECREATE FOLD DATASET
# ============================================================

if os.path.exists(
    TARGET_DIR
):

    shutil.rmtree(
        TARGET_DIR
    )


os.makedirs(
    TARGET_DIR,
    exist_ok=True
)


for fold, (
    outer_train_idx,
    outer_test_idx
) in enumerate(
    skf.split(images, labels),
    1
):

    print(
        f"Creating Fold {fold}..."
    )

    for split_name, indices in [

        (
            "outer_train",
            outer_train_idx
        ),

        (
            "outer_test",
            outer_test_idx
        )

    ]:

        for i in indices:

            src = images[i]

            cls = (
                "melanoma"
                if labels[i] == 1
                else "non_melanoma"
            )

            dst = os.path.join(
                TARGET_DIR,
                f"fold{fold}",
                split_name,
                cls
            )

            os.makedirs(
                dst,
                exist_ok=True
            )

            shutil.copy2(
                src,
                dst
            )


print(
    "\n5-fold dataset created successfully."
)


# ============================================================
# 7. EDGE MAP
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
        tf.reduce_max(edge)
        + 1e-6
    )

    return image, edge


# ============================================================
# 8. DUAL-BRANCH MODEL
# ============================================================

def create_dual_model(img_size):

    # --------------------------------------------------------
    # RGB INPUT
    # --------------------------------------------------------

    rgb_input = layers.Input(
        shape=(
            img_size,
            img_size,
            3
        ),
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


    # Freeze backbone

    base_model.trainable = False


    # Fine-tune last 20 layers

    for layer in base_model.layers[-20:]:

        if not isinstance(
            layer,
            layers.BatchNormalization
        ):

            layer.trainable = True


    # --------------------------------------------------------
    # FEATURE EXTRACTION
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # EDGE INPUT
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # RESIZE EDGE FEATURES
    # --------------------------------------------------------

    x = layers.Resizing(

        middle_feature.shape[1],

        middle_feature.shape[2]

    )(x)


    # --------------------------------------------------------
    # FUSION
    # --------------------------------------------------------

    fused = layers.Concatenate()([
        middle_feature,
        x
    ])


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


    # --------------------------------------------------------
    # OUTPUT
    #
    # sigmoid = P(melanoma)
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # COMPILE
    # --------------------------------------------------------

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
# 9. DUAL IMAGE GENERATOR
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

        return len(
            self.generator
        )


    def __getitem__(
        self,
        idx
    ):

        x_batch, y_batch = (
            self.generator[idx]
        )


        # ----------------------------------------------------
        # Original directory labels:
        #
        # melanoma = 0
        # non-melanoma = 1
        #
        # Convert:
        #
        # melanoma = 1
        # non-melanoma = 0
        # ----------------------------------------------------

        y_batch = 1.0 - y_batch

        y_batch = y_batch.reshape(
            -1,
            1
        ).astype(
            np.float32
        )


        # ----------------------------------------------------
        # RGB
        # ----------------------------------------------------

        x_rgb = np.zeros_like(

            x_batch,

            dtype=np.float32

        )


        # ----------------------------------------------------
        # EDGE
        # ----------------------------------------------------

        x_edge = np.zeros(

            (
                x_batch.shape[0],

                x_batch.shape[1],

                x_batch.shape[2],

                1
            ),

            dtype=np.float32

        )


        # ----------------------------------------------------
        # Generate edges
        # ----------------------------------------------------

        for i in range(
            x_batch.shape[0]
        ):

            rgb, edge = add_edge_map(
                x_batch[i]
            )

            x_rgb[i] = (
                rgb.numpy()
            )

            x_edge[
                i,
                :,
                :,
                0
            ] = edge[
                :,
                :,
                0
            ].numpy()


        return (
            x_rgb,
            x_edge
        ), y_batch


# ============================================================
# 10. METRIC FUNCTION
# ============================================================

def calculate_metrics(
    y_true,
    y_prob,
    threshold
):

    y_true = np.asarray(
        y_true
    ).astype(int)

    y_prob = np.asarray(
        y_prob
    ).ravel()


    y_pred = (
        y_prob >= threshold
    ).astype(int)


    tn, fp, fn, tp = confusion_matrix(

        y_true,

        y_pred,

        labels=[0, 1]

    ).ravel()


    accuracy = accuracy_score(
        y_true,
        y_pred
    )


    sensitivity = recall_score(

        y_true,

        y_pred,

        pos_label=1,

        zero_division=0

    )


    specificity = (

        tn / (tn + fp)

        if (tn + fp) > 0

        else 0.0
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


    auc = roc_auc_score(

        y_true,

        y_prob

    )


    return {

        "accuracy": accuracy,

        "auc": auc,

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
# 11. NEW THRESHOLD SELECTION
#
# Target:
#
#     sensitivity >= 80%
#
# Among valid thresholds:
#
#     maximize specificity
#
# Tie-breaker:
#
#     maximize F1
# ============================================================

def select_threshold_sensitivity80(

    y_true,

    y_prob

):

    thresholds = np.arange(

        THRESHOLD_MIN,

        THRESHOLD_MAX
        + THRESHOLD_STEP / 2,

        THRESHOLD_STEP

    )


    candidates = []


    for threshold in thresholds:

        metrics = calculate_metrics(

            y_true,

            y_prob,

            threshold

        )


        # Only accept thresholds that
        # achieve target sensitivity

        if (
            metrics["sensitivity"]
            >= TARGET_SENSITIVITY
        ):

            candidates.append({

                "threshold": threshold,

                "sensitivity":
                    metrics["sensitivity"],

                "specificity":
                    metrics["specificity"],

                "precision":
                    metrics["precision"],

                "f1":
                    metrics["f1"]

            })


    # --------------------------------------------------------
    # If at least one threshold reaches 80% sensitivity
    # --------------------------------------------------------

    if len(candidates) > 0:

        # Highest specificity first
        #
        # If tied, highest F1
        #
        # If still tied, highest threshold

        candidates.sort(

            key=lambda x: (

                x["specificity"],

                x["f1"],

                x["threshold"]

            ),

            reverse=True

        )

        best = candidates[0]


        return (

            best["threshold"],

            best,

            candidates,

            True

        )


    # --------------------------------------------------------
    # FALLBACK
    #
    # If validation data cannot reach 80% sensitivity,
    # choose the threshold with maximum sensitivity.
    #
    # If sensitivity ties, choose highest specificity.
    # --------------------------------------------------------

    all_results = []


    for threshold in thresholds:

        metrics = calculate_metrics(

            y_true,

            y_prob,

            threshold

        )


        all_results.append({

            "threshold": threshold,

            "sensitivity":
                metrics["sensitivity"],

            "specificity":
                metrics["specificity"],

            "precision":
                metrics["precision"],

            "f1":
                metrics["f1"]

        })


    all_results.sort(

        key=lambda x: (

            x["sensitivity"],

            x["specificity"],

            x["f1"]

        ),

        reverse=True

    )


    best = all_results[0]


    return (

        best["threshold"],

        best,

        all_results,

        False

    )


# ============================================================
# 12. STORAGE
# ============================================================

fold_results = []

all_test_true = []

all_test_prob = []


# ============================================================
# 13. DATA AUGMENTATION
# ============================================================

train_gen_base = ImageDataGenerator(

    rotation_range=30,

    zoom_range=0.2,

    width_shift_range=0.2,

    height_shift_range=0.2,

    horizontal_flip=True

)


val_test_gen_base = ImageDataGenerator()


# ============================================================
# 14. OUTER 5-FOLD CV
# ============================================================

for fold in range(
    1,
    FOLDS + 1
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


    outer_test_dir = os.path.join(

        TARGET_DIR,

        f"fold{fold}",

        "outer_test"

    )


    # ========================================================
    # READ OUTER TRAINING FILES
    # ========================================================

    train_files = []

    train_labels_original = []


    for original_class_index, class_name in enumerate(

        [
            "melanoma",
            "non_melanoma"
        ]

    ):

        class_dir = os.path.join(

            outer_train_dir,

            class_name

        )


        for filename in sorted(

            os.listdir(class_dir)

        ):

            filepath = os.path.join(

                class_dir,

                filename

            )


            if os.path.isfile(filepath):

                train_files.append(
                    filepath
                )

                train_labels_original.append(

                    original_class_index

                )


    train_files = np.array(
        train_files
    )


    train_labels_original = np.array(
        train_labels_original
    )


    # --------------------------------------------------------
    # Convert labels
    # --------------------------------------------------------

    train_labels_clinical = (

        1 - train_labels_original

    )


    # ========================================================
    # TRAIN / VALIDATION SPLIT
    # ========================================================

    (
        train_idx,
        val_idx
    ) = train_test_split(

        np.arange(
            len(train_files)
        ),

        test_size=VALIDATION_SIZE,

        stratify=train_labels_clinical,

        random_state=SEED

    )


    print(
        f"\nOuter training images: "
        f"{len(train_files)}"
    )

    print(
        f"Inner training images: "
        f"{len(train_idx)}"
    )

    print(
        f"Validation images: "
        f"{len(val_idx)}"
    )


    # ========================================================
    # TEMPORARY DIRECTORIES
    # ========================================================

    temp_fold_dir = os.path.join(

        TARGET_DIR,

        f"fold{fold}",

        "inner_split"

    )


    if os.path.exists(
        temp_fold_dir
    ):

        shutil.rmtree(
            temp_fold_dir
        )


    for split_name in [

        "train",
        "validation"

    ]:

        for class_name in [

            "melanoma",
            "non_melanoma"

        ]:

            os.makedirs(

                os.path.join(

                    temp_fold_dir,

                    split_name,

                    class_name

                ),

                exist_ok=True

            )


    # ========================================================
    # COPY INNER TRAINING DATA
    # ========================================================

    for i in train_idx:

        src = train_files[i]

        class_name = (

            "melanoma"

            if train_labels_clinical[i] == 1

            else "non_melanoma"

        )


        dst = os.path.join(

            temp_fold_dir,

            "train",

            class_name,

            os.path.basename(src)

        )


        shutil.copy2(
            src,
            dst
        )


    # ========================================================
    # COPY VALIDATION DATA
    # ========================================================

    for i in val_idx:

        src = train_files[i]

        class_name = (

            "melanoma"

            if train_labels_clinical[i] == 1

            else "non_melanoma"

        )


        dst = os.path.join(

            temp_fold_dir,

            "validation",

            class_name,

            os.path.basename(src)

        )


        shutil.copy2(
            src,
            dst
        )


    # ========================================================
    # GENERATORS
    # ========================================================

    train_set_base = (
        train_gen_base.flow_from_directory(

            os.path.join(

                temp_fold_dir,

                "train"

            ),

            target_size=(

                IMG_SIZE,

                IMG_SIZE

            ),

            batch_size=BATCH_SIZE,

            class_mode="binary",

            shuffle=True,

            seed=SEED

        )
    )


    val_set_base = (
        val_test_gen_base.flow_from_directory(

            os.path.join(

                temp_fold_dir,

                "validation"

            ),

            target_size=(

                IMG_SIZE,

                IMG_SIZE

            ),

            batch_size=BATCH_SIZE,

            class_mode="binary",

            shuffle=False

        )
    )


    test_set_base = (
        val_test_gen_base.flow_from_directory(

            outer_test_dir,

            target_size=(

                IMG_SIZE,

                IMG_SIZE

            ),

            batch_size=BATCH_SIZE,

            class_mode="binary",

            shuffle=False

        )
    )


    # ========================================================
    # DUAL GENERATORS
    # ========================================================

    train_set = DualImageDataGenerator(

        train_set_base,

        BATCH_SIZE

    )


    val_set = DualImageDataGenerator(

        val_set_base,

        BATCH_SIZE

    )


    test_set = DualImageDataGenerator(

        test_set_base,

        BATCH_SIZE

    )


    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    clinical_train_labels = (

        1 - train_set_base.classes

    )


    class_weight_values = compute_class_weight(

        class_weight="balanced",

        classes=np.array([
            0,
            1
        ]),

        y=clinical_train_labels

    )


    class_weight_dict = {

        0: class_weight_values[0],

        1: (
            class_weight_values[1]
            * MELANOMA_WEIGHT_MULTIPLIER
        )

    }


    print(
        "\nClass weights:",
        class_weight_dict
    )


    # ========================================================
    # MODEL
    # ========================================================

    model = create_dual_model(
        IMG_SIZE
    )


    # ========================================================
    # CHECKPOINT
    #
    # VALIDATION AUC ONLY
    # ========================================================

    checkpoint_path = os.path.join(

        SAVE_PATH,

        f"best_fold{fold}_{FUSION_LAYER}.keras"

    )


    ckpt = ModelCheckpoint(

        filepath=checkpoint_path,

        monitor="val_auc",

        mode="max",

        save_best_only=True,

        verbose=1

    )


    # ========================================================
    # LR REDUCTION
    # ========================================================

    reduce_lr = ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.2,

        patience=5,

        min_lr=1e-6,

        verbose=1

    )


    # ========================================================
    # EARLY STOPPING
    # ========================================================

    early_stop = EarlyStopping(

        monitor="val_auc",

        mode="max",

        patience=10,

        restore_best_weights=True,

        verbose=1

    )


    # ========================================================
    # TRAIN
    # ========================================================

    print(
        f"\nTraining Fold {fold}..."
    )


    model.fit(

        train_set,

        epochs=EPOCHS,

        validation_data=val_set,

        class_weight=class_weight_dict,

        callbacks=[

            ckpt,

            reduce_lr,

            early_stop

        ],

        verbose=1

    )


    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    del model

    gc.collect()

    tf.keras.backend.clear_session()


    model = tf.keras.models.load_model(

        checkpoint_path,

        custom_objects={

            "BinaryFocalCrossentropy":
                BinaryFocalCrossentropy

        }

    )


    # ========================================================
    # VALIDATION PREDICTIONS
    # ========================================================

    val_prob = model.predict(

        val_set,

        verbose=0

    ).ravel()


    # Original generator:
    #
    # melanoma = 0
    # non-melanoma = 1
    #
    # Convert:
    #
    # melanoma = 1
    # non-melanoma = 0

    val_true = (

        1 - val_set_base.classes

    ).astype(int)


    val_auc = roc_auc_score(

        val_true,

        val_prob

    )


    # ========================================================
    # SELECT SENSITIVITY >= 80% THRESHOLD
    # ========================================================

    (
        selected_threshold,

        selected_info,

        threshold_candidates,

        reached_target

    ) = select_threshold_sensitivity80(

        val_true,

        val_prob

    )


    print("\n")
    print("--------------------------------------------")
    print(
        f"Fold {fold} VALIDATION"
    )
    print("--------------------------------------------")

    print(
        f"Validation AUC     : "
        f"{val_auc:.4f}"
    )

    print(
        f"Selected threshold : "
        f"{selected_threshold:.2f}"
    )

    print(
        f"Validation Sensitivity : "
        f"{selected_info['sensitivity']:.4f}"
    )

    print(
        f"Validation Specificity : "
        f"{selected_info['specificity']:.4f}"
    )

    print(
        f"Validation Precision   : "
        f"{selected_info['precision']:.4f}"
    )

    print(
        f"Validation F1          : "
        f"{selected_info['f1']:.4f}"
    )

    print(
        "Target sensitivity reached:",
        reached_target
    )


    # ========================================================
    # OUTER TEST PREDICTIONS
    #
    # MODEL + THRESHOLD ARE NOW FROZEN
    # ========================================================

    test_prob = model.predict(

        test_set,

        verbose=0

    ).ravel()


    test_true = (

        1 - test_set_base.classes

    ).astype(int)


    # ========================================================
    # TEST RESULTS
    # ========================================================

    test_metrics = calculate_metrics(

        test_true,

        test_prob,

        selected_threshold

    )


    print("\n")
    print("--------------------------------------------")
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
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        f"AUC         : "
        f"{test_metrics['auc']:.4f}"
    )

    print(
        f"Sensitivity : "
        f"{test_metrics['sensitivity']:.4f}"
    )

    print(
        f"Specificity : "
        f"{test_metrics['specificity']:.4f}"
    )

    print(
        f"Precision   : "
        f"{test_metrics['precision']:.4f}"
    )

    print(
        f"F1          : "
        f"{test_metrics['f1']:.4f}"
    )

    print(
        "Confusion Matrix -> "
        f"TN:{test_metrics['tn']} "
        f"FP:{test_metrics['fp']} "
        f"FN:{test_metrics['fn']} "
        f"TP:{test_metrics['tp']}"
    )


    # ========================================================
    # SAVE FOLD RESULT
    # ========================================================

    fold_results.append({

        "fold": fold,

        "threshold":
            selected_threshold,

        "accuracy":
            test_metrics["accuracy"],

        "auc":
            test_metrics["auc"],

        "sensitivity":
            test_metrics["sensitivity"],

        "specificity":
            test_metrics["specificity"],

        "precision":
            test_metrics["precision"],

        "f1":
            test_metrics["f1"],

        "tn":
            test_metrics["tn"],

        "fp":
            test_metrics["fp"],

        "fn":
            test_metrics["fn"],

        "tp":
            test_metrics["tp"]

    })


    # ========================================================
    # STORE OOF TEST PREDICTIONS
    # ========================================================

    all_test_true.extend(
        test_true.tolist()
    )

    all_test_prob.extend(
        test_prob.tolist()
    )


    # ========================================================
    # CLEANUP
    # ========================================================

    del model
    del train_set
    del val_set
    del test_set

    gc.collect()

    tf.keras.backend.clear_session()


# ============================================================
# 15. FINAL ARRAYS
# ============================================================

all_test_true = np.array(
    all_test_true
)

all_test_prob = np.array(
    all_test_prob
)


# ============================================================
# 16. MEAN ± SD
# ============================================================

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

    values = np.array([

        fold[metric]

        for fold in fold_results

    ])


    mean_value = np.mean(
        values
    )


    std_value = np.std(

        values,

        ddof=1

    )


    print(

        f"{metric.capitalize():<15}: "
        f"{mean_value:.4f} ± {std_value:.4f}"

    )


# ============================================================
# 17. THRESHOLD SUMMARY
# ============================================================

thresholds = np.array([

    fold["threshold"]

    for fold in fold_results

])


print("\n")
print("--------------------------------------------")
print(
    "Validation-selected thresholds"
)
print("--------------------------------------------")


for fold in fold_results:

    print(

        f"Fold {fold['fold']}: "
        f"{fold['threshold']:.2f}"

    )


print(

    f"\nMean threshold: "
    f"{np.mean(thresholds):.2f}"

)


print(

    f"SD threshold  : "
    f"{np.std(thresholds, ddof=1):.2f}"

)


# ============================================================
# 18. POOLED OOF RESULTS
# ============================================================
#
# IMPORTANT:
#
# Each fold has its own threshold.
#
# Therefore we must reconstruct the predictions using
# the threshold belonging to each fold.
# ============================================================

pooled_predictions = []

start_index = 0


for fold in fold_results:

    fold_count = (

        fold["tn"]

        + fold["fp"]

        + fold["fn"]

        + fold["tp"]

    )


    end_index = (

        start_index
        + fold_count

    )


    fold_probs = all_test_prob[

        start_index:end_index

    ]


    fold_predictions = (

        fold_probs
        >= fold["threshold"]

    ).astype(int)


    pooled_predictions.extend(

        fold_predictions.tolist()

    )


    start_index = end_index


pooled_predictions = np.array(

    pooled_predictions

)


# ============================================================
# 19. POOLED CONFUSION MATRIX
# ============================================================

pooled_cm = confusion_matrix(

    all_test_true,

    pooled_predictions,

    labels=[0, 1]

)


tn, fp, fn, tp = (

    pooled_cm.ravel()

)


# ============================================================
# 20. POOLED METRICS
# ============================================================

pooled_accuracy = accuracy_score(

    all_test_true,

    pooled_predictions

)


pooled_sensitivity = recall_score(

    all_test_true,

    pooled_predictions,

    pos_label=1,

    zero_division=0

)


pooled_specificity = (

    tn / (tn + fp)

    if (tn + fp) > 0

    else 0.0

)


pooled_precision = precision_score(

    all_test_true,

    pooled_predictions,

    pos_label=1,

    zero_division=0

)


pooled_f1 = f1_score(

    all_test_true,

    pooled_predictions,

    pos_label=1,

    zero_division=0

)


pooled_auc = roc_auc_score(

    all_test_true,

    all_test_prob

)


# ============================================================
# 21. PRINT POOLED RESULTS
# ============================================================

print("\n")
print("=" * 70)
print(
    "              POOLED OUT-OF-FOLD RESULTS"
)
print("=" * 70)


print(

    f"Pooled Accuracy    : "
    f"{pooled_accuracy:.4f}"

)


print(

    f"Pooled AUC         : "
    f"{pooled_auc:.4f}"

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

    "Pooled Confusion Matrix -> "

    f"TN:{tn} "

    f"FP:{fp} "

    f"FN:{fn} "

    f"TP:{tp}"

)


# ============================================================
# 22. FOLD TABLE
# ============================================================

print("\n")
print("=" * 70)
print(
    "                    FOLD SUMMARY"
)
print("=" * 70)


print(

    f"{'Fold':<6}"

    f"{'Threshold':<12}"

    f"{'Accuracy':<12}"

    f"{'AUC':<10}"

    f"{'Sensitivity':<14}"

    f"{'Specificity':<14}"

    f"{'Precision':<12}"

    f"{'F1':<10}"

)


for fold in fold_results:

    print(

        f"{fold['fold']:<6}"

        f"{fold['threshold']:<12.2f}"

        f"{fold['accuracy']:<12.4f}"

        f"{fold['auc']:<10.4f}"

        f"{fold['sensitivity']:<14.4f}"

        f"{fold['specificity']:<14.4f}"

        f"{fold['precision']:<12.4f}"

        f"{fold['f1']:<10.4f}"

    )


# ============================================================
# 23. FINAL MESSAGE
# ============================================================

print("\n")
print("=" * 70)
print(
    "                 EXPERIMENT COMPLETED"
)
print("=" * 70)

print(
    """
Threshold strategy:

Validation sensitivity >= 80%
        ->
highest validation specificity
        ->
highest F1 as tie-breaker

The threshold was selected ONLY from validation data.

The selected threshold was then frozen before
evaluating the unseen outer test set.

Evaluation procedure:

5-fold outer CV
        ->
train / validation split
        ->
model selection using validation AUC
        ->
threshold selection using validation sensitivity constraint
        ->
frozen model + frozen threshold
        ->
unseen outer test
        ->
mean ± SD
        ->
pooled out-of-fold results
"""
)

print("=" * 70)