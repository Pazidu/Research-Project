# ============================================================
# CLINICAL MELANOMA DETECTION
#
# EfficientNet-B3 + Sobel Edge Branch + Feature Fusion
#
# CORRECTED 5-FOLD EVALUATION
#
# Outer fold:
#   Development = 136 images
#   Unseen test = 34 images
#
# Development split:
#   Training    = ~109 images
#   Validation  = ~27 images
#
# IMPORTANT:
#   Test images are NEVER used for:
#       - ModelCheckpoint
#       - EarlyStopping
#       - ReduceLROnPlateau
#       - threshold selection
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
import random
import shutil

import numpy as np
import tensorflow as tf

from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split
)

from sklearn.utils.class_weight import (
    compute_class_weight
)

from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score
)

from tensorflow.keras import layers

from tensorflow.keras.applications import (
    EfficientNetB3
)

from tensorflow.keras.preprocessing.image import (
    ImageDataGenerator
)

from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    ReduceLROnPlateau,
    EarlyStopping
)

from tensorflow.keras.applications.efficientnet import (
    preprocess_input
)

from tensorflow.keras.losses import (
    BinaryFocalCrossentropy
)


print("TensorFlow version:", tf.__version__)


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)


# ============================================================
# 4. PARAMETERS
# ============================================================

IMG_SIZE = 188

BATCH_SIZE = 16

EPOCHS = 100

LEARNING_RATE = 1e-4

FOLDS = 5

# ------------------------------------------------------------
# Inner validation split
#
# 20% of the 136-image development set
# approximately 109 train + 27 validation
# ------------------------------------------------------------

VAL_SIZE = 0.20


# ------------------------------------------------------------
# EfficientNet feature fusion layer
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
# Predefined thresholds
#
# These are NOT optimized using the test set.
# ------------------------------------------------------------

THRESHOLDS = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80
]


# ============================================================
# 5. PATHS
# ============================================================

SOURCE_DIR = (
    "/content/drive/MyDrive/UMCG"
)

SAVE_PATH = (
    "/content/drive/MyDrive/Models/clinical_dual_v4"
)

os.makedirs(
    SAVE_PATH,
    exist_ok=True
)


# ============================================================
# CLASS ORDER
#
# IMPORTANT:
#
# class 0 = melanoma
# class 1 = non_melanoma
# ============================================================

CLASSES = [
    "melanoma",
    "non_melanoma"
]


# ============================================================
# 6. COLLECT DATASET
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
            f"Directory not found: {class_dir}"
        )


    for image_name in sorted(
        os.listdir(class_dir)
    ):

        image_path = os.path.join(
            class_dir,
            image_name
        )

        if os.path.isfile(image_path):

            images.append(
                image_path
            )

            labels.append(
                class_index
            )


images = np.array(images)

labels = np.array(labels)


# ============================================================
# DATASET INFORMATION
# ============================================================

print("\n==========================================")
print("DATASET INFORMATION")
print("==========================================")

print(
    "Total images:",
    len(images)
)


for class_index, class_name in enumerate(CLASSES):

    count = np.sum(
        labels == class_index
    )

    print(
        f"{class_name}: {count}"
    )


# ============================================================
# 7. EDGE MAP FUNCTION
# ============================================================

def add_edge_map(image):

    # Convert to float
    image = tf.cast(
        image,
        tf.float32
    )

    # EfficientNet preprocessing
    image = preprocess_input(
        image
    )

    # Add batch dimension
    image_exp = tf.expand_dims(
        image,
        axis=0
    )

    # Convert RGB to grayscale
    gray = tf.image.rgb_to_grayscale(
        image_exp
    )

    # Sobel edge detection
    sobel = tf.image.sobel_edges(
        gray
    )

    # Calculate edge magnitude
    edge = tf.sqrt(
        tf.reduce_sum(
            tf.square(sobel),
            axis=-1
        )
    )[0]

    # Normalize edge map
    edge = edge / (
        tf.reduce_max(edge)
        + 1e-6
    )

    return image, edge


# ============================================================
# 8. DUAL-BRANCH MODEL
# ============================================================

def create_dual_model(img_size):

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


    # ========================================================
    # EFFICIENTNET-B3
    # ========================================================

    base_model = EfficientNetB3(

        include_top=False,

        weights="imagenet",

        input_tensor=rgb_input
    )


    # Freeze complete backbone
    base_model.trainable = False


    # Fine-tune last 20 layers
    for layer in base_model.layers[-20:]:

        if not isinstance(
            layer,
            layers.BatchNormalization
        ):

            layer.trainable = True


    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    fusion_layer = (
        base_model.get_layer(
            FUSION_LAYER
        )
    )


    feature_extractor = tf.keras.Model(

        inputs=base_model.input,

        outputs=fusion_layer.output
    )


    middle_feature = (
        feature_extractor(
            rgb_input
        )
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


    # ========================================================
    # EDGE CNN
    # ========================================================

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


    # ========================================================
    # OUTPUT
    # ========================================================

    outputs = layers.Dense(

        1,

        activation="sigmoid"

    )(fused)


    # ========================================================
    # MODEL
    # ========================================================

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
# 9. CUSTOM DUAL IMAGE GENERATOR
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


    def __getitem__(self, index):

        # Get RGB batch
        x_batch, y_batch = (
            self.generator[index]
        )


        # Reshape labels
        y_batch = y_batch.reshape(
            -1,
            1
        )


        # RGB storage
        x_rgb = np.zeros_like(

            x_batch,

            dtype=np.float32
        )


        # Edge storage
        x_edge = np.zeros(

            (
                x_batch.shape[0],
                x_batch.shape[1],
                x_batch.shape[2],
                1
            ),

            dtype=np.float32
        )


        # Generate edge map
        for i in range(
            x_batch.shape[0]
        ):

            rgb, edge = (
                add_edge_map(
                    x_batch[i]
                )
            )


            x_rgb[i] = rgb


            x_edge[
                i,
                :,
                :,
                0
            ] = edge[
                :,
                :,
                0
            ]


        return (

            (
                x_rgb,
                x_edge
            ),

            y_batch
        )


# ============================================================
# 10. METRICS STORAGE
# ============================================================

fold_metrics = []


# Per-fold predictions
all_test_true = []

all_test_prob = []


# ============================================================
# 11. THRESHOLD RESULTS
# ============================================================

threshold_results = {

    threshold: {

        "accuracy": [],

        "sensitivity": [],

        "specificity": [],

        "precision": [],

        "f1": []

    }

    for threshold in THRESHOLDS
}


# ============================================================
# 12. DATA AUGMENTATION
# ============================================================

train_gen_base = ImageDataGenerator(

    rotation_range=30,

    zoom_range=0.2,

    width_shift_range=0.2,

    height_shift_range=0.2,

    horizontal_flip=True
)


# Validation/test:
#
# NO augmentation
#

val_test_gen_base = ImageDataGenerator()


# ============================================================
# 13. OUTER 5-FOLD CROSS VALIDATION
# ============================================================

outer_skf = StratifiedKFold(

    n_splits=FOLDS,

    shuffle=True,

    random_state=SEED
)


for fold, (
    development_idx,
    test_idx
) in enumerate(

    outer_skf.split(
        images,
        labels
    ),

    start=1
):


    print("\n\n")
    print("================================================")
    print(f"                    FOLD {fold}")
    print("================================================")


    # ========================================================
    # OUTER TEST SET
    #
    # NEVER USED DURING TRAINING
    # ========================================================

    test_images = images[
        test_idx
    ]

    test_labels = labels[
        test_idx
    ]


    # ========================================================
    # DEVELOPMENT SET
    #
    # Can be used for train/validation only
    # ========================================================

    development_images = images[
        development_idx
    ]

    development_labels = labels[
        development_idx
    ]


    # ========================================================
    # INNER TRAIN / VALIDATION SPLIT
    # ========================================================

    (
        train_images,
        val_images,
        train_labels,
        val_labels
    ) = train_test_split(

        development_images,

        development_labels,

        test_size=VAL_SIZE,

        stratify=development_labels,

        random_state=SEED
    )


    # ========================================================
    # PRINT SPLIT
    # ========================================================

    print("\nSplit sizes:")

    print(
        "Training    :",
        len(train_images)
    )

    print(
        "Validation  :",
        len(val_images)
    )

    print(
        "UNSEEN TEST :",
        len(test_images)
    )


    # ========================================================
    # CLASS DISTRIBUTION
    # ========================================================

    print("\nClass distribution:")


    for split_name, split_labels in [

        (
            "Training",
            train_labels
        ),

        (
            "Validation",
            val_labels
        ),

        (
            "Test",
            test_labels
        )

    ]:

        melanoma = np.sum(
            split_labels == 0
        )

        non_melanoma = np.sum(
            split_labels == 1
        )


        print(

            f"{split_name}: "

            f"melanoma={melanoma}, "

            f"non_melanoma={non_melanoma}"
        )


    # ========================================================
    # CREATE TEMPORARY FOLD DIRECTORIES
    # ========================================================

    fold_data_dir = os.path.join(

        SAVE_PATH,

        f"fold{fold}_data"
    )


    # Remove previous directory if exists
    if os.path.exists(
        fold_data_dir
    ):

        shutil.rmtree(
            fold_data_dir
        )


    train_dir = os.path.join(

        fold_data_dir,

        "train"
    )


    val_dir = os.path.join(

        fold_data_dir,

        "val"
    )


    test_dir = os.path.join(

        fold_data_dir,

        "test"
    )


    # Create directories
    for directory in [

        train_dir,
        val_dir,
        test_dir

    ]:

        for class_name in CLASSES:

            os.makedirs(

                os.path.join(
                    directory,
                    class_name
                ),

                exist_ok=True
            )


    # ========================================================
    # COPY IMAGE FUNCTION
    # ========================================================

    def copy_images_to_directory(

        image_paths,

        image_labels,

        destination

    ):

        for image_path, label in zip(

            image_paths,

            image_labels

        ):

            class_name = CLASSES[
                label
            ]


            filename = os.path.basename(
                image_path
            )


            destination_path = os.path.join(

                destination,

                class_name,

                filename
            )


            shutil.copy2(

                image_path,

                destination_path
            )


    # ========================================================
    # COPY TRAIN
    # ========================================================

    copy_images_to_directory(

        train_images,

        train_labels,

        train_dir
    )


    # ========================================================
    # COPY VALIDATION
    # ========================================================

    copy_images_to_directory(

        val_images,

        val_labels,

        val_dir
    )


    # ========================================================
    # COPY TEST
    # ========================================================

    copy_images_to_directory(

        test_images,

        test_labels,

        test_dir
    )


    # ========================================================
    # TRAIN GENERATOR
    # ========================================================

    train_set_base = (
        train_gen_base.flow_from_directory(

            train_dir,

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


    # ========================================================
    # VALIDATION GENERATOR
    # ========================================================

    val_set_base = (
        val_test_gen_base.flow_from_directory(

            val_dir,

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
    # TEST GENERATOR
    #
    # NEVER USED FOR VALIDATION
    # ========================================================

    test_set_base = (
        val_test_gen_base.flow_from_directory(

            test_dir,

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
    #
    # Calculated ONLY from TRAINING DATA
    # ========================================================

    class_weight_values = (
        compute_class_weight(

            class_weight="balanced",

            classes=np.unique(
                train_labels
            ),

            y=train_labels
        )
    )


    class_weight_dict = {

        int(class_index): float(weight)

        for class_index, weight in zip(

            np.unique(
                train_labels
            ),

            class_weight_values
        )
    }


    # Extra melanoma weight
    class_weight_dict[0] = (

        class_weight_dict[0]

        * MELANOMA_WEIGHT_MULTIPLIER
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
    # VALIDATION ONLY
    # ========================================================

    checkpoint_path = os.path.join(

        SAVE_PATH,

        f"best_fold{fold}_{FUSION_LAYER}.keras"
    )


    checkpoint = ModelCheckpoint(

        filepath=checkpoint_path,

        monitor="val_auc",

        mode="max",

        save_best_only=True,

        verbose=1
    )


    # ========================================================
    # REDUCE LEARNING RATE
    #
    # VALIDATION ONLY
    # ========================================================

    reduce_lr = ReduceLROnPlateau(

        monitor="val_auc",

        mode="max",

        factor=0.2,

        patience=5,

        min_lr=1e-6,

        verbose=1
    )


    # ========================================================
    # EARLY STOPPING
    #
    # VALIDATION ONLY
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

    print("\nStarting training...")


    history = model.fit(

        train_set,

        epochs=EPOCHS,

        validation_data=val_set,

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

    print(
        "\nLoading best validation model..."
    )


    model = tf.keras.models.load_model(

        checkpoint_path,

        custom_objects={

            "BinaryFocalCrossentropy":
            BinaryFocalCrossentropy

        }
    )


    print(
        "Best validation model loaded."
    )


    # ========================================================
    # TEST SET
    #
    # THIS IS THE FIRST TIME WE USE THE OUTER TEST FOLD
    # ========================================================

    print("\n")
    print("--------------------------------------------")
    print(f"Fold {fold} TEST Results")
    print("--------------------------------------------")


    # ========================================================
    # TEST EVALUATION
    # ========================================================

    test_loss, test_accuracy, test_auc = (

        model.evaluate(

            test_set,

            verbose=1
        )
    )


    # ========================================================
    # TEST PREDICTIONS
    # ========================================================

    y_true = (
        test_set_base.classes
    )


    y_prob = (

        model.predict(

            test_set,

            steps=len(test_set),

            verbose=1

        ).ravel()
    )


    # ========================================================
    # STORE OUT-OF-FOLD PREDICTIONS
    # ========================================================

    all_test_true.extend(
        y_true.tolist()
    )

    all_test_prob.extend(
        y_prob.tolist()
    )


    # ========================================================
    # DEFAULT THRESHOLD = 0.50
    # ========================================================

    y_pred = (

        y_prob >= 0.50

    ).astype(int)


    # ========================================================
    # CONFUSION MATRIX
    #
    # labels=[1,0] means:
    #
    # positive class = melanoma (class 0)
    #
    # Matrix:
    #
    # TN FP
    # FN TP
    #
    # ========================================================

    tn, fp, fn, tp = (

        confusion_matrix(

            y_true,

            y_pred,

            labels=[1, 0]

        ).ravel()
    )


    # ========================================================
    # METRICS
    # ========================================================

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


    f1 = f1_score(

        y_true,

        y_pred,

        pos_label=0
    )


    accuracy = accuracy_score(

        y_true,

        y_pred
    )


    # ========================================================
    # SAVE FOLD METRICS
    # ========================================================

    fold_metrics.append({

        "fold": fold,

        "accuracy": accuracy,

        "auc": test_auc,

        "sensitivity": sensitivity,

        "specificity": specificity,

        "precision": precision,

        "f1": f1,

        "tn": tn,

        "fp": fp,

        "fn": fn,

        "tp": tp

    })


    # ========================================================
    # PRINT FOLD RESULTS
    # ========================================================

    print(
        f"Accuracy    : {accuracy:.4f}"
    )

    print(
        f"AUC         : {test_auc:.4f}"
    )

    print(
        f"Sensitivity : {sensitivity:.4f}"
    )

    print(
        f"Specificity : {specificity:.4f}"
    )

    print(
        f"Precision   : {precision:.4f}"
    )

    print(
        f"F1          : {f1:.4f}"
    )

    print(

        "Confusion Matrix -> "

        f"TN:{tn} "

        f"FP:{fp} "

        f"FN:{fn} "

        f"TP:{tp}"
    )


    # ========================================================
    # PREDEFINED THRESHOLD ANALYSIS
    #
    # IMPORTANT:
    #
    # These thresholds are NOT selected based on the test set.
    # They are simply reported for analysis.
    # ========================================================

    for threshold in THRESHOLDS:

        threshold_pred = (

            y_prob >= threshold

        ).astype(int)


        tn_t, fp_t, fn_t, tp_t = (

            confusion_matrix(

                y_true,

                threshold_pred,

                labels=[1, 0]

            ).ravel()
        )


        accuracy_t = accuracy_score(

            y_true,

            threshold_pred
        )


        sensitivity_t = (

            tp_t / (tp_t + fn_t)

            if (tp_t + fn_t) > 0

            else 0.0
        )


        specificity_t = (

            tn_t / (tn_t + fp_t)

            if (tn_t + fp_t) > 0

            else 0.0
        )


        precision_t = (

            tp_t / (tp_t + fp_t)

            if (tp_t + fp_t) > 0

            else 0.0
        )


        f1_t = f1_score(

            y_true,

            threshold_pred,

            pos_label=0
        )


        threshold_results[
            threshold
        ][
            "accuracy"
        ].append(
            accuracy_t
        )


        threshold_results[
            threshold
        ][
            "sensitivity"
        ].append(
            sensitivity_t
        )


        threshold_results[
            threshold
        ][
            "specificity"
        ].append(
            specificity_t
        )


        threshold_results[
            threshold
        ][
            "precision"
        ].append(
            precision_t
        )


        threshold_results[
            threshold
        ][
            "f1"
        ].append(
            f1_t
        )


# ============================================================
# 15. CONVERT OUT-OF-FOLD PREDICTIONS
# ============================================================

all_test_true = np.array(
    all_test_true
)

all_test_prob = np.array(
    all_test_prob
)


# ============================================================
# 16. MEAN ± STANDARD DEVIATION
# ============================================================

metric_names = [

    "accuracy",

    "auc",

    "sensitivity",

    "specificity",

    "precision",

    "f1"
]


print("\n\n")
print("============================================================")
print("          FINAL 5-FOLD RESULTS")
print("          MEAN ± STANDARD DEVIATION")
print("============================================================")


for metric in metric_names:

    values = np.array([

        fold[metric]

        for fold in fold_metrics

    ])


    mean_value = np.mean(
        values
    )


    std_value = np.std(
        values,
        ddof=1
    )


    print(

        f"{metric.capitalize():<15}"

        f"{mean_value:.4f} ± {std_value:.4f}"

    )


# ============================================================
# 17. POOLED OUT-OF-FOLD CONFUSION MATRIX
# ============================================================

pooled_predictions = (

    all_test_prob >= 0.50

).astype(int)


pooled_tn, pooled_fp, pooled_fn, pooled_tp = (

    confusion_matrix(

        all_test_true,

        pooled_predictions,

        labels=[1, 0]

    ).ravel()
)


# ============================================================
# 18. POOLED METRICS
# ============================================================

pooled_accuracy = accuracy_score(

    all_test_true,

    pooled_predictions
)


pooled_sensitivity = (

    pooled_tp /

    (
        pooled_tp +
        pooled_fn
    )

)


pooled_specificity = (

    pooled_tn /

    (
        pooled_tn +
        pooled_fp
    )

)


pooled_precision = (

    pooled_tp /

    (
        pooled_tp +
        pooled_fp
    )

)


pooled_f1 = f1_score(

    all_test_true,

    pooled_predictions,

    pos_label=0
)


# ============================================================
# 19. POOLED OUT-OF-FOLD AUC
# ============================================================

# sklearn treats class 1 as positive.
#
# Our melanoma class is class 0.
#
# Therefore use:
#
# 1 - probability of class 1
#
# as melanoma probability.

melanoma_probability = (
    1.0 - all_test_prob
)


pooled_auc = roc_auc_score(

    (all_test_true == 0).astype(int),

    melanoma_probability
)


# ============================================================
# 20. PRINT POOLED RESULTS
# ============================================================

print("\n")
print("============================================================")
print("          POOLED OUT-OF-FOLD TEST RESULTS")
print("============================================================")


print(
    f"Accuracy    : {pooled_accuracy:.4f}"
)

print(
    f"AUC         : {pooled_auc:.4f}"
)

print(
    f"Sensitivity : {pooled_sensitivity:.4f}"
)

print(
    f"Specificity : {pooled_specificity:.4f}"
)

print(
    f"Precision   : {pooled_precision:.4f}"
)

print(
    f"F1          : {pooled_f1:.4f}"
)


print("\nPooled Confusion Matrix:")

print(

    f"TN = {pooled_tn}"

)

print(

    f"FP = {pooled_fp}"

)

print(

    f"FN = {pooled_fn}"

)

print(

    f"TP = {pooled_tp}"

)


# ============================================================
# 21. POOLED THRESHOLD ANALYSIS
#
# Again:
#
# We DO NOT select a threshold based on test performance.
#
# We only report predefined thresholds.
# ============================================================

print("\n")
print("============================================================")
print("          POOLED THRESHOLD ANALYSIS")
print("============================================================")


print(

    f"{'Threshold':<12}"

    f"{'Accuracy':<12}"

    f"{'Sensitivity':<14}"

    f"{'Specificity':<14}"

    f"{'Precision':<12}"

    f"{'F1':<12}"

)


for threshold in THRESHOLDS:

    threshold_predictions = (

        all_test_prob >= threshold

    ).astype(int)


    tn_t, fp_t, fn_t, tp_t = (

        confusion_matrix(

            all_test_true,

            threshold_predictions,

            labels=[1, 0]

        ).ravel()

    )


    accuracy_t = accuracy_score(

        all_test_true,

        threshold_predictions

    )


    sensitivity_t = (

        tp_t /

        (
            tp_t +
            fn_t
        )

    )


    specificity_t = (

        tn_t /

        (
            tn_t +
            fp_t
        )

    )


    precision_t = (

        tp_t /

        (
            tp_t +
            fp_t
        )

    )


    f1_t = f1_score(

        all_test_true,

        threshold_predictions,

        pos_label=0

    )


    print(

        f"{threshold:<12.2f}"

        f"{accuracy_t:<12.4f}"

        f"{sensitivity_t:<14.4f}"

        f"{specificity_t:<14.4f}"

        f"{precision_t:<12.4f}"

        f"{f1_t:<12.4f}"

    )


# ============================================================
# 22. FINAL SUMMARY FOR EASY COPY
# ============================================================

print("\n")
print("============================================================")
print("              FINAL SUMMARY")
print("============================================================")

print(
    f"Mean Accuracy    : "
    f"{np.mean([x['accuracy'] for x in fold_metrics]):.4f}"
)

print(
    f"Mean AUC         : "
    f"{np.mean([x['auc'] for x in fold_metrics]):.4f}"
)

print(
    f"Mean Sensitivity : "
    f"{np.mean([x['sensitivity'] for x in fold_metrics]):.4f}"
)

print(
    f"Mean Specificity : "
    f"{np.mean([x['specificity'] for x in fold_metrics]):.4f}"
)

print(
    f"Mean Precision   : "
    f"{np.mean([x['precision'] for x in fold_metrics]):.4f}"
)

print(
    f"Mean F1          : "
    f"{np.mean([x['f1'] for x in fold_metrics]):.4f}"
)

print("\n")

print(
    "Pooled Accuracy    : "
    f"{pooled_accuracy:.4f}"
)

print(
    "Pooled AUC         : "
    f"{pooled_auc:.4f}"
)

print(
    "Pooled Sensitivity : "
    f"{pooled_sensitivity:.4f}"
)

print(
    "Pooled Specificity : "
    f"{pooled_specificity:.4f}"
)

print(
    "Pooled Precision   : "
    f"{pooled_precision:.4f}"
)

print(
    "Pooled F1          : "
    f"{pooled_f1:.4f}"
)

print("\n")
print("Evaluation completed.")
