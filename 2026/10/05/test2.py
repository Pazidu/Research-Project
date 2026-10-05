# ============================================================
# CLINICAL MELANOMA DETECTION
#
# EfficientNet-B3 + Sobel Edge Branch + Feature Fusion
#
# FINAL PROPER 5-FOLD EXPERIMENT
#
# OUTER LOOP:
#       5-fold cross-validation
#
# EACH OUTER FOLD:
#
#       136 images -> Development set
#                    |
#              +-----+-----+
#              |           |
#          Training    Validation
#           ~109         ~27
#              |           |
#              +-----+-----+
#                    |
#              Model selection
#              Threshold selection
#                    |
#                    v
#              UNSEEN TEST
#                 34 images
#
#
# IMPORTANT:
#
# TEST SET IS NEVER USED FOR:
#   - model checkpoint selection
#   - early stopping
#   - learning-rate scheduling
#   - threshold selection
#
# Threshold selection:
#
#   1. Evaluate predefined thresholds on VALIDATION
#   2. Require sensitivity >= 80%
#   3. Among qualifying thresholds, select highest specificity
#   4. Freeze threshold
#   5. Evaluate UNSEEN TEST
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
# INNER VALIDATION SPLIT
#
# 20% of development set
#
# 136 development images
# approximately:
#   109 training
#    27 validation
# ------------------------------------------------------------

VAL_SIZE = 0.20


# ------------------------------------------------------------
# EfficientNet fusion layer
# ------------------------------------------------------------

FUSION_LAYER = "block6a_expand_activation"


# ------------------------------------------------------------
# Focal loss
# ------------------------------------------------------------

FOCAL_GAMMA = 2.0


# ------------------------------------------------------------
# Extra melanoma weight
# ------------------------------------------------------------

MELANOMA_WEIGHT_MULTIPLIER = 1.5


# ------------------------------------------------------------
# Threshold candidates
#
# IMPORTANT:
#
# These are NON-MELANOMA probability thresholds because
# sigmoid output corresponds to class 1 = non_melanoma.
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


# ------------------------------------------------------------
# Minimum melanoma sensitivity required during validation
# ------------------------------------------------------------

MIN_VALIDATION_SENSITIVITY = 0.80


# ============================================================
# 5. PATHS
# ============================================================

SOURCE_DIR = (
    "/content/drive/MyDrive/UMCG"
)


SAVE_PATH = (
    "/content/drive/MyDrive/Models/clinical_dual_final"
)


os.makedirs(
    SAVE_PATH,
    exist_ok=True
)


# ============================================================
# CLASS ORDER
#
# VERY IMPORTANT
#
# Keras flow_from_directory uses alphabetical ordering.
#
# melanoma      -> 0
# non_melanoma  -> 1
# ============================================================

CLASSES = [
    "melanoma",
    "non_melanoma"
]


# ============================================================
# 6. COLLECT ALL IMAGES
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


images = np.array(
    images
)

labels = np.array(
    labels
)


# ============================================================
# 7. DATASET INFORMATION
# ============================================================

print("\n")
print("============================================================")
print("                    DATASET INFORMATION")
print("============================================================")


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
# 8. EDGE MAP FUNCTION
# ============================================================

def add_edge_map(image):

    # --------------------------------------------------------
    # Convert image to float32
    # --------------------------------------------------------

    image = tf.cast(
        image,
        tf.float32
    )


    # --------------------------------------------------------
    # EfficientNet preprocessing
    # --------------------------------------------------------

    image = preprocess_input(
        image
    )


    # --------------------------------------------------------
    # Add batch dimension
    # --------------------------------------------------------

    image_exp = tf.expand_dims(
        image,
        axis=0
    )


    # --------------------------------------------------------
    # RGB -> grayscale
    # --------------------------------------------------------

    gray = tf.image.rgb_to_grayscale(
        image_exp
    )


    # --------------------------------------------------------
    # Sobel edge detection
    # --------------------------------------------------------

    sobel = tf.image.sobel_edges(
        gray
    )


    # --------------------------------------------------------
    # Edge magnitude
    # --------------------------------------------------------

    edge = tf.sqrt(
        tf.reduce_sum(
            tf.square(sobel),
            axis=-1
        )
    )[0]


    # --------------------------------------------------------
    # Normalize edge map
    # --------------------------------------------------------

    edge = edge / (
        tf.reduce_max(edge)
        + 1e-6
    )


    return image, edge


# ============================================================
# 9. DUAL-BRANCH MODEL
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


    # Freeze backbone first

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
    # SIGMOID OUTPUT
    #
    # Output = probability of CLASS 1
    #
    # CLASS 1 = non_melanoma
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
# 10. CUSTOM DUAL IMAGE GENERATOR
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
        index
    ):

        # ----------------------------------------------------
        # RGB batch
        # ----------------------------------------------------

        x_batch, y_batch = (

            self.generator[index]

        )


        # ----------------------------------------------------
        # Reshape labels
        # ----------------------------------------------------

        y_batch = y_batch.reshape(
            -1,
            1
        )


        # ----------------------------------------------------
        # RGB storage
        # ----------------------------------------------------

        x_rgb = np.zeros_like(

            x_batch,

            dtype=np.float32

        )


        # ----------------------------------------------------
        # Edge storage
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
        # Generate edge maps
        # ----------------------------------------------------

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
# 11. METRIC HELPER
# ============================================================

def calculate_metrics(
    y_true,
    y_prob,
    threshold
):

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # y_prob = probability of class 1 = non_melanoma
    #
    # If probability >= threshold:
    #       predict non_melanoma (1)
    #
    # Otherwise:
    #       predict melanoma (0)
    # --------------------------------------------------------

    y_pred = (

        y_prob >= threshold

    ).astype(int)


    # --------------------------------------------------------
    # Confusion matrix
    #
    # labels=[1,0]
    #
    # gives:
    #
    # TN FP
    # FN TP
    #
    # where melanoma (0) is treated as positive.
    # --------------------------------------------------------

    tn, fp, fn, tp = (

        confusion_matrix(

            y_true,

            y_pred,

            labels=[1, 0]

        ).ravel()

    )


    # --------------------------------------------------------
    # Sensitivity
    #
    # melanoma recall
    # --------------------------------------------------------

    sensitivity = (

        tp / (tp + fn)

        if (tp + fn) > 0

        else 0.0

    )


    # --------------------------------------------------------
    # Specificity
    # --------------------------------------------------------

    specificity = (

        tn / (tn + fp)

        if (tn + fp) > 0

        else 0.0

    )


    # --------------------------------------------------------
    # Precision
    # --------------------------------------------------------

    precision = (

        tp / (tp + fp)

        if (tp + fp) > 0

        else 0.0

    )


    # --------------------------------------------------------
    # F1
    # --------------------------------------------------------

    f1 = f1_score(

        y_true,

        y_pred,

        pos_label=0

    )


    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    accuracy = accuracy_score(

        y_true,

        y_pred

    )


    return {

        "accuracy": accuracy,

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
# 12. VALIDATION THRESHOLD SELECTION
# ============================================================

def select_threshold(
    y_true,
    y_prob,
    thresholds,
    min_sensitivity=0.80
):

    candidate_results = []


    # --------------------------------------------------------
    # Evaluate every candidate threshold on VALIDATION ONLY
    # --------------------------------------------------------

    for threshold in thresholds:

        metrics = calculate_metrics(

            y_true,

            y_prob,

            threshold

        )


        candidate_results.append({

            "threshold": threshold,

            **metrics

        })


    # --------------------------------------------------------
    # Keep thresholds satisfying minimum sensitivity
    # --------------------------------------------------------

    valid_candidates = [

        result

        for result in candidate_results

        if result["sensitivity"]
        >= min_sensitivity

    ]


    # --------------------------------------------------------
    # If at least one threshold satisfies sensitivity target:
    #
    # Choose the threshold with:
    #
    # 1. highest specificity
    # 2. if tied, highest sensitivity
    # 3. if still tied, highest F1
    # --------------------------------------------------------

    if len(valid_candidates) > 0:

        selected = max(

            valid_candidates,

            key=lambda x: (

                x["specificity"],

                x["sensitivity"],

                x["f1"]

            )

        )


        selection_reason = (

            f"Highest specificity among "
            f"thresholds with sensitivity >= "
            f"{min_sensitivity:.0%}"

        )


    # --------------------------------------------------------
    # Fallback
    #
    # If no threshold reaches 80% sensitivity,
    # choose the threshold with highest sensitivity.
    # --------------------------------------------------------

    else:

        selected = max(

            candidate_results,

            key=lambda x: (

                x["sensitivity"],

                x["specificity"],

                x["f1"]

            )

        )


        selection_reason = (

            "No threshold reached the minimum "
            "sensitivity target; selected highest "
            "validation sensitivity"

        )


    return (

        selected["threshold"],

        selected,

        candidate_results,

        selection_reason

    )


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


# ------------------------------------------------------------
# Validation and test:
#
# NO augmentation
# ------------------------------------------------------------

val_test_gen_base = ImageDataGenerator()


# ============================================================
# 14. OUTER STRATIFIED 5-FOLD
# ============================================================

outer_skf = StratifiedKFold(

    n_splits=FOLDS,

    shuffle=True,

    random_state=SEED

)


# ============================================================
# 15. STORAGE
# ============================================================

fold_results = []

fold_thresholds = []

fold_validation_results = []

fold_test_predictions = []

fold_test_labels = []


# ============================================================
# 16. OUTER FOLD LOOP
# ============================================================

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

    print(
        "============================================================"
    )

    print(
        f"                         FOLD {fold}"
    )

    print(
        "============================================================"
    )


    # ========================================================
    # OUTER DEVELOPMENT SET
    # ========================================================

    development_images = images[
        development_idx
    ]

    development_labels = labels[
        development_idx
    ]


    # ========================================================
    # OUTER UNSEEN TEST SET
    # ========================================================

    test_images = images[
        test_idx
    ]

    test_labels = labels[
        test_idx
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

    print("\n")

    print(
        "Development images:",
        len(development_images)
    )

    print(
        "Training images   :",
        len(train_images)
    )

    print(
        "Validation images :",
        len(val_images)
    )

    print(
        "UNSEEN TEST images:",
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

        melanoma_count = np.sum(
            split_labels == 0
        )


        non_melanoma_count = np.sum(
            split_labels == 1
        )


        print(

            f"{split_name:<12}"

            f"melanoma={melanoma_count}, "

            f"non_melanoma={non_melanoma_count}"

        )


    # ========================================================
    # TEMPORARY FOLD DIRECTORIES
    # ========================================================

    fold_data_dir = os.path.join(

        SAVE_PATH,

        f"fold{fold}_data"

    )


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


    # ========================================================
    # CREATE DIRECTORIES
    # ========================================================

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
    # COPY FUNCTION
    # ========================================================

    def copy_images(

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
    # COPY TRAINING
    # ========================================================

    copy_images(

        train_images,

        train_labels,

        train_dir

    )


    # ========================================================
    # COPY VALIDATION
    # ========================================================

    copy_images(

        val_images,

        val_labels,

        val_dir

    )


    # ========================================================
    # COPY TEST
    # ========================================================

    copy_images(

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
    # NEVER USED DURING TRAINING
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
    # VERIFY CLASS INDICES
    # ========================================================

    print("\nKeras class indices:")

    print(
        train_set_base.class_indices
    )


    # ========================================================
    # CLASS WEIGHTS
    #
    # TRAINING DATA ONLY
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

        int(class_index):

        float(weight)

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

        "\nTraining class weights:",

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
    # VALIDATION AUC ONLY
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
    # LEARNING RATE REDUCTION
    #
    # VALIDATION AUC ONLY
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
    # VALIDATION AUC ONLY
    # ========================================================

    early_stop = EarlyStopping(

        monitor="val_auc",

        mode="max",

        patience=10,

        restore_best_weights=True,

        verbose=1

    )


    # ========================================================
    # TRAIN MODEL
    # ========================================================

    print("\n")

    print(
        "Starting training..."
    )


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

    print("\n")

    print(
        "Loading best validation model..."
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
    # VALIDATION PREDICTIONS
    #
    # THIS IS USED TO SELECT THE THRESHOLD
    #
    # TEST IS NOT TOUCHED
    # ========================================================

    print("\n")

    print(
        "Selecting threshold using VALIDATION set..."
    )


    validation_y_true = (

        val_set_base.classes

    )


    validation_y_prob = (

        model.predict(

            val_set,

            steps=len(val_set),

            verbose=1

        ).ravel()

    )


    # ========================================================
    # SELECT THRESHOLD
    # ========================================================

    (

        selected_threshold,

        selected_validation_result,

        all_validation_threshold_results,

        selection_reason

    ) = select_threshold(

        validation_y_true,

        validation_y_prob,

        THRESHOLDS,

        MIN_VALIDATION_SENSITIVITY

    )


    # ========================================================
    # PRINT VALIDATION THRESHOLD TABLE
    # ========================================================

    print("\n")

    print(
        "------------------------------------------------------------"
    )

    print(
        f"Fold {fold} VALIDATION Threshold Analysis"
    )

    print(
        "------------------------------------------------------------"
    )


    print(

        f"{'Threshold':<12}"

        f"{'Accuracy':<12}"

        f"{'Sensitivity':<14}"

        f"{'Specificity':<14}"

        f"{'Precision':<12}"

        f"{'F1':<12}"

    )


    for result in all_validation_threshold_results:

        print(

            f"{result['threshold']:<12.2f}"

            f"{result['accuracy']:<12.4f}"

            f"{result['sensitivity']:<14.4f}"

            f"{result['specificity']:<14.4f}"

            f"{result['precision']:<12.4f}"

            f"{result['f1']:<12.4f}"

        )


    print("\n")

    print(
        f"Selected validation threshold: "
        f"{selected_threshold:.2f}"
    )


    print(
        f"Selection rule: {selection_reason}"
    )


    print(
        f"Validation sensitivity: "
        f"{selected_validation_result['sensitivity']:.4f}"
    )


    print(
        f"Validation specificity: "
        f"{selected_validation_result['specificity']:.4f}"
    )


    # ========================================================
    # SAVE THRESHOLD
    # ========================================================

    fold_thresholds.append(
        selected_threshold
    )


    fold_validation_results.append(
        selected_validation_result
    )


    # ========================================================
    # NOW AND ONLY NOW:
    #
    # EVALUATE THE UNSEEN TEST SET
    # ========================================================

    print("\n")

    print(
        "============================================================"
    )

    print(
        f"Fold {fold} UNSEEN TEST Evaluation"
    )

    print(
        "============================================================"
    )


    # ========================================================
    # TEST PREDICTIONS
    # ========================================================

    test_y_true = (

        test_set_base.classes

    )


    test_y_prob = (

        model.predict(

            test_set,

            steps=len(test_set),

            verbose=1

        ).ravel()

    )


    # ========================================================
    # STORE OUT-OF-FOLD PREDICTIONS
    # ========================================================

    fold_test_labels.extend(
        test_y_true.tolist()
    )

    fold_test_predictions.extend(
        test_y_prob.tolist()
    )


    # ========================================================
    # APPLY FROZEN VALIDATION THRESHOLD
    #
    # IMPORTANT:
    #
    # This threshold came ONLY from validation.
    # ========================================================

    test_metrics = calculate_metrics(

        test_y_true,

        test_y_prob,

        selected_threshold

    )


    # ========================================================
    # TEST AUC
    #
    # Melanoma is class 0.
    #
    # model output = P(non_melanoma)
    #
    # therefore:
    #
    # P(melanoma) = 1 - P(non_melanoma)
    # ========================================================

    melanoma_probability = (

        1.0 - test_y_prob

    )


    test_auc = roc_auc_score(

        (test_y_true == 0).astype(int),

        melanoma_probability

    )


    # ========================================================
    # SAVE FOLD RESULT
    # ========================================================

    fold_result = {

        "fold": fold,

        "threshold": selected_threshold,

        "accuracy": test_metrics["accuracy"],

        "auc": test_auc,

        "sensitivity": test_metrics["sensitivity"],

        "specificity": test_metrics["specificity"],

        "precision": test_metrics["precision"],

        "f1": test_metrics["f1"],

        "tn": test_metrics["tn"],

        "fp": test_metrics["fp"],

        "fn": test_metrics["fn"],

        "tp": test_metrics["tp"]

    }


    fold_results.append(
        fold_result
    )


    # ========================================================
    # PRINT TEST RESULTS
    # ========================================================

    print("\n")

    print(
        "--------------------------------------------"
    )

    print(
        f"Fold {fold} TEST Results"
    )

    print(
        "--------------------------------------------"
    )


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
        f"{test_auc:.4f}"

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


# ============================================================
# 17. CONVERT OUT-OF-FOLD PREDICTIONS
# ============================================================

all_test_true = np.array(
    fold_test_labels
)

all_test_prob = np.array(
    fold_test_predictions
)


# ============================================================
# 18. PRINT INDIVIDUAL FOLD RESULTS
# ============================================================

print("\n\n")

print(
    "============================================================"
)

print(
    "                 INDIVIDUAL FOLD RESULTS"
)

print(
    "============================================================"
)


print(

    f"{'Fold':<8}"

    f"{'Threshold':<12}"

    f"{'Accuracy':<12}"

    f"{'AUC':<10}"

    f"{'Sensitivity':<14}"

    f"{'Specificity':<14}"

    f"{'Precision':<12}"

    f"{'F1':<10}"

)


for result in fold_results:

    print(

        f"{result['fold']:<8}"

        f"{result['threshold']:<12.2f}"

        f"{result['accuracy']:<12.4f}"

        f"{result['auc']:<10.4f}"

        f"{result['sensitivity']:<14.4f}"

        f"{result['specificity']:<14.4f}"

        f"{result['precision']:<12.4f}"

        f"{result['f1']:<10.4f}"

    )


# ============================================================
# 19. MEAN ± STANDARD DEVIATION
# ============================================================

print("\n\n")

print(
    "============================================================"
)

print(
    "             FINAL 5-FOLD RESULTS"
)

print(
    "             MEAN ± STANDARD DEVIATION"
)

print(
    "============================================================"
)


metric_names = [

    "accuracy",

    "auc",

    "sensitivity",

    "specificity",

    "precision",

    "f1"

]


for metric in metric_names:

    values = np.array([

        result[metric]

        for result in fold_results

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
# 20. THRESHOLD STATISTICS
# ============================================================

threshold_array = np.array(
    fold_thresholds
)


print("\n")

print(
    "Thresholds selected from validation:"
)


print(
    fold_thresholds
)


print(

    f"Mean threshold: "
    f"{np.mean(threshold_array):.4f}"

)


print(

    f"Threshold SD: "
    f"{np.std(threshold_array, ddof=1):.4f}"

)


# ============================================================
# 21. POOLED OUT-OF-FOLD PREDICTIONS
#
# IMPORTANT:
#
# Every image appears exactly ONCE in the outer test sets.
#
# Therefore these are genuine out-of-fold predictions.
# ============================================================

print("\n\n")

print(
    "============================================================"
)

print(
    "             POOLED OUT-OF-FOLD RESULTS"
)

print(
    "============================================================"
)


# ------------------------------------------------------------
# IMPORTANT:
#
# Each fold can have a different validation-selected threshold.
#
# Therefore we need to reconstruct pooled predictions using
# the threshold belonging to each fold.
#
# Since all_test_prob was created fold-by-fold, we reconstruct
# the pooled predictions below using each fold's own threshold.
# ------------------------------------------------------------


pooled_predictions = []

pooled_true = []


for result, fold in zip(

    fold_results,

    range(1, FOLDS + 1)

):

    # Find the corresponding test labels/probabilities
    #
    # Each outer test fold contains exactly:
    #
    # total_images / 5 = 34 images
    #

    start = (

        (fold - 1)

        * len(
            test_idx
        )

    )


# ============================================================
# 22. REBUILD POOLED PREDICTIONS SAFELY
# ============================================================

pooled_true = []

pooled_pred = []

pooled_melanoma_prob = []


prediction_offset = 0


for result in fold_results:

    # Number of test images in this fold
    fold_size = 34


    fold_true = all_test_true[

        prediction_offset:

        prediction_offset + fold_size

    ]


    fold_prob = all_test_prob[

        prediction_offset:

        prediction_offset + fold_size

    ]


    threshold = result[
        "threshold"
    ]


    fold_pred = (

        fold_prob >= threshold

    ).astype(int)


    pooled_true.extend(

        fold_true.tolist()

    )


    pooled_pred.extend(

        fold_pred.tolist()

    )


    pooled_melanoma_prob.extend(

        (
            1.0 - fold_prob
        ).tolist()

    )


    prediction_offset += fold_size


pooled_true = np.array(
    pooled_true
)

pooled_pred = np.array(
    pooled_pred
)

pooled_melanoma_prob = np.array(
    pooled_melanoma_prob
)


# ============================================================
# 23. POOLED CONFUSION MATRIX
# ============================================================

pooled_tn, pooled_fp, pooled_fn, pooled_tp = (

    confusion_matrix(

        pooled_true,

        pooled_pred,

        labels=[1, 0]

    ).ravel()

)


# ============================================================
# 24. POOLED METRICS
# ============================================================

pooled_accuracy = accuracy_score(

    pooled_true,

    pooled_pred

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

    pooled_true,

    pooled_pred,

    pos_label=0

)


# ============================================================
# 25. POOLED AUC
# ============================================================

pooled_auc = roc_auc_score(

    (pooled_true == 0).astype(int),

    pooled_melanoma_prob

)


# ============================================================
# 26. PRINT POOLED RESULTS
# ============================================================

print(

    f"Accuracy    : "
    f"{pooled_accuracy:.4f}"

)


print(

    f"AUC         : "
    f"{pooled_auc:.4f}"

)


print(

    f"Sensitivity : "
    f"{pooled_sensitivity:.4f}"

)


print(

    f"Specificity : "
    f"{pooled_specificity:.4f}"

)


print(

    f"Precision   : "
    f"{pooled_precision:.4f}"

)


print(

    f"F1          : "
    f"{pooled_f1:.4f}"

)


print("\n")

print(
    "Pooled Confusion Matrix:"
)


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
# 27. VALIDATION THRESHOLD SUMMARY
# ============================================================

print("\n\n")

print(
    "============================================================"
)

print(
    "           VALIDATION-SELECTED THRESHOLDS"
)

print(
    "============================================================"
)


for result in fold_results:

    print(

        f"Fold {result['fold']}: "

        f"threshold = "
        f"{result['threshold']:.2f}"

    )


# ============================================================
# 28. FINAL SUMMARY
# ============================================================

print("\n\n")

print(
    "============================================================"
)

print(
    "                  FINAL SUMMARY"
)

print(
    "============================================================"
)


# ------------------------------------------------------------
# Mean ± SD values
# ------------------------------------------------------------

for metric in metric_names:

    values = np.array([

        result[metric]

        for result in fold_results

    ])


    mean_value = np.mean(
        values
    )


    std_value = np.std(

        values,

        ddof=1

    )


    print(

        f"Mean {metric.capitalize():<12}: "

        f"{mean_value:.4f} ± "
        f"{std_value:.4f}"

    )


# ------------------------------------------------------------
# Pooled results
# ------------------------------------------------------------

print("\n")

print(
    "Pooled out-of-fold results:"
)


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


print("\n")

print(
    "============================================================"
)

print(
    "                  EXPERIMENT COMPLETED"
)

print(
    "============================================================"
)

print("\n")

print(
    "Evaluation procedure:"
)

print(
    "5-fold outer CV"
)

print(
    "-> train/validation split"
)

print(
    "-> validation-based model selection"
)

print(
    "-> validation-based threshold selection"
)

print(
    "-> frozen threshold"
)

print(
    "-> unseen test evaluation"
)

print(
    "-> mean ± SD"
)

print(
    "-> pooled out-of-fold results"
)

print("\n")

print(
    "The outer test sets were not used for model or "
    "threshold selection."
)