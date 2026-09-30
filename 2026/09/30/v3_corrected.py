# ============================================================
# 1. MOUNT DRIVE
# ============================================================

from google.colab import drive
drive.mount('/content/drive')


# ============================================================
# 2. IMPORTS
# ============================================================

import os
import random
import numpy as np
import tensorflow as tf

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    accuracy_score,
    roc_auc_score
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

# Your current fusion layer
FUSION_LAYER = "block6a_expand_activation"

# Validation percentage INSIDE each outer training fold
VAL_SIZE = 0.20

# Thresholds are evaluated ONLY after the model is finalized.
THRESHOLDS = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80
]

# Focal loss
FOCAL_GAMMA = 2.0

# Extra melanoma weighting
MELANOMA_WEIGHT_MULTIPLIER = 1.5


# ============================================================
# 5. PATHS
# ============================================================

SOURCE_DIR = "/content/drive/MyDrive/UMCG"

CLASSES = [
    "melanoma",
    "non_melanoma"
]

SAVE_PATH = "/content/drive/MyDrive/Models/clinical_dual_v4"

os.makedirs(SAVE_PATH, exist_ok=True)


# ============================================================
# 6. COLLECT ALL IMAGE PATHS
# ============================================================

images = []
labels = []

for idx, cls in enumerate(CLASSES):

    class_dir = os.path.join(SOURCE_DIR, cls)

    for img_name in sorted(os.listdir(class_dir)):

        img_path = os.path.join(class_dir, img_name)

        if os.path.isfile(img_path):

            images.append(img_path)
            labels.append(idx)


images = np.array(images)
labels = np.array(labels)


print("\n========================================")
print("DATASET")
print("========================================")

print("Total images:", len(images))

for idx, cls in enumerate(CLASSES):
    print(
        f"{cls}:",
        np.sum(labels == idx)
    )


# ============================================================
# 7. EDGE MAP FUNCTION
# ============================================================

def add_edge_map(image):

    image = tf.cast(image, tf.float32)

    # EfficientNet preprocessing
    image = preprocess_input(image)

    # Add batch dimension
    image_exp = tf.expand_dims(image, axis=0)

    # RGB -> grayscale
    gray = tf.image.rgb_to_grayscale(image_exp)

    # Sobel edges
    sobel = tf.image.sobel_edges(gray)

    edge = tf.sqrt(
        tf.reduce_sum(
            tf.square(sobel),
            axis=-1
        )
    )[0]

    # Normalize edge map
    edge = edge / (
        tf.reduce_max(edge) + 1e-6
    )

    return image, edge


# ============================================================
# 8. DUAL BRANCH MODEL
# ============================================================

def create_dual_model(img_size):

    # --------------------------------------------------------
    # RGB BRANCH
    # --------------------------------------------------------

    rgb_input = layers.Input(
        shape=(img_size, img_size, 3),
        name="rgb_input"
    )

    base_model = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_tensor=rgb_input
    )

    # Freeze entire backbone first
    base_model.trainable = False

    # Fine-tune last 20 non-BN layers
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
    # EDGE BRANCH
    # --------------------------------------------------------

    edge_input = layers.Input(
        shape=(img_size, img_size, 1),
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


    # Resize edge features
    x = layers.Resizing(
        middle_feature.shape[1],
        middle_feature.shape[2]
    )(x)


    # --------------------------------------------------------
    # FEATURE FUSION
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

    fused = layers.BatchNormalization()(fused)

    fused = layers.GlobalAveragePooling2D()(fused)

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


    # --------------------------------------------------------
    # FINAL MODEL
    # --------------------------------------------------------

    model = tf.keras.Model(
        inputs=[
            rgb_input,
            edge_input
        ],
        outputs=outputs
    )


    # --------------------------------------------------------
    # FOCAL LOSS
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

        return len(self.generator)


    def __getitem__(self, idx):

        x_batch, y_batch = self.generator[idx]

        y_batch = y_batch.reshape(-1, 1)

        # RGB input
        x_rgb = np.zeros_like(
            x_batch,
            dtype=np.float32
        )

        # Edge input
        x_edge = np.zeros(
            (
                x_batch.shape[0],
                x_batch.shape[1],
                x_batch.shape[2],
                1
            ),
            dtype=np.float32
        )


        for i in range(x_batch.shape[0]):

            rgb, edge = add_edge_map(
                x_batch[i]
            )

            x_rgb[i] = rgb

            x_edge[
                i, :, :, 0
            ] = edge[:, :, 0]


        return (
            x_rgb,
            x_edge
        ), y_batch


# ============================================================
# 10. METRICS STORAGE
# ============================================================

accuracies = []
aucs = []

sensitivities = []
specificities = []

precisions = []
f1_scores = []


# Threshold results
threshold_results = {

    t: {
        "acc": [],
        "sens": [],
        "spec": [],
        "prec": [],
        "f1": []
    }

    for t in THRESHOLDS
}


# ============================================================
# 11. IMAGE DATA GENERATORS
# ============================================================

train_gen_base = ImageDataGenerator(

    rotation_range=30,

    zoom_range=0.2,

    width_shift_range=0.2,

    height_shift_range=0.2,

    horizontal_flip=True
)


# Validation and test:
# NO augmentation
val_test_gen_base = ImageDataGenerator()


# ============================================================
# 12. OUTER 5-FOLD CROSS VALIDATION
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
    1
):

    print("\n")
    print("====================================================")
    print(f"                    FOLD {fold}")
    print("====================================================")


    # ========================================================
    # OUTER TEST SET
    # ========================================================

    test_images = images[test_idx]

    test_labels = labels[test_idx]


    # ========================================================
    # DEVELOPMENT SET
    #
    # This contains ONLY images that can be used during
    # model development.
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

    train_images, val_images, train_labels, val_labels = (
        train_test_split(

            development_images,

            development_labels,

            test_size=VAL_SIZE,

            stratify=development_labels,

            random_state=SEED
        )
    )


    print("\nDataset split:")

    print(
        f"Train      : {len(train_images)}"
    )

    print(
        f"Validation : {len(val_images)}"
    )

    print(
        f"Test       : {len(test_images)}"
    )


    # ========================================================
    # PRINT CLASS DISTRIBUTION
    # ========================================================

    print("\nClass distribution:")

    for name, y in [
        ("Train", train_labels),
        ("Validation", val_labels),
        ("Test", test_labels)
    ]:

        melanoma_count = np.sum(
            y == 0
        )

        non_melanoma_count = np.sum(
            y == 1
        )

        print(
            f"{name}: "
            f"melanoma={melanoma_count}, "
            f"non_melanoma={non_melanoma_count}"
        )


    # ========================================================
    # CREATE DIRECTORY STRUCTURE FOR THIS FOLD
    # ========================================================

    fold_path = os.path.join(
        SAVE_PATH,
        f"fold{fold}_data"
    )

    # Create temporary directories
    train_dir = os.path.join(
        fold_path,
        "train"
    )

    val_dir = os.path.join(
        fold_path,
        "val"
    )

    test_dir = os.path.join(
        fold_path,
        "test"
    )


    for directory in [
        train_dir,
        val_dir,
        test_dir
    ]:

        for cls in CLASSES:

            os.makedirs(
                os.path.join(
                    directory,
                    cls
                ),
                exist_ok=True
            )


    # ========================================================
    # COPY FILES
    # ========================================================

    def copy_images(
        image_paths,
        image_labels,
        destination
    ):

        for img_path, label in zip(
            image_paths,
            image_labels
        ):

            cls = CLASSES[label]

            filename = os.path.basename(
                img_path
            )

            destination_path = os.path.join(
                destination,
                cls,
                filename
            )

            # Avoid duplicate copy
            if not os.path.exists(
                destination_path
            ):

                import shutil

                shutil.copy2(
                    img_path,
                    destination_path
                )


    copy_images(
        train_images,
        train_labels,
        train_dir
    )

    copy_images(
        val_images,
        val_labels,
        val_dir
    )

    copy_images(
        test_images,
        test_labels,
        test_dir
    )


    # ========================================================
    # TRAIN GENERATOR
    # ========================================================

    train_set_base = train_gen_base.flow_from_directory(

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


    # ========================================================
    # VALIDATION GENERATOR
    # ========================================================

    val_set_base = val_test_gen_base.flow_from_directory(

        val_dir,

        target_size=(
            IMG_SIZE,
            IMG_SIZE
        ),

        batch_size=BATCH_SIZE,

        class_mode="binary",

        shuffle=False
    )


    # ========================================================
    # TEST GENERATOR
    #
    # NEVER USED FOR CHECKPOINTING OR EARLY STOPPING
    # ========================================================

    test_set_base = val_test_gen_base.flow_from_directory(

        test_dir,

        target_size=(
            IMG_SIZE,
            IMG_SIZE
        ),

        batch_size=BATCH_SIZE,

        class_mode="binary",

        shuffle=False
    )


    # Convert to dual-input generators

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

    class_weight_values = compute_class_weight(

        class_weight="balanced",

        classes=np.unique(
            train_labels
        ),

        y=train_labels
    )


    class_weight_dict = {

        i: w

        for i, w in enumerate(
            class_weight_values
        )
    }


    # Extra melanoma weighting
    class_weight_dict[0] *= (
        MELANOMA_WEIGHT_MULTIPLIER
    )


    print(
        "\nClass weights:",
        class_weight_dict
    )


    # ========================================================
    # CREATE NEW MODEL
    # ========================================================

    model = create_dual_model(
        IMG_SIZE
    )


    # ========================================================
    # CHECKPOINT
    #
    # IMPORTANT:
    # MONITORS VALIDATION ONLY
    # ========================================================

    checkpoint_path = os.path.join(

        SAVE_PATH,

        f"best_fold{fold}_{FUSION_LAYER}.keras"
    )


    ckpt = ModelCheckpoint(

        filepath=checkpoint_path,

        monitor="val_accuracy",

        save_best_only=True,

        mode="max",

        verbose=1
    )


    # ========================================================
    # LEARNING RATE REDUCTION
    #
    # ALSO VALIDATION ONLY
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
    #
    # ALSO VALIDATION ONLY
    # ========================================================

    early_stop = EarlyStopping(

        monitor="val_loss",

        patience=10,

        restore_best_weights=True,

        verbose=1
    )


    # ========================================================
    # TRAIN
    # ========================================================

    history = model.fit(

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
    # LOAD BEST VALIDATION MODEL
    # ========================================================

    model = tf.keras.models.load_model(

        checkpoint_path,

        custom_objects={
            "BinaryFocalCrossentropy":
            BinaryFocalCrossentropy
        }
    )


    print(
        f"\nBest validation model loaded for fold {fold}"
    )


    # ========================================================
    # IMPORTANT:
    #
    # ONLY NOW DO WE TOUCH THE TEST SET
    # ========================================================


    # ========================================================
    # TEST EVALUATION
    # ========================================================

    test_loss, test_acc, test_auc = model.evaluate(

        test_set,

        verbose=1
    )


    # Save test metrics
    accuracies.append(
        test_acc
    )

    aucs.append(
        test_auc
    )


    # ========================================================
    # TEST PREDICTIONS
    # ========================================================

    y_true = test_set_base.classes

    y_prob = model.predict(
        test_set,
        steps=len(test_set),
        verbose=1
    ).ravel()


    # ========================================================
    # DEFAULT THRESHOLD = 0.50
    # ========================================================

    y_pred = (
        y_prob >= 0.50
    ).astype(int)


    # Because:
    #
    # class 0 = melanoma
    # class 1 = non_melanoma
    #
    # confusion_matrix(labels=[1,0])
    # gives:
    #
    # TN, FP, FN, TP
    #
    # with melanoma treated as positive.


    tn, fp, fn, tp = confusion_matrix(

        y_true,

        y_pred,

        labels=[1, 0]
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


    f1 = f1_score(

        y_true,

        y_pred,

        pos_label=0
    )


    sensitivities.append(
        sensitivity
    )

    specificities.append(
        specificity
    )

    precisions.append(
        precision
    )

    f1_scores.append(
        f1
    )


    # ========================================================
    # PRINT FOLD RESULTS
    # ========================================================

    print("\n--------------------------------------------")

    print(
        f"Fold {fold} TEST Results"
    )

    print("--------------------------------------------")

    print(
        f"Accuracy    : {test_acc:.4f}"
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
        f"Confusion Matrix -> "
        f"TN:{tn} "
        f"FP:{fp} "
        f"FN:{fn} "
        f"TP:{tp}"
    )


    # ========================================================
    # THRESHOLD ANALYSIS
    #
    # IMPORTANT:
    #
    # We are NOT selecting a threshold here.
    #
    # We simply report the performance at different
    # predefined thresholds.
    #
    # This avoids choosing the "best" threshold using
    # the test data.
    # ========================================================

    for t in THRESHOLDS:

        y_pred_t = (
            y_prob >= t
        ).astype(int)


        tn_t, fp_t, fn_t, tp_t = confusion_matrix(

            y_true,

            y_pred_t,

            labels=[1, 0]

        ).ravel()


        sens_t = (

            tp_t / (tp_t + fn_t)

            if (tp_t + fn_t) > 0

            else 0.0
        )


        spec_t = (

            tn_t / (tn_t + fp_t)

            if (tn_t + fp_t) > 0

            else 0.0
        )


        prec_t = (

            tp_t / (tp_t + fp_t)

            if (tp_t + fp_t) > 0

            else 0.0
        )


        f1_t = f1_score(

            y_true,

            y_pred_t,

            pos_label=0
        )


        acc_t = accuracy_score(

            y_true,

            y_pred_t
        )


        threshold_results[t]["acc"].append(
            acc_t
        )

        threshold_results[t]["sens"].append(
            sens_t
        )

        threshold_results[t]["spec"].append(
            spec_t
        )

        threshold_results[t]["prec"].append(
            prec_t
        )

        threshold_results[t]["f1"].append(
            f1_t
        )


# ============================================================
# 13. FINAL RESULTS
# ============================================================

print("\n")
print("============================================================")
print(f"       FINAL {FOLDS}-FOLD UNSEEN TEST RESULTS")
print("============================================================")


print(
    f"Accuracy    : {np.mean(accuracies):.4f}"
)

print(
    f"AUC         : {np.mean(aucs):.4f}"
)

print(
    f"Sensitivity : {np.mean(sensitivities):.4f}"
)

print(
    f"Specificity : {np.mean(specificities):.4f}"
)

print(
    f"Precision   : {np.mean(precisions):.4f}"
)

print(
    f"F1          : {np.mean(f1_scores):.4f}"
)


# ============================================================
# 14. THRESHOLD RESULTS
# ============================================================

print("\n")
print("============================================================")
print("     PREDEFINED THRESHOLD ANALYSIS")
print("============================================================")

print(
    f"{'Threshold':<12}"
    f"{'Accuracy':<12}"
    f"{'Sensitivity':<14}"
    f"{'Specificity':<14}"
    f"{'Precision':<12}"
    f"{'F1':<12}"
)


for t, vals in threshold_results.items():

    print(

        f"{t:<12.2f}"

        f"{np.mean(vals['acc']):<12.4f}"

        f"{np.mean(vals['sens']):<14.4f}"

        f"{np.mean(vals['spec']):<14.4f}"

        f"{np.mean(vals['prec']):<12.4f}"

        f"{np.mean(vals['f1']):<12.4f}"
    )