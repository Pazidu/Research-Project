# ============================================================
# STEP 3
# FOLD 1 - CORRECTED EFFICIENTNET-B3 + CHANNEL ATTENTION
# ============================================================

import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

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

# Number of final EfficientNet layers to fine-tune.
# The paper says this was selected experimentally.
FINE_TUNE_LAYERS = 50

DATASET_PATH = "/content/drive/MyDrive/UMCG"

FOLD_PATH = os.path.join(
    DATASET_PATH,
    "kfolddata"
)

FOLD_NUMBER = 1

MODEL_DIR = os.path.join(
    DATASET_PATH,
    "models",
    f"fold{FOLD_NUMBER}"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow:", tf.__version__)


# ============================================================
# 3. LOAD FOLD 1 DATA
# ============================================================

fold_dir = os.path.join(
    FOLD_PATH,
    f"fold{FOLD_NUMBER}"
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

print("\nTrain CSV:")
print(train_csv)

print("\nTest CSV:")
print(test_csv)


if not os.path.exists(train_csv):
    raise FileNotFoundError(
        f"Train CSV not found:\n{train_csv}\n"
        "Please run the 5-fold split code first."
    )

if not os.path.exists(test_csv):
    raise FileNotFoundError(
        f"Test CSV not found:\n{test_csv}\n"
        "Please run the 5-fold split code first."
    )


train_df = pd.read_csv(train_csv)
test_df = pd.read_csv(test_csv)


# ============================================================
# 4. CHECK DATA
# ============================================================

print("\n" + "=" * 60)
print("ORIGINAL FOLD 1 DATA")
print("=" * 60)

print("Outer training images:", len(train_df))
print("Outer test images    :", len(test_df))

print("\nOuter training labels:")
print(train_df["class_name"].value_counts())

print("\nOuter test labels:")
print(test_df["class_name"].value_counts())


# ============================================================
# 5. CREATE INNER TRAIN / VALIDATION SPLIT
# ============================================================

inner_train_df, valid_df = train_test_split(
    train_df,

    test_size=0.20,

    stratify=train_df["label"],

    random_state=SEED
)


# Reset indices
inner_train_df = inner_train_df.reset_index(drop=True)
valid_df = valid_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)


print("\n" + "=" * 60)
print("INNER TRAIN / VALIDATION SPLIT")
print("=" * 60)

print("Training   :", len(inner_train_df))
print("Validation :", len(valid_df))
print("Outer Test :", len(test_df))

print("\nTraining labels:")
print(inner_train_df["class_name"].value_counts())

print("\nValidation labels:")
print(valid_df["class_name"].value_counts())

print("\nTest labels:")
print(test_df["class_name"].value_counts())


# ============================================================
# 6. DATA AUGMENTATION
# ============================================================

# TRAINING ONLY
train_datagen = ImageDataGenerator(

    rotation_range=10,

    width_shift_range=0.2,

    height_shift_range=0.2,

    shear_range=0.2,

    zoom_range=0.2,

    horizontal_flip=True
)


# VALIDATION / TEST:
# NO augmentation
valid_datagen = ImageDataGenerator()
test_datagen = ImageDataGenerator()


# ============================================================
# 7. CREATE TRAINING GENERATOR
# ============================================================

train_generator = train_datagen.flow_from_dataframe(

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

    seed=SEED,

    interpolation="bicubic"
)


# ============================================================
# 8. CREATE VALIDATION GENERATOR
# ============================================================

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


# ============================================================
# 9. CREATE TEST GENERATOR
# ============================================================

test_generator = test_datagen.flow_from_dataframe(

    dataframe=test_df,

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


print("\n" + "=" * 60)
print("GENERATORS CREATED")
print("=" * 60)

print(
    "Training batches   :",
    len(train_generator)
)

print(
    "Validation batches :",
    len(validation_generator)
)

print(
    "Test batches       :",
    len(test_generator)
)


# ============================================================
# 10. CREATE EFFICIENTNET-B3
# ============================================================

inputs = layers.Input(
    shape=(
        IMAGE_SIZE,
        IMAGE_SIZE,
        3
    ),
    name="input_image"
)


base_model = EfficientNetB3(

    include_top=False,

    weights="imagenet",

    input_tensor=inputs
)


# ============================================================
# 11. FREEZE ALL EFFICIENTNET LAYERS
# ============================================================

base_model.trainable = False


# ============================================================
# 12. FINE-TUNE LAST FEW LAYERS
# ============================================================

for layer in base_model.layers[-FINE_TUNE_LAYERS:]:

    # Keep Batch Normalization frozen
    if not isinstance(
        layer,
        layers.BatchNormalization
    ):

        layer.trainable = True


# ============================================================
# 13. EFFICIENTNET FEATURE MAP
# ============================================================

x = base_model.output

print("\nEfficientNet feature map shape:", x.shape)


# ============================================================
# 14. CHANNEL ATTENTION MODULE
# ============================================================

# EfficientNet-B3 output channels
C = int(x.shape[-1])

# Paper uses r = 24
r = 24

# C/r = 1536/24 = 64
reduced_channels = C // r


print("\nChannel Attention:")
print("C =", C)
print("r =", r)
print("C/r =", reduced_channels)


# ------------------------------------------------------------
# Global Average Pooling
# ------------------------------------------------------------

attention = layers.GlobalAveragePooling2D(
    name="cam_gap"
)(x)


# ------------------------------------------------------------
# Reshape
# ------------------------------------------------------------

attention = layers.Reshape(
    (1, 1, C),
    name="cam_reshape"
)(attention)


# ------------------------------------------------------------
# First FC layer
# ------------------------------------------------------------

attention = layers.Dense(

    reduced_channels,

    activation="swish",

    kernel_initializer="he_normal",

    use_bias=False,

    name="cam_fc_1"

)(attention)


# ------------------------------------------------------------
# Second FC layer
# ------------------------------------------------------------

attention = layers.Dense(

    C,

    activation="sigmoid",

    kernel_initializer="he_normal",

    use_bias=False,

    name="cam_fc_2"

)(attention)


# ------------------------------------------------------------
# Element-wise multiplication
# ------------------------------------------------------------

x = layers.Multiply(
    name="channel_attention"
)([
    x,
    attention
])


# ============================================================
# 15. GLOBAL AVERAGE POOLING
# ============================================================

x = layers.GlobalAveragePooling2D(
    name="global_average_pooling"
)(x)


# ============================================================
# 16. FINAL CLASSIFIER
# ============================================================

# Binary output:
# 0 = non_melanoma
# 1 = melanoma

outputs = layers.Dense(
    1,
    activation="sigmoid",
    name="melanoma_probability"
)(x)


# ============================================================
# 17. CREATE COMPLETE MODEL
# ============================================================

model = tf.keras.Model(

    inputs=inputs,

    outputs=outputs,

    name="EfficientNetB3_CAM_UMCG"
)


# ============================================================
# 18. COMPILE
# ============================================================

optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE
)


model.compile(

    optimizer=optimizer,

    loss="binary_crossentropy",

    metrics=[
        "accuracy"
    ]
)


# ============================================================
# 19. MODEL SUMMARY
# ============================================================

print("\n")
model.summary()


# ============================================================
# 20. SHOW TRAINABLE LAYERS
# ============================================================

trainable_count = np.sum([
    int(layer.trainable)
    for layer in model.layers
])

print("\nTrainable layers:", trainable_count)


# ============================================================
# 21. CALLBACKS
# ============================================================

checkpoint_path = os.path.join(
    MODEL_DIR,
    "best_model.keras"
)


checkpoint = tf.keras.callbacks.ModelCheckpoint(

    filepath=checkpoint_path,

    monitor="val_accuracy",

    mode="max",

    save_best_only=True,

    verbose=1
)


reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=8,

    min_lr=1e-6,

    verbose=1
)


early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_accuracy",

    mode="max",

    patience=15,

    restore_best_weights=False,

    verbose=1
)


# ============================================================
# 22. TRAIN
# ============================================================

print("\n")
print("=" * 60)
print("STARTING FOLD 1 TRAINING")
print("=" * 60)

history = model.fit(

    train_generator,

    validation_data=validation_generator,

    epochs=EPOCHS,

    callbacks=[
        checkpoint,
        reduce_lr,
        early_stopping
    ],

    verbose=1
)


# ============================================================
# 23. LOAD BEST VALIDATION MODEL
# ============================================================

print("\n")
print("=" * 60)
print("LOADING BEST MODEL")
print("=" * 60)

model = tf.keras.models.load_model(
    checkpoint_path
)


print(
    "Best model loaded from:",
    checkpoint_path
)


# ============================================================
# 24. VALIDATION PREDICTIONS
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
# 25. VALIDATION ACCURACY AT THRESHOLD 0.5
# ============================================================

validation_predictions = (
    validation_probabilities >= 0.5
).astype(int)

validation_accuracy = np.mean(
    validation_predictions
    == validation_true
)


print("\nValidation accuracy @ 0.50:")
print(
    f"{validation_accuracy:.4f}"
)


# ============================================================
# 26. OUTER TEST PREDICTIONS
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
# 27. TEST PREDICTIONS @ 0.50
# ============================================================

test_predictions = (
    test_probabilities >= 0.5
).astype(int)


# ============================================================
# 28. TEST METRICS
# ============================================================

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    specificity_score
)
