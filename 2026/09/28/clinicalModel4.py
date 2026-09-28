from google.colab import drive
drive.mount('/content/drive')

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, roc_auc_score
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.losses import BinaryFocalCrossentropy

print("TensorFlow version:", tf.__version__)

# ==============================
# PARAMETERS
# ==============================
IMG_SIZE = 188
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 1e-4
FOLDS = 5
VAL_FRACTION = 0.2          # NEW: share of each fold's TRAIN images held out for validation
FUSION_LAYER = "block6a_expand_activation"
FOCAL_GAMMA = 2.0
MELANOMA_WEIGHT_MULTIPLIER = 1.5
THRESHOLD = 0.5             # fixed, not tuned on the test fold
SEED = 42

# ==============================
# PATHS
# ==============================
SOURCE_DIR = "/content/drive/MyDrive/UMCG"
SAVE_PATH = "/content/drive/MyDrive/Models/clinical_dual_v4"
CLASSES = ["melanoma", "non_melanoma"]   # melanoma = 0, non_melanoma = 1
os.makedirs(SAVE_PATH, exist_ok=True)

# ==============================
# BUILD FILE LIST (no folder copying needed)
# ==============================
paths, labels = [], []
for idx, cls in enumerate(CLASSES):
    class_dir = os.path.join(SOURCE_DIR, cls)
    for name in sorted(os.listdir(class_dir)):
        paths.append(os.path.join(class_dir, name))
        labels.append(cls)
paths = np.array(paths)
labels = np.array(labels)
print("Total images:", len(paths), "| melanoma:", (labels == "melanoma").sum(),
      "| non_melanoma:", (labels == "non_melanoma").sum())

# ==============================
# EDGE MAP + DUAL MODEL + GENERATOR (unchanged from v3)
# ==============================
def add_edge_map(image):
    image = tf.cast(image, tf.float32)
    image = preprocess_input(image)
    image_exp = tf.expand_dims(image, axis=0)
    gray = tf.image.rgb_to_grayscale(image_exp)
    sobel = tf.image.sobel_edges(gray)
    edge = tf.sqrt(tf.reduce_sum(tf.square(sobel), axis=-1))[0]
    edge = edge / (tf.reduce_max(edge) + 1e-6)
    return image, edge


def create_dual_model(img_size):
    rgb_input = layers.Input(shape=(img_size, img_size, 3), name="rgb_input")
    base_model = EfficientNetB3(include_top=False, weights="imagenet", input_tensor=rgb_input)
    base_model.trainable = False
    for layer in base_model.layers[-20:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

    fusion_layer = base_model.get_layer(FUSION_LAYER)
    feature_extractor = tf.keras.Model(inputs=base_model.input, outputs=fusion_layer.output)
    middle_feature = feature_extractor(rgb_input)

    edge_input = layers.Input(shape=(img_size, img_size, 1), name="edge_input")
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(edge_input)
    x = layers.MaxPooling2D(2, padding="same")(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.Resizing(middle_feature.shape[1], middle_feature.shape[2])(x)

    fused = layers.Concatenate()([middle_feature, x])
    fused = layers.Conv2D(256, 3, activation="relu", padding="same")(fused)
    fused = layers.BatchNormalization()(fused)
    fused = layers.GlobalAveragePooling2D()(fused)
    fused = layers.Dense(256, activation="relu")(fused)
    fused = layers.Dropout(0.5)(fused)
    outputs = layers.Dense(1, activation="sigmoid")(fused)

    model = tf.keras.Model(inputs=[rgb_input, edge_input], outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=BinaryFocalCrossentropy(gamma=FOCAL_GAMMA, apply_class_balancing=False),
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model


class DualImageDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, generator, batch_size, **kwargs):
        super().__init__(**kwargs)
        self.generator = generator
        self.batch_size = batch_size

    def __len__(self):
        return len(self.generator)

    def __getitem__(self, idx):
        x_batch, y_batch = self.generator[idx]
        y_batch = y_batch.reshape(-1, 1)
        x_rgb = np.zeros_like(x_batch, dtype=np.float32)
        x_edge = np.zeros((x_batch.shape[0], x_batch.shape[1], x_batch.shape[2], 1), dtype=np.float32)
        for i in range(x_batch.shape[0]):
            rgb, edge = add_edge_map(x_batch[i])
            x_rgb[i] = rgb
            x_edge[i, :, :, 0] = edge[:, :, 0]
        return (x_rgb, x_edge), y_batch


def make_flow(df, datagen, shuffle):
    return datagen.flow_from_dataframe(
        df, x_col="path", y_col="label",
        target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        class_mode="binary", classes=CLASSES, shuffle=shuffle
    )

# ==============================
# 5-FOLD CROSS-VALIDATION WITH A CLEAN TEST FOLD
# ==============================
train_aug = ImageDataGenerator(
    rotation_range=30, zoom_range=0.2,
    width_shift_range=0.2, height_shift_range=0.2,
    horizontal_flip=True
)
plain = ImageDataGenerator()

results = {"acc": [], "auc": [], "sens": [], "spec": [], "prec": [], "f1": []}

skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

for fold, (trainval_idx, test_idx) in enumerate(skf.split(paths, labels), 1):
    print(f"\n===== Fold {fold} =====")

    # NEW: split the training portion into train + validation.
    # Validation is used ONLY for checkpointing / early stopping / LR reduction.
    tr_idx, val_idx = train_test_split(
        trainval_idx, test_size=VAL_FRACTION,
        stratify=labels[trainval_idx], random_state=SEED
    )

    df_train = pd.DataFrame({"path": paths[tr_idx], "label": labels[tr_idx]})
    df_val   = pd.DataFrame({"path": paths[val_idx], "label": labels[val_idx]})
    df_test  = pd.DataFrame({"path": paths[test_idx], "label": labels[test_idx]})
    print(f"train={len(df_train)} val={len(df_val)} test={len(df_test)}")

    train_base = make_flow(df_train, train_aug, True)
    val_base   = make_flow(df_val, plain, False)
    test_base  = make_flow(df_test, plain, False)

    train_set = DualImageDataGenerator(train_base, BATCH_SIZE)
    val_set   = DualImageDataGenerator(val_base, BATCH_SIZE)
    test_set  = DualImageDataGenerator(test_base, BATCH_SIZE)

    # class weights from the training split only
    cw_values = compute_class_weight("balanced", classes=np.unique(train_base.classes), y=train_base.classes)
    class_weight_dict = {i: w for i, w in enumerate(cw_values)}
    class_weight_dict[0] *= MELANOMA_WEIGHT_MULTIPLIER
    print("class weights:", class_weight_dict)

    model = create_dual_model(IMG_SIZE)
    ckpt_path = os.path.join(SAVE_PATH, f"best_fold{fold}.keras")

    callbacks = [
        ModelCheckpoint(ckpt_path, monitor="val_loss", mode="min", save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=5, min_lr=1e-6, verbose=1),
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
    ]

    model.fit(train_set, epochs=EPOCHS, validation_data=val_set,
              class_weight=class_weight_dict, callbacks=callbacks)

    model = tf.keras.models.load_model(
        ckpt_path, custom_objects={"BinaryFocalCrossentropy": BinaryFocalCrossentropy}
    )

    # ---- TEST FOLD IS SCORED ONCE, AFTER TRAINING IS FINISHED ----
    y_true = test_base.classes            # 0 = melanoma, 1 = non_melanoma
    y_prob = model.predict(test_set, steps=len(test_set)).ravel()
    y_pred = (y_prob >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[1, 0]).ravel()
    acc  = accuracy_score(y_true, y_pred)
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1   = f1_score(y_true, y_pred, pos_label=0)
    # sigmoid output = P(non_melanoma), so use y_true directly (label 1 = non_melanoma)
    auc  = roc_auc_score(y_true, y_prob)

    for k, v in zip(results.keys(), [acc, auc, sens, spec, prec, f1]):
        results[k].append(v)

    print(f"Fold {fold} | Acc {acc:.4f} AUC {auc:.4f} Sens {sens:.4f} Spec {spec:.4f} "
          f"Prec {prec:.4f} F1 {f1:.4f} | TN:{tn} FP:{fp} FN:{fn} TP:{tp}")

# ==============================
# SUMMARY
# ==============================
print("\n================================")
print(f"AVERAGE OVER {FOLDS} FOLDS (threshold = {THRESHOLD}, clean test folds)")
print("================================")
for name, key in [("Accuracy", "acc"), ("AUC", "auc"), ("Sensitivity", "sens"),
                  ("Specificity", "spec"), ("Precision", "prec"), ("F1", "f1")]:
    vals = np.array(results[key])
    print(f"{name:<12}: {vals.mean():.4f}  (std {vals.std():.4f})")