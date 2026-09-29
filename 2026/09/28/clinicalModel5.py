from google.colab import drive
drive.mount('/content/drive')

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, roc_auc_score, roc_curve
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
VAL_FRACTION = 0.2
FUSION_LAYER = "block6a_expand_activation"
FOCAL_GAMMA = 2.0
MELANOMA_WEIGHT_MULTIPLIER = 1.5
SEED = 42

tf.keras.utils.set_random_seed(SEED)

# ==============================
# PATHS
# ==============================
SOURCE_DIR = "/content/drive/MyDrive/UMCG"
SAVE_PATH = "/content/drive/MyDrive/Models/clinical_dual_v5"
CLASSES = ["melanoma", "non_melanoma"]   # melanoma = 0, non_melanoma = 1
os.makedirs(SAVE_PATH, exist_ok=True)

# ==============================
# FILE LIST
# ==============================
paths, labels = [], []
for cls in CLASSES:
    class_dir = os.path.join(SOURCE_DIR, cls)
    for name in sorted(os.listdir(class_dir)):
        paths.append(os.path.join(class_dir, name))
        labels.append(cls)
paths = np.array(paths)
labels = np.array(labels)
print("Total images:", len(paths), "| melanoma:", (labels == "melanoma").sum(),
      "| non_melanoma:", (labels == "non_melanoma").sum())

# ==============================
# EDGE MAP + DUAL MODEL + GENERATOR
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
# METRIC HELPERS
# ==============================
# The sigmoid output is P(non_melanoma). We convert to P(melanoma) = 1 - p
# so that "melanoma" is the positive class everywhere below.
def metrics_at(y_mel, p_mel, thr):
    """y_mel: 1 = melanoma, 0 = non-melanoma. p_mel: P(melanoma)."""
    pred = (p_mel >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_mel, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = f1_score(y_mel, pred, zero_division=0)
    acc = accuracy_score(y_mel, pred)
    return dict(acc=acc, sens=sens, spec=spec, prec=prec, f1=f1, tn=tn, fp=fp, fn=fn, tp=tp)


def youden_threshold(y_mel, p_mel):
    """Threshold maximising sensitivity + specificity - 1, chosen on VALIDATION data only."""
    fpr, tpr, thr = roc_curve(y_mel, p_mel)
    j = tpr - fpr
    best = np.argmax(j)
    t = thr[best]
    if not np.isfinite(t):      # roc_curve can return inf for the first point
        t = 0.5
    return float(t)

# ==============================
# 5-FOLD CROSS-VALIDATION
# ==============================
train_aug = ImageDataGenerator(
    rotation_range=30, zoom_range=0.2,
    width_shift_range=0.2, height_shift_range=0.2,
    horizontal_flip=True
)
plain = ImageDataGenerator()

skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

per_fold_thr = []      # results at each fold's own validation-chosen threshold
per_fold_05 = []       # results at fixed 0.5, for reference
per_fold_auc = []
pool = {"val_y": [], "val_p": [], "test_y": [], "test_p": [], "fold": []}

for fold, (trainval_idx, test_idx) in enumerate(skf.split(paths, labels), 1):
    print(f"\n===== Fold {fold} =====")

    tr_idx, val_idx = train_test_split(
        trainval_idx, test_size=VAL_FRACTION,
        stratify=labels[trainval_idx], random_state=SEED
    )

    df_train = pd.DataFrame({"path": paths[tr_idx], "label": labels[tr_idx]})
    df_val = pd.DataFrame({"path": paths[val_idx], "label": labels[val_idx]})
    df_test = pd.DataFrame({"path": paths[test_idx], "label": labels[test_idx]})
    print(f"train={len(df_train)} val={len(df_val)} test={len(df_test)}")

    train_base = make_flow(df_train, train_aug, True)
    val_base = make_flow(df_val, plain, False)
    test_base = make_flow(df_test, plain, False)

    train_set = DualImageDataGenerator(train_base, BATCH_SIZE)
    val_set = DualImageDataGenerator(val_base, BATCH_SIZE)
    test_set = DualImageDataGenerator(test_base, BATCH_SIZE)

    cw_values = compute_class_weight("balanced", classes=np.unique(train_base.classes), y=train_base.classes)
    class_weight_dict = {i: w for i, w in enumerate(cw_values)}
    class_weight_dict[0] *= MELANOMA_WEIGHT_MULTIPLIER
    print("class weights:", class_weight_dict)

    model = create_dual_model(IMG_SIZE)
    ckpt_path = os.path.join(SAVE_PATH, f"best_fold{fold}.keras")

    # CHANGED: monitor validation AUC (threshold-independent) instead of val_loss / val_accuracy
    callbacks = [
        ModelCheckpoint(ckpt_path, monitor="val_auc", mode="max", save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.2, patience=5, min_lr=1e-6, verbose=1),
        EarlyStopping(monitor="val_auc", mode="max", patience=15, restore_best_weights=True, verbose=1),
    ]

    model.fit(train_set, epochs=EPOCHS, validation_data=val_set,
              class_weight=class_weight_dict, callbacks=callbacks)

    model = tf.keras.models.load_model(
        ckpt_path, custom_objects={"BinaryFocalCrossentropy": BinaryFocalCrossentropy}
    )

    # ---- predictions (model outputs P(non_melanoma); convert to P(melanoma)) ----
    val_p_mel = 1.0 - model.predict(val_set, steps=len(val_set)).ravel()
    test_p_mel = 1.0 - model.predict(test_set, steps=len(test_set)).ravel()
    val_y_mel = (np.array(val_base.classes) == 0).astype(int)
    test_y_mel = (np.array(test_base.classes) == 0).astype(int)

    # ---- threshold chosen on VALIDATION only, applied to the test fold once ----
    thr = youden_threshold(val_y_mel, val_p_mel)
    r_thr = metrics_at(test_y_mel, test_p_mel, thr)
    r_05 = metrics_at(test_y_mel, test_p_mel, 0.5)
    auc = roc_auc_score(test_y_mel, test_p_mel)

    r_thr["thr"] = thr
    per_fold_thr.append(r_thr)
    per_fold_05.append(r_05)
    per_fold_auc.append(auc)

    for k, arr in [("val_y", val_y_mel), ("val_p", val_p_mel), ("test_y", test_y_mel), ("test_p", test_p_mel)]:
        pool[k].extend(list(arr))
    pool["fold"].extend([fold] * len(test_y_mel))

    print(f"Fold {fold} | AUC {auc:.4f} | val-chosen thr {thr:.3f} | "
          f"Acc {r_thr['acc']:.4f} Sens {r_thr['sens']:.4f} Spec {r_thr['spec']:.4f} "
          f"Prec {r_thr['prec']:.4f} F1 {r_thr['f1']:.4f} | "
          f"TN:{r_thr['tn']} FP:{r_thr['fp']} FN:{r_thr['fn']} TP:{r_thr['tp']}")
    print(f"           at fixed 0.5 | Acc {r_05['acc']:.4f} Sens {r_05['sens']:.4f} Spec {r_05['spec']:.4f}")

# ==============================
# SUMMARIES
# ==============================
def summarize(title, rows, extra_auc=None):
    print("\n================================")
    print(title)
    print("================================")
    if extra_auc is not None:
        a = np.array(extra_auc)
        print(f"{'AUC':<12}: {a.mean():.4f}  (std {a.std():.4f})")
    for name, key in [("Accuracy", "acc"), ("Sensitivity", "sens"), ("Specificity", "spec"),
                      ("Precision", "prec"), ("F1", "f1")]:
        v = np.array([r[key] for r in rows])
        print(f"{name:<12}: {v.mean():.4f}  (std {v.std():.4f})")

summarize(f"A) AVERAGE OVER {FOLDS} FOLDS - threshold chosen per fold on VALIDATION (Youden)",
          per_fold_thr, per_fold_auc)
print("chosen thresholds per fold:", [round(r["thr"], 3) for r in per_fold_thr])

summarize(f"B) AVERAGE OVER {FOLDS} FOLDS - fixed threshold 0.5 (reference)", per_fold_05)

# C) One pooled threshold: chosen on pooled VALIDATION predictions, applied to pooled TEST predictions
pooled_thr = youden_threshold(np.array(pool["val_y"]), np.array(pool["val_p"]))
r_pool = metrics_at(np.array(pool["test_y"]), np.array(pool["test_p"]), pooled_thr)
pooled_auc = roc_auc_score(np.array(pool["test_y"]), np.array(pool["test_p"]))
print("\n================================")
print("C) POOLED over all folds - one threshold chosen on pooled VALIDATION predictions")
print("================================")
print(f"threshold   : {pooled_thr:.3f}")
print(f"AUC         : {pooled_auc:.4f}")
print(f"Accuracy    : {r_pool['acc']:.4f}")
print(f"Sensitivity : {r_pool['sens']:.4f}")
print(f"Specificity : {r_pool['spec']:.4f}")
print(f"Precision   : {r_pool['prec']:.4f}")
print(f"F1          : {r_pool['f1']:.4f}")
print(f"Confusion   : TN:{r_pool['tn']} FP:{r_pool['fp']} FN:{r_pool['fn']} TP:{r_pool['tp']}")

# Save raw predictions so you can re-analyse without re-training
pd.DataFrame(pool["fold"], columns=["fold"]).assign(
    test_y_melanoma=pool["test_y"], test_p_melanoma=pool["test_p"]
).to_csv(os.path.join(SAVE_PATH, "test_predictions.csv"), index=False)
print("\nSaved test predictions to", os.path.join(SAVE_PATH, "test_predictions.csv"))