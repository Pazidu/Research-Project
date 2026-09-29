from google.colab import drive
drive.mount('/content/drive')

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, roc_auc_score, roc_curve
from tensorflow.keras import layers, regularizers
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
FOCAL_GAMMA = 2.0
MELANOMA_WEIGHT_MULTIPLIER = 1.5
SEED = 42

# --- NEW: capacity / regularization changes ---
UNFREEZE_LAST_N = 10        # CHANGED: was 20 in v3/v4/v5
L2_REG = 1e-4                # NEW: weight decay on the dense layers
SE_REDUCTION = 24            # matches the paper's channel-attention reduction ratio

tf.keras.utils.set_random_seed(SEED)

# ==============================
# PATHS
# ==============================
SOURCE_DIR = "/content/drive/MyDrive/UMCG"
SAVE_PATH = "/content/drive/MyDrive/Models/clinical_se_v6"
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
# SINGLE-BRANCH MODEL WITH CHANNEL ATTENTION (matches the paper's design)
# ==============================
def create_se_model(img_size):
    inputs = layers.Input(shape=(img_size, img_size, 3), name="rgb_input")

    base_model = EfficientNetB3(include_top=False, weights="imagenet", input_tensor=inputs)
    base_model.trainable = True
    # CHANGED: unfreeze fewer layers than before (was last 20)
    for layer in base_model.layers[:-UNFREEZE_LAST_N]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    x = base_model.output
    channels = x.shape[-1]

    # ---- Channel (SE) Attention Module, same design as the paper's Fig.6 ----
    se = layers.GlobalAveragePooling2D(name="se_gap")(x)
    se = layers.Reshape((1, 1, channels))(se)
    se = layers.Dense(channels // SE_REDUCTION, activation="swish",
                       kernel_initializer="he_normal", use_bias=False)(se)
    se = layers.Dense(channels, activation="sigmoid",
                       kernel_initializer="he_normal", use_bias=False)(se)
    x = layers.Multiply(name="se_scale")([x, se])

    x = layers.GlobalAveragePooling2D(name="avg_pool")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    # NEW: L2 regularization on the classifier dense layer
    outputs = layers.Dense(1, activation="sigmoid",
                            kernel_regularizer=regularizers.l2(L2_REG))(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=BinaryFocalCrossentropy(gamma=FOCAL_GAMMA, apply_class_balancing=False),
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model


def make_flow(df, datagen, shuffle):
    return datagen.flow_from_dataframe(
        df, x_col="path", y_col="label",
        target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        class_mode="binary", classes=CLASSES, shuffle=shuffle
    )

# ==============================
# METRIC HELPERS
# ==============================
def metrics_at(y_mel, p_mel, thr):
    pred = (p_mel >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_mel, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = f1_score(y_mel, pred, zero_division=0)
    acc = accuracy_score(y_mel, pred)
    return dict(acc=acc, sens=sens, spec=spec, prec=prec, f1=f1, tn=tn, fp=fp, fn=fn, tp=tp)


def youden_threshold(y_mel, p_mel):
    fpr, tpr, thr = roc_curve(y_mel, p_mel)
    j = tpr - fpr
    best = np.argmax(j)
    t = thr[best]
    if not np.isfinite(t):
        t = 0.5
    return float(t)

# ==============================
# 5-FOLD CROSS-VALIDATION
# ==============================
train_aug = ImageDataGenerator(
    rotation_range=30, zoom_range=0.2,
    width_shift_range=0.2, height_shift_range=0.2,
    brightness_range=[0.8, 1.2],   # NEW: lighting variation for clinical images
    horizontal_flip=True
)
plain = ImageDataGenerator()

skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

per_fold_thr = []
per_fold_05 = []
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

    train_set = make_flow(df_train, train_aug, True)
    val_set = make_flow(df_val, plain, False)
    test_set = make_flow(df_test, plain, False)

    cw_values = compute_class_weight("balanced", classes=np.unique(train_set.classes), y=train_set.classes)
    class_weight_dict = {i: w for i, w in enumerate(cw_values)}
    class_weight_dict[0] *= MELANOMA_WEIGHT_MULTIPLIER
    print("class weights:", class_weight_dict)

    model = create_se_model(IMG_SIZE)
    ckpt_path = os.path.join(SAVE_PATH, f"best_fold{fold}.keras")

    callbacks = [
        ModelCheckpoint(ckpt_path, monitor="val_auc", mode="max", save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.2, patience=5, min_lr=1e-6, verbose=1),
        EarlyStopping(monitor="val_auc", mode="max", patience=15, restore_best_weights=True, verbose=1),
    ]

    model.fit(train_set, epochs=EPOCHS, validation_data=val_set,
              class_weight=class_weight_dict, callbacks=callbacks)

    model = tf.keras.models.load_model(ckpt_path)

    # model output here is P(non_melanoma) too (class 1 = non_melanoma), so convert
    val_p_mel = 1.0 - model.predict(val_set, steps=len(val_set)).ravel()
    test_p_mel = 1.0 - model.predict(test_set, steps=len(test_set)).ravel()
    val_y_mel = (np.array(val_set.classes) == 0).astype(int)
    test_y_mel = (np.array(test_set.classes) == 0).astype(int)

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

pd.DataFrame(pool["fold"], columns=["fold"]).assign(
    test_y_melanoma=pool["test_y"], test_p_melanoma=pool["test_p"]
).to_csv(os.path.join(SAVE_PATH, "test_predictions.csv"), index=False)
print("\nSaved test predictions to", os.path.join(SAVE_PATH, "test_predictions.csv"))