# Lightweight controlled augmentation comparison: UMCG EfficientNetB3 + CAM
# Protocol: same predefined 5 outer folds, same held-out images, same model
# initialization seed, same fine-tuning depth and epoch count for both policies.
# This intentionally skips inner hyperparameter search to reduce runtime.
# Results folder: UMCG/CAM_Controlled_Augmentation_Lite

from google.colab import drive
drive.mount("/content/drive")

import os, gc, json, random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    accuracy_score, confusion_matrix, recall_score, precision_score,
    f1_score, roc_auc_score, average_precision_score
)

# -------------------- Configuration --------------------
SEED = 42
DATA = "/content/drive/MyDrive/UMCG"
SPLITS = os.path.join(DATA, "NestedCV_CAM_FineTuneSelection", "splits")
OUT = os.path.join(DATA, "CAM_Controlled_Augmentation_Lite")
IMG = 188
BATCH = 8
LR = 1e-4
OUTER_FOLDS = 5
FIXED_FINE_TUNE_LAYERS = 150
FIXED_EPOCHS = 10
THRESHOLD = 0.5
CAM_REDUCTION_RATIO = 24
POLICIES = ["original", "lighter"]

AUG = {
    "original": dict(
        rotation_range=10, width_shift_range=0.2, height_shift_range=0.2,
        shear_range=0.2, zoom_range=0.2, horizontal_flip=True
    ),
    "lighter": dict(
        rotation_range=10, width_shift_range=0.1, height_shift_range=0.1,
        shear_range=0.05, zoom_range=0.1, horizontal_flip=True
    ),
}
os.makedirs(OUT, exist_ok=True)

CONFIG = {
    "seed": SEED, "image_size": IMG, "batch_size": BATCH,
    "learning_rate": LR, "outer_folds": OUTER_FOLDS,
    "fixed_fine_tune_layers": FIXED_FINE_TUNE_LAYERS,
    "fixed_epochs": FIXED_EPOCHS, "threshold": THRESHOLD,
    "cam_reduction_ratio": CAM_REDUCTION_RATIO, "policies": POLICIES,
    "augmentation": AUG, "model": "EfficientNetB3+CAM",
    "protocol_note": (
        "Lightweight paired augmentation comparison. No inner hyperparameter "
        "search. Both policies use the same fixed depth/epochs per outer fold."
    )
}
config_path = os.path.join(OUT, "experiment_config.json")
if os.path.exists(config_path):
    with open(config_path) as f:
        if json.load(f) != CONFIG:
            raise ValueError(
                "Saved configuration differs. Do not change settings in this "
                "folder; use a new output folder for a different experiment."
            )
else:
    with open(config_path, "w") as f:
        json.dump(CONFIG, f, indent=2)

for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

print("TensorFlow:", tf.__version__)
print("GPU devices:", tf.config.list_physical_devices("GPU"))

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

def save_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)

# -------------------- Load and validate the existing splits --------------------
master_path = os.path.join(SPLITS, "master_dataset.csv")
if not os.path.isfile(master_path):
    raise FileNotFoundError(
        f"Missing {master_path}. The existing test17 split files are required."
    )

master = pd.read_csv(master_path)
master["filepath"] = master["filepath"].astype(str)
master["label"] = master["label"].astype(int)
if len(master) != 170 or master["filepath"].nunique() != 170:
    raise ValueError(f"Expected 170 unique images; found {len(master)} rows.")
missing = [p for p in master["filepath"] if not os.path.isfile(p)]
if missing:
    raise FileNotFoundError(f"Image file missing: {missing[0]}")

master_paths = set(master.filepath)
outer_data = {}
for fold in range(1, OUTER_FOLDS + 1):
    fold_dir = os.path.join(SPLITS, f"outer_fold_{fold}")
    train_path = os.path.join(fold_dir, "outer_train.csv")
    test_path = os.path.join(fold_dir, "outer_test.csv")
    if not (os.path.isfile(train_path) and os.path.isfile(test_path)):
        raise FileNotFoundError(f"Missing train/test split CSV for outer fold {fold}.")
    tr = pd.read_csv(train_path)
    te = pd.read_csv(test_path)
    for df in (tr, te):
        df["filepath"] = df["filepath"].astype(str)
        df["label"] = df["label"].astype(int)
    if set(tr.filepath) & set(te.filepath):
        raise ValueError(f"Fold {fold} has train/test overlap.")
    if set(tr.filepath) | set(te.filepath) != master_paths:
        raise ValueError(f"Fold {fold} does not partition all 170 images.")
    if len(te) != 34:
        raise ValueError(f"Fold {fold}: expected 34 test images; got {len(te)}.")
    outer_data[fold] = (tr.reset_index(drop=True), te.reset_index(drop=True))
    print(f"Fold {fold}: train={len(tr)}, test={len(te)}, positives={int(te.label.sum())}")

def create_model():
    inp = layers.Input((IMG, IMG, 3), name="input_image")
    backbone = EfficientNetB3(
        include_top=False, weights="imagenet", input_tensor=inp
    )
    for layer in backbone.layers:
        layer.trainable = False
    for layer in backbone.layers[-FIXED_FINE_TUNE_LAYERS:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

    x = backbone.output
    channels = int(x.shape[-1])
    reduced = max(1, channels // CAM_REDUCTION_RATIO)
    attention = layers.GlobalAveragePooling2D(name="cam_gap")(x)
    attention = layers.Reshape((1, 1, channels), name="cam_reshape")(attention)
    attention = layers.Dense(
        reduced, activation="swish", kernel_initializer="he_normal",
        use_bias=False, name="cam_fc_reduced"
    )(attention)
    attention = layers.Dense(
        channels, activation="sigmoid", kernel_initializer="he_normal",
        use_bias=False, name="cam_fc_channels"
    )(attention)
    x = layers.Multiply(name="channel_attention")([x, attention])
    x = layers.GlobalAveragePooling2D(name="final_gap")(x)
    out = layers.Dense(1, activation="sigmoid", name="melanoma_probability")(x)
    model = tf.keras.Model(inp, out, name="EfficientNetB3_CAM_UMCG")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

def make_generator(df, training, seed, policy=None):
    datagen = (
        ImageDataGenerator(**AUG[policy])
        if training else ImageDataGenerator()
    )
    return datagen.flow_from_dataframe(
        dataframe=df, x_col="filepath", y_col="label",
        target_size=(IMG, IMG), color_mode="rgb", class_mode="raw",
        batch_size=BATCH, shuffle=training,
        seed=seed if training else None, interpolation="bicubic"
    )

def calculate_metrics(y, probabilities):
    y = np.asarray(y, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "sensitivity": float(recall_score(y, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "pr_auc": float(average_precision_score(y, probabilities)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predictions": predictions
    }

RESULTS_CSV = os.path.join(OUT, "outer_fold_results_partial.csv")
if os.path.exists(RESULTS_CSV):
    results = pd.read_csv(RESULTS_CSV)
else:
    results = pd.DataFrame()

# Each fold/policy pair is saved immediately. Re-running skips completed pairs.
for fold in range(1, OUTER_FOLDS + 1):
    train_df, test_df = outer_data[fold]
    for policy in POLICIES:
        model_dir = os.path.join(OUT, "models", f"outer_fold_{fold}", policy)
        os.makedirs(model_dir, exist_ok=True)
        prediction_path = os.path.join(model_dir, "outer_test_predictions.csv")
        result_path = os.path.join(model_dir, "fold_result.json")

        if os.path.isfile(prediction_path) and os.path.isfile(result_path):
            with open(result_path) as f:
                record = json.load(f)
            results = results[
                ~((results.get("outer_fold", pd.Series(dtype=int)).astype(int) == fold) &
                  (results.get("policy", pd.Series(dtype=str)).astype(str) == policy))
            ] if not results.empty else results
            results = pd.concat([results, pd.DataFrame([record])], ignore_index=True)
            print(f"Skipping already completed: fold {fold}, {policy}")
            continue

        # Use matching initialization and data-order seed for paired policies.
        run_seed = SEED + 1000 + fold
        print("\n" + "=" * 65)
        print(f"Training fold {fold}/5 | policy={policy} | epochs={FIXED_EPOCHS}")
        print("=" * 65)
        tf.keras.backend.clear_session()
        gc.collect()
        train_gen = test_gen = model = None
        try:
            train_gen = make_generator(train_df, True, run_seed, policy)
            seed_all(run_seed)
            model = create_model()
            model.fit(train_gen, epochs=FIXED_EPOCHS, verbose=2)

            test_gen = make_generator(test_df, False, run_seed)
            test_gen.reset()
            probabilities = model.predict(test_gen, verbose=0).ravel()
            metrics = calculate_metrics(test_df.label.to_numpy(), probabilities)

            predictions = test_df.copy()
            predictions["probability_melanoma"] = probabilities
            predictions["prediction"] = metrics["predictions"]
            predictions["correct"] = predictions.label == predictions.prediction
            predictions.to_csv(prediction_path, index=False)

            record = {
                "outer_fold": int(fold), "policy": policy,
                "fixed_fine_tune_layers": FIXED_FINE_TUNE_LAYERS,
                "fixed_epochs": FIXED_EPOCHS, "threshold": THRESHOLD,
                "n_test": int(len(test_df)), "prediction_file": prediction_path,
                **{k: v for k, v in metrics.items() if k != "predictions"}
            }
            with open(result_path, "w") as f:
                json.dump(record, f, indent=2)

            if not results.empty:
                results = results[
                    ~((results.outer_fold.astype(int) == fold) &
                      (results.policy.astype(str) == policy))
                ]
            results = pd.concat([results, pd.DataFrame([record])], ignore_index=True)
            save_csv(results.sort_values(["outer_fold", "policy"]),
                     RESULTS_CSV)

            print(f"Results for fold {fold}, {policy}:")
            for metric in ["accuracy", "sensitivity", "specificity", "precision",
                           "f1", "roc_auc", "pr_auc"]:
                print(f"  {metric:12s}: {metrics[metric]:.4f}")
            print("  TN/FP/FN/TP:", metrics["tn"], metrics["fp"],
                  metrics["fn"], metrics["tp"])
        finally:
            del train_gen, test_gen, model
            tf.keras.backend.clear_session()
            gc.collect()

# Summarize once all 10 fold/policy runs are complete.
if os.path.exists(RESULTS_CSV):
    results = pd.read_csv(RESULTS_CSV)
    results = results.drop_duplicates(["outer_fold", "policy"], keep="last")
    if len(results) < OUTER_FOLDS * len(POLICIES):
        print(f"\nPARTIAL RUN: {len(results)}/10 model evaluations saved.")
        print("Rerun this cell to resume; completed fold/policy pairs will be skipped.")
    else:
        results = results.sort_values(["outer_fold", "policy"]).reset_index(drop=True)
        save_csv(results, os.path.join(OUT, "outer_fold_results.csv"))
        metrics_names = ["accuracy", "sensitivity", "specificity", "precision",
                         "f1", "roc_auc", "pr_auc"]
        summary_rows = []
        print("\n" + "=" * 65 + "\nMEAN +/- SD ACROSS 5 OUTER FOLDS\n" + "=" * 65)
        for policy in POLICIES:
            subset = results[results.policy == policy]
            print("\nPolicy:", policy)
            for metric in metrics_names:
                values = subset[metric].astype(float).to_numpy()
                mean = float(np.mean(values))
                sd = float(np.std(values, ddof=1))
                print(f"{metric:12s}: {mean:.4f} +/- {sd:.4f}")
                summary_rows.append({
                    "policy": policy, "metric": metric, "mean": mean, "sd": sd
                })
        save_csv(pd.DataFrame(summary_rows),
                 os.path.join(OUT, "outer_fold_mean_sd_summary.csv"))

        pooled_rows = []
        for policy in POLICIES:
            frames = []
            for fold in range(1, OUTER_FOLDS + 1):
                path = os.path.join(
                    OUT, "models", f"outer_fold_{fold}", policy,
                    "outer_test_predictions.csv"
                )
                frames.append(pd.read_csv(path))
            pooled = pd.concat(frames, ignore_index=True)
            if len(pooled) != len(master) or pooled.filepath.nunique() != len(master):
                raise RuntimeError(f"{policy}: pooled predictions do not cover 170 unique images.")
            check = pooled[["filepath", "label"]].merge(
                master[["filepath", "label"]], on="filepath", how="outer",
                suffixes=("_pred", "_master"), indicator=True
            )
            if not (check["_merge"] == "both").all() or not (
                check.label_pred == check.label_master
            ).all():
                raise RuntimeError(f"{policy}: pooled paths/labels do not match master dataset.")
            pooled_metrics = calculate_metrics(
                pooled.label.to_numpy(), pooled.probability_melanoma.to_numpy()
            )
            pooled.to_csv(
                os.path.join(OUT, f"pooled_oof_predictions_{policy}.csv"), index=False
            )
            pooled_rows.append({
                "policy": policy, "n": len(pooled),
                **{k: v for k, v in pooled_metrics.items() if k != "predictions"}
            })
            print(f"\nPOOLED OOF — {policy}")
            for metric in metrics_names:
                print(f"{metric:12s}: {pooled_metrics[metric]:.4f}")
            print("TN/FP/FN/TP:", pooled_metrics["tn"], pooled_metrics["fp"],
                  pooled_metrics["fn"], pooled_metrics["tp"])
        save_csv(pd.DataFrame(pooled_rows), os.path.join(OUT, "pooled_oof_metrics.csv"))

        paired_rows = []
        for fold in range(1, OUTER_FOLDS + 1):
            a = results[(results.outer_fold == fold) & (results.policy == "original")].iloc[0]
            b = results[(results.outer_fold == fold) & (results.policy == "lighter")].iloc[0]
            for metric in metrics_names:
                paired_rows.append({
                    "outer_fold": fold, "metric": metric,
                    "original": float(a[metric]), "lighter": float(b[metric]),
                    "difference_lighter_minus_original": float(b[metric] - a[metric])
                })
        save_csv(pd.DataFrame(paired_rows),
                 os.path.join(OUT, "paired_fold_differences.csv"))
        print("\nCOMPLETE. All results saved in:", OUT)

print("\nScript finished.")
