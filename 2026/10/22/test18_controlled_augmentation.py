# Controlled augmentation comparison: UMCG EfficientNetB3 + CAM
# Runs original and lighter augmentation on identical nested-CV splits.
# New results folder: UMCG/CAM_Controlled_Augmentation_V1
# Safe to rerun: completed trials/fold evaluations are skipped.

from google.colab import drive
drive.mount("/content/drive")

import os, gc, json, random, hashlib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, confusion_matrix, recall_score, precision_score,
    f1_score, roc_auc_score, average_precision_score
)

SEED = 42
DATA = "/content/drive/MyDrive/UMCG"
SPLITS = os.path.join(DATA, "NestedCV_CAM_FineTuneSelection", "splits")
OUT = os.path.join(DATA, "CAM_Controlled_Augmentation_V1")
IMG = 188
BATCH = 8
MAX_EPOCHS = 100
LR = 1e-4
PATIENCE = 12
OUTER_FOLDS = 5
INNER_FOLDS = 3
DEPTHS = [100, 150, 200]
THRESHOLD = 0.5
RATIO = 24
POLICIES = ["original", "lighter"]
AUG = {
    "original": dict(rotation_range=10, width_shift_range=.2,
                     height_shift_range=.2, shear_range=.2,
                     zoom_range=.2, horizontal_flip=True),
    "lighter": dict(rotation_range=10, width_shift_range=.1,
                    height_shift_range=.1, shear_range=.05,
                    zoom_range=.1, horizontal_flip=True)
}
os.makedirs(OUT, exist_ok=True)

CONFIG = {
    "seed": SEED, "dataset": DATA, "splits": SPLITS,
    "image_size": IMG, "batch_size": BATCH, "max_epochs": MAX_EPOCHS,
    "learning_rate": LR, "early_stopping_patience": PATIENCE,
    "outer_folds": OUTER_FOLDS, "inner_folds": INNER_FOLDS,
    "fine_tune_candidates": DEPTHS, "threshold": THRESHOLD,
    "cam_reduction_ratio": RATIO, "policies": POLICIES,
    "augmentation": AUG, "model": "EfficientNetB3+CAM",
    "protocol": "test17.py nested CV; only augmentation differs"
}
config_path = os.path.join(OUT, "experiment_config.json")
if os.path.exists(config_path):
    with open(config_path) as f:
        if json.load(f) != CONFIG:
            raise ValueError("Configuration mismatch. Use a fresh output folder.")
else:
    with open(config_path, "w") as f:
        json.dump(CONFIG, f, indent=2)

for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass
print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

def save_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)

# Verify existing master dataset and exact predefined outer folds.
master_path = os.path.join(SPLITS, "master_dataset.csv")
if not os.path.isfile(master_path):
    raise FileNotFoundError(f"Missing {master_path}; run/restore test17 split setup first.")
master = pd.read_csv(master_path)
master["filepath"] = master["filepath"].astype(str)
master["label"] = master["label"].astype(int)
if len(master) != 170 or master["filepath"].nunique() != 170:
    raise ValueError(f"Expected 170 unique images, found {len(master)} rows.")
missing = [p for p in master["filepath"] if not os.path.isfile(p)]
if missing:
    raise FileNotFoundError(f"Missing dataset image, e.g. {missing[0]}")

outer_data = {}
manifest = []
master_paths = set(master.filepath)
for fold in range(1, OUTER_FOLDS + 1):
    d = os.path.join(SPLITS, f"outer_fold_{fold}")
    tr = pd.read_csv(os.path.join(d, "outer_train.csv"))
    te = pd.read_csv(os.path.join(d, "outer_test.csv"))
    for df in (tr, te):
        df["filepath"] = df["filepath"].astype(str)
        df["label"] = df["label"].astype(int)
    if set(tr.filepath) & set(te.filepath):
        raise ValueError(f"Fold {fold}: train/test overlap.")
    if set(tr.filepath) | set(te.filepath) != master_paths:
        raise ValueError(f"Fold {fold}: split does not partition master dataset.")
    if len(te) != 34:
        raise ValueError(f"Fold {fold}: expected 34 test images, found {len(te)}.")
    outer_data[fold] = (tr.reset_index(drop=True), te.reset_index(drop=True))
    manifest.extend(
        [{"outer_fold": fold, "partition": "outer_train", "filepath": p}
         for p in tr.filepath]
    )
    manifest.extend(
        [{"outer_fold": fold, "partition": "outer_test", "filepath": p}
         for p in te.filepath]
    )
    print(f"Fold {fold}: train={len(tr)}, test={len(te)}, positives={int(te.label.sum())}")
save_csv(pd.DataFrame(manifest), os.path.join(OUT, "outer_split_manifest.csv"))

def create_model(depth):
    inp = layers.Input((IMG, IMG, 3), name="input_image")
    backbone = EfficientNetB3(
        include_top=False, weights="imagenet", input_tensor=inp
    )
    backbone.trainable = True
    for layer in backbone.layers:
        layer.trainable = False
    for layer in backbone.layers[-depth:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True
    x = backbone.output
    channels = int(x.shape[-1])
    reduced = max(1, channels // RATIO)
    a = layers.GlobalAveragePooling2D(name="cam_gap")(x)
    a = layers.Reshape((1, 1, channels), name="cam_reshape")(a)
    a = layers.Dense(reduced, activation="swish", kernel_initializer="he_normal",
                     use_bias=False, name="cam_fc_reduced")(a)
    a = layers.Dense(channels, activation="sigmoid", kernel_initializer="he_normal",
                     use_bias=False, name="cam_fc_channels")(a)
    x = layers.Multiply(name="channel_attention")([x, a])
    x = layers.GlobalAveragePooling2D(name="final_gap")(x)
    out = layers.Dense(1, activation="sigmoid", name="melanoma_probability")(x)
    model = tf.keras.Model(inp, out, name="EfficientNetB3_CAM_UMCG")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss="binary_crossentropy", metrics=["accuracy"]
    )
    return model

def generator(df, training, seed, policy=None):
    datagen = ImageDataGenerator(**AUG[policy]) if training else ImageDataGenerator()
    return datagen.flow_from_dataframe(
        dataframe=df, x_col="filepath", y_col="label",
        target_size=(IMG, IMG), color_mode="rgb", class_mode="raw",
        batch_size=BATCH, shuffle=training, seed=seed if training else None,
        interpolation="bicubic"
    )

class ExactValidationAUC(tf.keras.callbacks.Callback):
    def __init__(self, gen, labels):
        super().__init__()
        self.gen = gen
        self.labels = np.asarray(labels, dtype=int)
        self.scores = []
    def on_epoch_end(self, epoch, logs=None):
        self.gen.reset()
        p = self.model.predict(self.gen, verbose=0).ravel()
        self.gen.reset()
        self.scores.append(float(roc_auc_score(self.labels, p)))

TRIAL_CSV = os.path.join(OUT, "inner_trial_results.csv")
FOLD_CSV = os.path.join(OUT, "outer_fold_results_partial.csv")
trial_cols = [
    "outer_fold", "inner_fold", "policy", "fine_tune_layers",
    "best_epoch", "best_val_roc_auc", "val_accuracy_at_best_auc",
    "epochs_run", "trial_seed"
]
trials = pd.read_csv(TRIAL_CSV) if os.path.exists(TRIAL_CSV) else pd.DataFrame(columns=trial_cols)
fold_results = pd.read_csv(FOLD_CSV) if os.path.exists(FOLD_CSV) else pd.DataFrame()

def trial_done(fold, inner, policy, depth):
    if trials.empty:
        return False
    return bool(((trials.outer_fold.astype(int) == fold) &
                 (trials.inner_fold.astype(int) == inner) &
                 (trials.policy.astype(str) == policy) &
                 (trials.fine_tune_layers.astype(int) == depth)).any())

def record_trial(row):
    global trials
    trials = pd.concat([trials, pd.DataFrame([row])], ignore_index=True)
    trials = trials.drop_duplicates(
        ["outer_fold", "inner_fold", "policy", "fine_tune_layers"], keep="last"
    ).sort_values(["outer_fold", "policy", "inner_fold", "fine_tune_layers"])
    trials = trials.reset_index(drop=True)
    save_csv(trials, TRIAL_CSV)

def metric_results(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "sensitivity": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predictions": pred
    }

def save_fold_record(row):
    global fold_results
    if fold_results.empty:
        fold_results = pd.DataFrame([row])
    else:
        fold_results = fold_results[
            ~((fold_results.outer_fold.astype(int) == int(row["outer_fold"])) &
              (fold_results.policy.astype(str) == row["policy"]))
        ]
        fold_results = pd.concat([fold_results, pd.DataFrame([row])], ignore_index=True)
    fold_results = fold_results.sort_values(["outer_fold", "policy"]).reset_index(drop=True)
    save_csv(fold_results, FOLD_CSV)

def final_files_exist(fold, policy):
    folder = os.path.join(OUT, "models", f"outer_fold_{fold}", policy)
    return (os.path.isfile(os.path.join(folder, "outer_test_predictions.csv")) and
            os.path.isfile(os.path.join(folder, "fold_result.json")))

# Run all folds. For each outer fold, generate inner split indices once and share
# those exact indices between original and lighter augmentation.
for fold in range(1, OUTER_FOLDS + 1):
    print("\\n" + "=" * 72 + f"\\nOUTER FOLD {fold}/{OUTER_FOLDS}\\n" + "=" * 72)
    outer_train, outer_test = outer_data[fold]
    inner_cv = StratifiedKFold(
        n_splits=INNER_FOLDS, shuffle=True, random_state=SEED + fold
    )
    inner_splits = list(inner_cv.split(outer_train.filepath, outer_train.label))

    inner_manifest = []
    for inner, (ti, vi) in enumerate(inner_splits, start=1):
        for idx in ti:
            inner_manifest.append({
                "outer_fold": fold, "inner_fold": inner, "partition": "inner_train",
                "filepath": outer_train.iloc[idx].filepath,
                "label": int(outer_train.iloc[idx].label)
            })
        for idx in vi:
            inner_manifest.append({
                "outer_fold": fold, "inner_fold": inner, "partition": "inner_validation",
                "filepath": outer_train.iloc[idx].filepath,
                "label": int(outer_train.iloc[idx].label)
            })
    save_csv(pd.DataFrame(inner_manifest),
             os.path.join(OUT, "splits", f"outer_fold_{fold}_inner_manifest.csv"))

    # Inner search: 3 inner folds x 3 fine-tuning depths x 2 augmentation policies.
    for policy in POLICIES:
        print(f"\\n--- Policy: {policy} ---")
        for inner, (train_idx, val_idx) in enumerate(inner_splits, start=1):
            train_df = outer_train.iloc[train_idx].copy().reset_index(drop=True)
            val_df = outer_train.iloc[val_idx].copy().reset_index(drop=True)
            inner_seed = SEED + fold * 100 + inner
            for depth in DEPTHS:
                if trial_done(fold, inner, policy, depth):
                    print(f"Skip saved trial: fold={fold}, inner={inner}, {policy}, depth={depth}")
                    continue
                trial_seed = inner_seed * 10 + depth
                print(f"\\nTraining fold={fold}, inner={inner}, policy={policy}, depth={depth}")
                tf.keras.backend.clear_session()
                gc.collect()
                train_gen = val_gen = model = history = auc_cb = early = None
                try:
                    train_gen = generator(train_df, True, trial_seed, policy)
                    val_gen = generator(val_df, False, trial_seed)
                    # Reset after generator creation so paired policies start
                    # with the same randomly initialized CAM/head weights.
                    seed_all(trial_seed)
                    model = create_model(depth)
                    auc_cb = ExactValidationAUC(val_gen, val_df.label.to_numpy(dtype=int))
                    early = tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss", mode="min", patience=PATIENCE,
                        min_delta=0.001, restore_best_weights=False, verbose=0
                    )
                    history = model.fit(
                        train_gen, validation_data=val_gen, epochs=MAX_EPOCHS,
                        callbacks=[auc_cb, early], verbose=2
                    )
                    aucs = np.asarray(auc_cb.scores, dtype=float)
                    accs = np.asarray(history.history["val_accuracy"], dtype=float)
                    n = min(len(aucs), len(accs))
                    if n == 0:
                        raise RuntimeError("No validation scores recorded.")
                    best = int(np.argmax(aucs[:n]))
                    row = {
                        "outer_fold": fold, "inner_fold": inner, "policy": policy,
                        "fine_tune_layers": depth, "best_epoch": best + 1,
                        "best_val_roc_auc": float(aucs[best]),
                        "val_accuracy_at_best_auc": float(accs[best]),
                        "epochs_run": int(n), "trial_seed": int(trial_seed)
                    }
                    record_trial(row)
                    print(f"Saved best ROC-AUC={row['best_val_roc_auc']:.4f}, epoch={row['best_epoch']}")
                finally:
                    del train_gen, val_gen, model, history, auc_cb, early
                    tf.keras.backend.clear_session()
                    gc.collect()

    # Select hyperparameters independently per policy, then final outer-fold refit.
    for policy in POLICIES:
        if final_files_exist(fold, policy):
            path = os.path.join(OUT, "models", f"outer_fold_{fold}", policy, "fold_result.json")
            with open(path) as f:
                save_fold_record(json.load(f))
            print(f"Final results already saved for fold {fold}, {policy}; skipping.")
            continue

        subset = trials[
            (trials.outer_fold.astype(int) == fold) &
            (trials.policy.astype(str) == policy)
        ].copy()
        if len(subset) != INNER_FOLDS * len(DEPTHS):
            raise RuntimeError(
                f"Missing trials for fold {fold}, {policy}: got {len(subset)}. "
                "Rerun the script to resume."
            )
        summary = subset.groupby("fine_tune_layers", as_index=False).agg(
            mean_best_val_roc_auc=("best_val_roc_auc", "mean"),
            median_best_epoch=("best_epoch", "median"),
            trial_count=("best_epoch", "count")
        )
        if not (summary.trial_count == INNER_FOLDS).all():
            raise RuntimeError(f"Candidate results incomplete for fold {fold}, {policy}.")
        summary = summary.sort_values("mean_best_val_roc_auc", ascending=False).reset_index(drop=True)
        selected_depth = int(summary.iloc[0].fine_tune_layers)
        selected_epochs = max(1, int(round(summary.iloc[0].median_best_epoch)))

        model_dir = os.path.join(OUT, "models", f"outer_fold_{fold}", policy)
        os.makedirs(model_dir, exist_ok=True)
        save_csv(summary, os.path.join(model_dir, "inner_candidate_summary.csv"))
        print(f"\\nREFIT fold={fold}, policy={policy}, depth={selected_depth}, epochs={selected_epochs}")

        # Same final seed for both policies; augmentation is the intended difference.
        final_seed = SEED + 10000 + fold
        tf.keras.backend.clear_session()
        gc.collect()
        final_train_gen = generator(outer_train, True, final_seed, policy)
        # Reset after generator creation so both policies share initialization.
        seed_all(final_seed)
        final_model = create_model(selected_depth)
        final_model.fit(final_train_gen, epochs=selected_epochs, verbose=2)
        model_path = os.path.join(model_dir, "selected_model.keras")
        final_model.save(model_path)

        test_gen = generator(outer_test, False, final_seed)
        test_gen.reset()
        probs = final_model.predict(test_gen, verbose=0).ravel()
        m = metric_results(outer_test.label.to_numpy(dtype=int), probs)
        pred_df = outer_test.copy()
        pred_df["probability_melanoma"] = probs
        pred_df["prediction"] = m["predictions"]
        pred_df["correct"] = pred_df.label == pred_df.prediction
        pred_path = os.path.join(model_dir, "outer_test_predictions.csv")
        pred_df.to_csv(pred_path, index=False)

        record = {
            "outer_fold": int(fold), "policy": policy,
            "selected_fine_tune_layers": selected_depth,
            "selected_refit_epochs": selected_epochs,
            "mean_inner_val_roc_auc": float(summary.iloc[0].mean_best_val_roc_auc),
            "threshold": THRESHOLD, **{k: v for k, v in m.items() if k != "predictions"},
            "n_test": int(len(outer_test)), "prediction_file": pred_path,
            "model_file": model_path
        }
        with open(os.path.join(model_dir, "fold_result.json"), "w") as f:
            json.dump(record, f, indent=2)
        save_fold_record(record)
        print(f"TEST RESULTS fold={fold}, policy={policy}")
        for key in ["accuracy", "sensitivity", "specificity", "precision", "f1", "roc_auc", "pr_auc"]:
            print(f"{key:12s}: {m[key]:.4f}")
        print("TN/FP/FN/TP:", m["tn"], m["fp"], m["fn"], m["tp"])
        del final_model, final_train_gen, test_gen
        tf.keras.backend.clear_session()
        gc.collect()

# Summaries are written only when all 10 outer-fold/policy evaluations exist.
if os.path.exists(FOLD_CSV):
    fold_results = pd.read_csv(FOLD_CSV)
    expected = OUTER_FOLDS * len(POLICIES)
    if len(fold_results) < expected:
        print(f"\\nPARTIAL RUN: {len(fold_results)}/{expected} final fold results saved.")
        print("Rerun this script to resume.")
    else:
        save_csv(fold_results, os.path.join(OUT, "outer_fold_results.csv"))
        metrics = ["accuracy", "sensitivity", "specificity", "precision", "f1", "roc_auc", "pr_auc"]
        summary_rows = []
        print("\\n" + "=" * 72 + "\\nOUTER-FOLD MEAN +/- SD\\n" + "=" * 72)
        for policy in POLICIES:
            sub = fold_results[fold_results.policy == policy]
            print("\\nPolicy:", policy)
            for metric in metrics:
                vals = sub[metric].astype(float).to_numpy()
                mean, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
                print(f"{metric:12s}: {mean:.4f} +/- {sd:.4f}")
                summary_rows.append({"policy": policy, "metric": metric, "mean": mean, "sd": sd})
        save_csv(pd.DataFrame(summary_rows), os.path.join(OUT, "outer_fold_mean_sd_summary.csv"))

        pooled_rows = []
        for policy in POLICIES:
            frames = []
            for fold in range(1, OUTER_FOLDS + 1):
                p = os.path.join(OUT, "models", f"outer_fold_{fold}", policy, "outer_test_predictions.csv")
                frames.append(pd.read_csv(p))
            pooled = pd.concat(frames, ignore_index=True)
            if len(pooled) != len(master) or pooled.filepath.nunique() != len(master):
                raise RuntimeError(f"{policy}: pooled OOF predictions do not cover 170 unique images.")
            check = pooled[["filepath", "label"]].merge(
                master[["filepath", "label"]], on="filepath", how="outer",
                suffixes=("_pred", "_master"), indicator=True
            )
            if not (check["_merge"] == "both").all() or not (check.label_pred == check.label_master).all():
                raise RuntimeError(f"{policy}: OOF image paths or labels differ from master.")
            mm = metric_results(pooled.label.to_numpy(dtype=int),
                                pooled.probability_melanoma.to_numpy(dtype=float))
            pooled.to_csv(os.path.join(OUT, f"pooled_oof_predictions_{policy}.csv"), index=False)
            row = {"policy": policy, "n": len(pooled)}
            row.update({k: v for k, v in mm.items() if k != "predictions"})
            pooled_rows.append(row)
            print(f"\\nPOOLED OOF — {policy}")
            for metric in metrics:
                print(f"{metric:12s}: {mm[metric]:.4f}")
            print("TN/FP/FN/TP:", mm["tn"], mm["fp"], mm["fn"], mm["tp"])
        save_csv(pd.DataFrame(pooled_rows), os.path.join(OUT, "pooled_oof_metrics.csv"))

        paired = []
        for fold in range(1, OUTER_FOLDS + 1):
            a = fold_results[(fold_results.outer_fold == fold) & (fold_results.policy == "original")].iloc[0]
            b = fold_results[(fold_results.outer_fold == fold) & (fold_results.policy == "lighter")].iloc[0]
            for metric in metrics:
                paired.append({
                    "outer_fold": fold, "metric": metric,
                    "original": float(a[metric]), "lighter": float(b[metric]),
                    "difference_lighter_minus_original": float(b[metric] - a[metric])
                })
        save_csv(pd.DataFrame(paired), os.path.join(OUT, "paired_fold_differences.csv"))
        print("\\nCOMPLETE. Results saved in:", OUT)

print("\\nScript finished.")
