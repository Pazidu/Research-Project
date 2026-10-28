
# ============================================================
# 5-FOLD CV WITH THRESHOLD SELECTED ON VALIDATION DATA ONLY
# EfficientNetB3 + RGB + Sobel edge
# ============================================================

import os
import gc
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

SEED = 42
FOLDS = 5
TARGET_SENSITIVITY = 0.85

OUTPUT_DIR = "/content/drive/MyDrive/Models/clinical_dual_leakage_free"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------
# Metrics: positive class = melanoma
# ------------------------------------------------------------

def evaluate_melanoma_threshold(y_labels, p_melanoma, threshold):
    y_true = (np.asarray(y_labels) == 0).astype(int)
    y_pred = (np.asarray(p_melanoma) >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, p_melanoma),
        "pr_auc": average_precision_score(y_true, p_melanoma),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# ------------------------------------------------------------
# Select threshold using validation data ONLY
#
# Choose the threshold with highest specificity while achieving
# at least the target sensitivity. If impossible, select the
# threshold with highest sensitivity, then highest specificity.
# ------------------------------------------------------------

def select_threshold(y_val_labels, p_val_melanoma,
                    target_sensitivity=0.85):

    y_val = (np.asarray(y_val_labels) == 0).astype(int)
    p_val = np.asarray(p_val_melanoma)

    # Include all possible prediction-change boundaries.
    candidates = np.unique(
        np.concatenate(([0.0], p_val, [1.0]))
    )

    rows = []

    for threshold in candidates:
        pred = (p_val >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, pred, labels=[0, 1]
        ).ravel()

        sensitivity = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0

        rows.append({
            "threshold": float(threshold),
            "sensitivity": sensitivity,
            "specificity": specificity
        })

    eligible = [
        r for r in rows
        if r["sensitivity"] >= target_sensitivity
    ]

    if eligible:
        # Maximize specificity while meeting the sensitivity target.
        # If tied, prefer higher sensitivity.
        best = max(
            eligible,
            key=lambda r: (r["specificity"], r["sensitivity"])
        )
        target_met = True
    else:
        # No validation threshold reached the target.
        # Choose the highest sensitivity, then specificity.
        best = max(
            rows,
            key=lambda r: (r["sensitivity"], r["specificity"])
        )
        target_met = False

    return best["threshold"], target_met, best


# ------------------------------------------------------------
# Cross-validation
# Uses file_paths and labels from your earlier setup.
# melanoma label = 0; non_melanoma label = 1.
# ------------------------------------------------------------

outer_cv = StratifiedKFold(
    n_splits=FOLDS,
    shuffle=True,
    random_state=SEED
)

fold_results = []
all_predictions = []
validation_threshold_details = []

for fold, (outer_train_idx, test_idx) in enumerate(
    outer_cv.split(file_paths, labels), start=1
):
    print("\n" + "=" * 60)
    print(f"FOLD {fold}/{FOLDS}")
    print("=" * 60)

    outer_train_paths = file_paths[outer_train_idx]
    outer_train_labels = labels[outer_train_idx]

    test_paths = file_paths[test_idx]
    test_labels = labels[test_idx]

    # Validation comes only from the outer training data.
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        outer_train_paths,
        outer_train_labels,
        test_size=0.20,
        random_state=SEED + fold,
        stratify=outer_train_labels
    )

    print(
        f"Train: {len(train_paths)} | "
        f"Validation: {len(val_paths)} | "
        f"Test: {len(test_paths)}"
    )

    train_ds = make_dataset(train_paths, train_labels, training=True)
    val_ds = make_dataset(val_paths, val_labels)
    test_ds = make_dataset(test_paths, test_labels)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED + fold)

    model = build_model()

    checkpoint_path = os.path.join(
        OUTPUT_DIR, f"threshold_fold_{fold}_best.keras"
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=12,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.2,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight={0: 1.5, 1: 1.0},
        verbose=1
    )

    # Restore best checkpoint selected using validation loss.
    model = tf.keras.models.load_model(
        checkpoint_path,
        compile=False
    )

    # ----- Validation predictions: choose threshold here -----
    val_outputs = model.predict(val_ds, verbose=0).reshape(-1)
    p_val_melanoma = 1.0 - val_outputs

    threshold, target_met, selection = select_threshold(
        val_labels,
        p_val_melanoma,
        target_sensitivity=TARGET_SENSITIVITY
    )

    print(f"\nValidation-selected threshold: {threshold:.4f}")
    print(
        f"Validation sensitivity: {selection['sensitivity']:.3f} | "
        f"Validation specificity: {selection['specificity']:.3f}"
    )
    print(f"Validation target met: {target_met}")

    # ----- Test predictions: do NOT tune threshold here -----
    test_outputs = model.predict(test_ds, verbose=0).reshape(-1)
    p_test_melanoma = 1.0 - test_outputs

    # Evaluate both the fixed baseline and validation-selected threshold.
    metrics_050 = evaluate_melanoma_threshold(
        test_labels, p_test_melanoma, 0.50
    )

    metrics_selected = evaluate_melanoma_threshold(
        test_labels, p_test_melanoma, threshold
    )

    result = {
        "fold": fold,
        "best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
        "selected_threshold": threshold,
        "validation_target_met": target_met
    }

    for key, value in metrics_050.items():
        result[f"fixed050_{key}"] = value

    for key, value in metrics_selected.items():
        result[f"selected_{key}"] = value

    fold_results.append(result)

    validation_threshold_details.append({
        "fold": fold,
        "selected_threshold": threshold,
        "validation_sensitivity": selection["sensitivity"],
        "validation_specificity": selection["specificity"],
        "target_sensitivity": TARGET_SENSITIVITY,
        "target_met": target_met
    })

    for path, y, prob in zip(test_paths, test_labels, p_test_melanoma):
        all_predictions.append({
            "fold": fold,
            "image": os.path.basename(path),
            "true_label": "melanoma" if y == 0 else "non_melanoma",
            "melanoma_probability": float(prob),
            "selected_threshold": float(threshold),
            "fixed050_prediction": (
                "melanoma" if prob >= 0.50 else "non_melanoma"
            ),
            "selected_prediction": (
                "melanoma" if prob >= threshold else "non_melanoma"
            )
        })

    print("\nTest results at fixed threshold 0.50:")
    for k, v in metrics_050.items():
        if isinstance(v, (int, float, np.integer, np.floating)):
            print(f"{k}: {v:.4f}" if isinstance(v, (float, np.floating))
                  else f"{k}: {v}")

    print("\nTest results at validation-selected threshold:")
    for k, v in metrics_selected.items():
        if isinstance(v, (int, float, np.integer, np.floating)):
            print(f"{k}: {v:.4f}" if isinstance(v, (float, np.floating))
                  else f"{k}: {v}")

    del model, train_ds, val_ds, test_ds, history
    tf.keras.backend.clear_session()
    gc.collect()


# ------------------------------------------------------------
# Save outputs
# ------------------------------------------------------------

results_df = pd.DataFrame(fold_results)
predictions_df = pd.DataFrame(all_predictions)
thresholds_df = pd.DataFrame(validation_threshold_details)

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "threshold_fold_results.csv"),
    index=False
)
predictions_df.to_csv(
    os.path.join(OUTPUT_DIR, "threshold_test_predictions.csv"),
    index=False
)
thresholds_df.to_csv(
    os.path.join(OUTPUT_DIR, "validation_thresholds.csv"),
    index=False
)

metric_names = [
    "accuracy", "sensitivity", "specificity",
    "precision", "f1", "roc_auc", "pr_auc"
]

summary_rows = []

for metric in metric_names:
    for method, prefix in [
        ("Fixed threshold 0.50", "fixed050_"),
        ("Validation-selected threshold", "selected_")
    ]:
        values = results_df[f"{prefix}{metric}"]
        summary_rows.append({
            "method": method,
            "metric": metric,
            "mean": values.mean(),
            "std": values.std(ddof=1)
        })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(
    os.path.join(OUTPUT_DIR, "threshold_summary.csv"),
    index=False
)

print("\n" + "=" * 60)
print("FINAL COMPARISON: FIXED VS VALIDATION-SELECTED THRESHOLD")
print("=" * 60)

for metric in metric_names:
    print(f"\n{metric.upper()}")
    for method, prefix in [
        ("Fixed 0.50", "fixed050_"),
        ("Selected", "selected_")
    ]:
        values = results_df[f"{prefix}{metric}"]
        print(
            f"  {method}: "
            f"{values.mean()*100:.2f}% ± "
            f"{values.std(ddof=1)*100:.2f} pp"
        )

print("\nSelected thresholds by fold:")
display(thresholds_df)

print("\nFold-level comparison:")
display(results_df)

print("\nSummary:")
display(summary_df)

print("\nFiles saved in:", OUTPUT_DIR)
