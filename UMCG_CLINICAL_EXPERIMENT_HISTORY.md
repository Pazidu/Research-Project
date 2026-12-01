# UMCG Clinical Dataset: Experiment and Change History

**Coverage:** UMCG clinical melanoma/non-melanoma experiments present in this repository through **2026-11-12**.

**Evidence rule:** This document distinguishes between:

- **Implemented:** the change is present in a tracked Python script or notebook.
- **Recorded:** a result, metric, or output is saved in the repository or embedded notebook output.
- **Not verified locally:** the script writes results to Google Drive, but those files are not present in this checkout.

The scripts are Colab-oriented and use `/content/drive/MyDrive/UMCG`. The dataset itself is not stored in this repository.

## 1. Dataset and common setup

| Item | Repository evidence |
|---|---|
| Classes | `melanoma` and `non_melanoma` |
| Dataset size | 170 images: 70 melanoma and 100 non-melanoma |
| Image size | Usually 188 × 188 |
| Main backbone | ImageNet-pretrained EfficientNetB3 |
| Cross-validation | Usually stratified five-fold CV; later experiments use an outer test fold plus an inner validation split |
| Edge representation | Sobel magnitude edge map, normally used as a one-channel second input |
| Common fusion point | EfficientNetB3 `block6a_expand_activation` |
| Main evaluation metrics | Accuracy, sensitivity/recall, specificity, precision, F1, ROC-AUC and PR-AUC |
| Reproducibility | Most later scripts use seed 42; some repeated-CV scripts add seeds 123 and 2026 |

The class convention changed during development. Early scripts often used `melanoma = 0` and `non_melanoma = 1`, then converted the sigmoid output to melanoma probability. Later scripts use an explicit `non_melanoma = 0`, `melanoma = 1` convention. Every result must therefore be interpreted together with the script's label mapping.

## 2. Chronological development

### 2026-03-16: first corrected middle-layer clinical fusion

**File:** [`2026/03/16/correctMIddleFution_clinicalmodel.py`](2026/03/16/correctMIddleFution_clinicalmodel.py)

- Added a stratified five-fold UMCG split and copied each fold into train/test directories.
- Used EfficientNetB3 RGB features and a separate Sobel edge CNN branch.
- Resized the edge features to the RGB feature-map resolution and concatenated them at the middle layer.
- Added a 128-channel convolution, global average pooling, dropout 0.5 and sigmoid output.
- Used ImageDataGenerator augmentation and binary cross-entropy.
- Fine-tuned the last 20 non-BatchNorm EfficientNet layers.
- **Important limitation:** the fold named `test` was passed as `val_set` during training and then evaluated. This is not an independent outer-test estimate.

### 2026-09-24: clinical dual-branch revisions

**Files:**

- [`2026/09/24/clinicalModel_1.py`](2026/09/24/clinicalModel_1.py)
- [`2026/09/24/clinicalModel_2.py`](2026/09/24/clinicalModel_2.py)
- [`2026/09/24/clinicalModel_3.py`](2026/09/24/clinicalModel_3.py)

Changes across these revisions:

- Kept EfficientNetB3 plus a Sobel edge branch and middle-layer fusion.
- Formalized the fusion layer as `block6a_expand_activation`.
- Added class weights computed from the training fold.
- Added checkpointing, learning-rate reduction and early stopping.
- Added confusion-matrix-derived sensitivity, specificity, precision and F1.
- Added threshold sweeps in `clinicalModel_2.py` and `clinicalModel_3.py`.
- Continued to use a fold test directory as validation in this early family, so these versions should not be treated as leakage-free.

### 2026-09-28 to 2026-09-30: focal loss, inner validation and repeated CV

**Files:**

- [`2026/09/28/clinicalModel4.py`](2026/09/28/clinicalModel4.py)
- [`2026/09/28/clinicalModel5.py`](2026/09/28/clinicalModel5.py)
- [`2026/09/29/Clinical model v5 repeated cv.py`](2026/09/29/Clinical%20model%20v5%20repeated%20cv.py)
- [`2026/09/29/clinicalModelV6.py`](2026/09/29/clinicalModelV6.py)
- [`2026/09/30/v3_corrected.py`](2026/09/30/v3_corrected.py)

Main changes:

- Replaced directory-only folds with explicit file lists and `train_test_split` inside each outer training fold.
- Added a 20% inner validation split while reserving the outer test fold.
- Introduced `BinaryFocalCrossentropy(gamma=2.0)`.
- Increased melanoma emphasis through a 1.5 class-weight multiplier.
- Selected checkpoints using validation AUC rather than only validation accuracy/loss.
- Selected thresholds on validation predictions using Youden's J statistic and applied them once to the outer test fold.
- Added pooled predictions and per-fold summaries.
- Added repeated five-fold CV support; the repeated script records results incrementally and clears TensorFlow state to reduce crashes.
- V6 changed from the dual branch to a single RGB EfficientNetB3 branch with squeeze-and-excitation channel attention, fewer unfrozen layers (`10` instead of `20`) and L2 regularization on the classifier.
- V6 added brightness augmentation for clinical-image variation.

These scripts save outputs to Google Drive paths, but their generated CSV/JSON metrics are not included in this repository.

## 3. October evaluation and protocol experiments

### 2026-10-05: leakage-aware dual-branch evaluation and threshold policies

**Files:**

- [`2026/10/05/test1.py`](2026/10/05/test1.py)
- [`2026/10/05/test2.py`](2026/10/05/test2.py)
- [`2026/10/05/test3.py`](2026/10/05/test3.py)
- [`2026/10/05/test4.py`](2026/10/05/test4.py)

The common protocol is an outer five-fold split with 136 development images and 34 unseen test images per fold, plus an inner validation subset of the development data.

| Script | Change |
|---|---|
| `test1.py` | Leakage-aware EfficientNetB3 RGB + Sobel edge branch; melanoma class weight 2.0; validation-selected threshold targeting sensitivity 0.90; saves threshold and metric tables. |
| `test2.py` | Selects a validation threshold subject to sensitivity at least 80%, then maximizes specificity; reports per-fold, mean ± SD and pooled out-of-fold metrics. |
| `test3.py` | Uses validation AUC for best-epoch/model selection and reports per-fold and pooled out-of-fold results. |
| `test4.py` | Explicit sensitivity-at-least-80% threshold policy, selecting the highest validation specificity; preserves an unseen outer test. |

### 2026-10-06 to 2026-10-08: fixed threshold, calibration and threshold-search pipelines

**Files:**

- [`2026/10/06/test5.py`](2026/10/06/test5.py)
- [`2026/10/06/test6.py`](2026/10/06/test6.py)
- [`2026/10/06/test7.py`](2026/10/06/test7.py)
- [`2026/10/06/test8.py`](2026/10/06/test8.py)
- [`2026/10/07/test9.py`](2026/10/07/test9.py)
- [`2026/10/07/newType_test10.py`](2026/10/07/newType_test10.py)
- [`2026/10/08/test11.py`](2026/10/08/test11.py)

Changes:

- `test5.py`: clinical dual-branch evaluation with validation-based threshold handling and saved fold/OOF outputs.
- `test6.py`: controlled fixed-threshold experiment using melanoma probability threshold `0.50`; explicitly documents the inverse sigmoid conversion caused by the class order.
- `test7.py`: temperature-scaling calibration within outer CV; calibration is fitted on inner validation and applied to the unseen outer test at threshold `0.50`.
- `test8.py` and `test9.py`: complete validation-threshold workflow with validation-only threshold selection, pooled OOF ROC/PR curves, sensitivity-specificity curves and CSV summaries.
- `newType_test10.py`: recovery/reporting script that loads an existing saved fold model and reconstructs five-fold results without retraining.
- `test11.py`: clean EfficientNetB3 + channel-attention baseline with nested train/validation/test structure, threshold `0.50`, and saved predictions, histories and metrics.

### 2026-10-12 to 2026-10-16: CAM baseline copies and repeated clean runs

**Files:**

- [`2026/10/12/test12.py`](2026/10/12/test12.py)
- [`2026/10/13/test13.py`](2026/10/13/test13.py)
- [`2026/10/14/test14.py`](2026/10/14/test14.py)
- [`2026/10/14/test15.py`](2026/10/14/test15.py)
- [`2026/10/14/test16.py`](2026/10/14/test16.py)
- [`2026/10/14/test17.py`](2026/10/14/test17.py)
- [`2026/10/16/test18.py`](2026/10/16/test18.py)
- [`2026/10/16/test19.py`](2026/10/16/test19.py)

These files are successive cleaned or rerun versions of the EfficientNetB3 + Channel Attention Module (CAM) baseline. The common design is:

- EfficientNetB3 RGB input at 188 × 188.
- Channel attention after the backbone using global average pooling, a reduction layer and sigmoid channel gates.
- Fine-tuning depth selected or controlled experimentally.
- Nested train/validation/test handling.
- Saved fold metrics, pooled OOF metrics and predictions.

`test17.py` is the major protocol step: it implements resumable nested CV with five outer folds, three inner folds, fine-tuning candidates `[100, 150, 200]`, selection by mean inner validation ROC-AUC and fixed test threshold `0.50`. Progress is saved after each trial.

### 2026-10-19: CAM ablation and result auditing

**Files:**

- [`2026/10/19/test20.py`](2026/10/19/test20.py)
- [`2026/10/19/EfficientNetB3_with_CAM_vs._without_CAM.py`](2026/10/19/EfficientNetB3_with_CAM_vs._without_CAM.py)
- [`2026/10/19/audit_research_results.py`](2026/10/19/audit_research_results.py)
- [`find_melanoma.ipynb`](find_melanoma.ipynb)

Changes:

- Added an explicit CAM-versus-no-CAM ablation.
- Reused the nested-CV split manifest rather than creating new test partitions.
- Supported one outer fold per execution, resumable partial CSVs, model reuse and flexible path/label normalization.
- Compared fine-tuning candidates 100, 150 and 200 layers.
- Added an audit script to locate expected UMCG result folders, split files, predictions, checkpoints and metric summaries.
- The notebook contains Google Drive file listings for CAM and nested-CV artifacts, including fold metrics, predictions and configuration files. The actual Drive artifacts are not present in this checkout, so numerical CAM superiority is not independently verifiable here.

## 4. CAM improvement experiments

### 2026-10-20: CAM Improvement V1

**File:** [`2026/10/20/UMCG_CAM_IMPROVEMENT_V1.py`](2026/10/20/UMCG_CAM_IMPROVEMENT_V1.py)

- Corrected the split protocol by creating validation data only from `outer_train.csv`.
- Kept `outer_test.csv` completely unseen during model selection and threshold selection.
- Used EfficientNetB3 + CAM with reduction ratio 24.
- Added two-stage training: 20 frozen-backbone epochs at `1e-4`, then 30 fine-tuning epochs at `1e-5`.
- Used early stopping, `ReduceLROnPlateau`, class weights from training data only and best-checkpoint selection across stages.
- Selected the classification threshold on validation data by maximum balanced accuracy over `0.20`–`0.80`.
- Saved reproducible validation splits, predictions and JSON/CSV metrics.

### 2026-10-20/21: CAM Improvement V2 and V3

**Files:**

- [`2026/10/20/UMCG_CAM_Improvement_V2_ModerateAug.py`](2026/10/20/UMCG_CAM_Improvement_V2_ModerateAug.py)
- [`2026/10/21/UMCG_CAM_Improvement_V3_LowerFineTuneLR.py`](2026/10/21/UMCG_CAM_Improvement_V3_LowerFineTuneLR.py)

V2 retains the corrected V1 protocol and tests moderate augmentation.

V3 retains V1/V2 architecture and protocol but changes the stage-2 fine-tuning learning rate from `1e-5` to `5e-6`. It explicitly labels this as the lower-fine-tuning-LR experiment.

No V1/V2/V3 numerical output files are stored in the repository.

## 5. Controlled augmentation experiments

### 2026-10-22: full controlled augmentation comparison

**File:** [`2026/10/22/test18_controlled_augmentation.py`](2026/10/22/test18_controlled_augmentation.py)

- Compares `original` and `lighter` augmentation policies on identical predefined nested-CV splits.
- Uses the same EfficientNetB3 + CAM architecture, seed, fine-tuning candidates `[100, 150, 200]`, epochs and threshold `0.50`.
- Original augmentation: rotation 10°, shifts 0.2, shear 0.2, zoom 0.2, horizontal flip.
- Lighter augmentation: rotation 10°, shifts 0.1, shear 0.05, zoom 0.1, horizontal flip.
- Uses exact validation AUC during inner trials.
- Saves configuration, split manifest, trial progress and outer-fold results incrementally.

### 2026-10-23: lightweight paired augmentation comparison

**File:** [`2026/10/23/test18_lite_controlled_augmentation.py`](2026/10/23/test18_lite_controlled_augmentation.py)

- Keeps the same paired augmentation comparison but removes inner hyperparameter search to reduce runtime.
- Fixes fine-tuning depth at 150 layers and training at 10 epochs.
- Runs both policies on the same five outer folds and threshold `0.50`.
- Skips already completed fold/policy pairs and saves each result immediately.

## 6. RGB/Sobel architecture and preprocessing comparisons

### 2026-10-27: dual-branch and non-leakage variants

**Files:**

- [`2026/10/27/EfficientNetB3_+_RGB_branch_+_Sobel_edge_branch_architecture.py`](2026/10/27/EfficientNetB3_%2B_RGB_branch_%2B_Sobel_edge_branch_architecture.py)
- [`2026/10/27/dualBranch+CAM.py`](2026/10/27/dualBranch%2BCAM.py)
- [`2026/10/27/non_leakage.py`](2026/10/27/non_leakage.py)
- [`2026/10/27/test1.py`](2026/10/27/test1.py)

Changes:

- Re-established an explicit EfficientNetB3 RGB branch plus Sobel edge branch and feature fusion.
- Added a dual-branch CAM alternative.
- Added a leakage-free outer five-fold protocol with an inner validation split and unseen outer test.
- Added explicit class-label conversion and a controlled output directory for the non-leakage model.
- `test1.py` introduced an Experiment A threshold policy targeting validation sensitivity 0.90, with threshold and fold metrics saved separately.

### 2026-10-28: aspect-ratio padding and controlled Experiment A

**Files:**

- [`2026/10/28/experiment1.py`](2026/10/28/experiment1.py)
- [`2026/10/28/test_01.py`](2026/10/28/test_01.py)

- `experiment1.py` tests aspect-ratio-preserving resize with padding instead of direct square distortion.
- `test_01.py` is the controlled EfficientNetB3 + RGB/Sobel experiment with melanoma class weight 2.0, leakage-aware five-fold CV and validation-selected threshold targeting sensitivity 0.90.
- Both preserve separate output locations so they do not overwrite prior baseline results.

## 7. What is actually recorded in this repository

### Numerically recorded

- [`clinicalModel_melanoma_research_progress_colab.ipynb`](clinicalModel_melanoma_research_progress_colab.ipynb) contains the original five-fold UMCG run output. It reports mean accuracy `0.8714`, mean sensitivity `0.8714`, mean specificity `0.9000`, mean precision `0.8715` and mean F1 `0.8633`.
- The same notebook uses each held-out fold as validation for checkpoint/early-stopping decisions and then evaluates that fold. These numbers are therefore **provisional and leakage-affected**, not independent nested-CV estimates.
- [`find_melanoma.ipynb`](find_melanoma.ipynb) records Google Drive artifact paths for CAM/nested-CV outputs, but not a complete locally reproducible numerical comparison.

### Implemented but not numerically verifiable locally

The following families write result files to Google Drive, but their generated outputs are absent from this checkout:

- September clinical dual-branch and repeated-CV scripts.
- October threshold, fixed-threshold and temperature-calibration scripts.
- CAM baseline, CAM ablation and CAM improvement V1–V3.
- Full and lightweight controlled augmentation comparisons.
- October 27–28 dual-branch and aspect-ratio comparisons.

Therefore, no verified best UMCG model or statistically supported improvement can be claimed from the repository alone.

## 8. Overall methodological progression

```text
Initial dual RGB/Sobel fusion
        ↓
Class weighting, focal loss and threshold reporting
        ↓
Inner validation split and unseen outer test
        ↓
Validation-only threshold policies and temperature calibration
        ↓
EfficientNetB3 channel attention (CAM)
        ↓
Nested CV for fine-tuning-depth selection and CAM ablation
        ↓
Two-stage CAM training and lower fine-tuning learning rate
        ↓
Controlled augmentation comparison
        ↓
Dual-branch CAM and aspect-ratio-preserving preprocessing
```

The central correction was separating model selection and threshold selection from the outer test fold. All future UMCG comparisons should retain that protocol, use the same split manifest, save predictions, and report both threshold-independent metrics (ROC-AUC/PR-AUC) and threshold-dependent metrics.

## 9. Remaining actions before a final clinical claim

1. Restore the Google Drive CSV/JSON prediction and metric artifacts into a reproducible results archive.
2. Recompute all reported metrics from saved predictions using one explicit positive-class convention.
3. Compare CAM, no-CAM, dual-branch, augmentation and aspect-ratio variants on identical outer folds.
4. Report mean ± SD and pooled out-of-fold metrics, with confidence intervals where appropriate.
5. Confirm whether images are independent at the patient/lesion level and audit duplicate or near-duplicate images.
6. Do not describe the model as clinically ready or superior until a complete leakage-free comparison is archived.
