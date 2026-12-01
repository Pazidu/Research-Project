# Technical Audit: Melanoma Skin Cancer Detection Using EfficientNet and Channel Attention Module

## Audit scope and evidence policy

This audit is based on a recursive, read-only inspection of the workspace on 2026-11-04. Project code and notebooks were not executed and existing files were not modified. The workspace contains **147 Python files and 24 Jupyter notebooks**. No repository `.csv` or `.json` result files were found; JSON inside notebooks was treated as notebook structure, not as an external result file. Google Drive/Colab paths were recorded only as configuration evidence. Credentials, tokens and other secret-like values were not reproduced.

Code locations below use repository-relative paths. Notebook cell numbers are one-based. A result is called **recorded** only when it appears in a saved notebook output or an explicit source-code comment. A metric that is merely computed by code is **not a result**.

## Executive summary

- **Explicit version labels:** V1 through V40 were found in source/comments. These labels are not one-to-one with files: several files repeat historical labels or contain comparison text, so “40 versions” is an inventory of labels, not 40 independently verified runs.
- **Datasets named:** HAM10000 is referenced in the project title/files and the main binary image pipeline is named `newdata`; UMCG is used by the clinical/cross-validation pipeline. MED-NODE was **not found** in executable code or recorded outputs.
- **Most complete recorded experiment:** `experiment20.ipynb` (V20). It records a 300×300 EfficientNetV2-S two-stage run, dataset counts, threshold 0.415, ROC-AUC 0.8836 and PR-AUC 0.5269. Its default/selected threshold reporting is not fully suitable for selecting a final medical classifier without resolving the class-label/confusion-matrix inconsistency described below.
- **Best recorded accuracy-like result:** `clinicalModel_melanoma_research_progress_colab.ipynb` reports mean fold accuracy 0.8714 (plus mean sensitivity 0.8714, specificity 0.9000, precision 0.8715, F1 0.8633), but the same held-out fold is used as validation for checkpoint/early-stopping decisions. It is therefore **not an independent estimate**.
- `2026/09/16/V36_EfficientNetV2S_ChannelSpatialAttention_StrongerHead_DriveCheckpoints.py` and `2026/11/03/v37.py` implement the most explicit validation-only threshold protocol, but neither has saved execution output in the workspace. Their test metrics are **Not found**.
- A fair final-model choice cannot be verified from the repository alone. Do not claim V36/V37 superiority or state-of-the-art performance.

## 1. Workspace structure and experiment inventory

### Important folders and files

| Area | Important contents | Audit interpretation |
|---|---|---|
| Root notebooks | `experiment20.ipynb`, `EfficientNetV2S_HAM10000_RAM_SAFE.ipynb`, `06_29_full_fixed1.ipynb`, `datasetImballenced_problem_fixed_test2.ipynb`, `clinicalModel_melanoma_research_progress_colab.ipynb` | Main recorded experiments and outputs |
| `2026/08`–`2026/09` | `experiment2.py` through `experiment40*.py` and related clinical scripts | Chronological experiment series; many are code-only or repeat/variant files |
| `2026/09/16` and `2026/11/03` | V36 and V37 attention implementations | Controlled methodology, but no saved run output |
| `Efficientnet_v2S`, `EfficientNet_v2M`, `MobileNetv4` | EfficientNetV2-S/V2-M and MobileNetV3 alternatives | Backbone comparisons and variants |
| `EdgeMap` and `Dual Stage` | edge branch, feature fusion and two-stage variants | Dual-input/feature-fusion experiments |
| `Notebooks` and root scripts | fixed, overfitting-reduction, mobile and edge-map versions | Duplicated or provisional iterations |

The complete file inventory was read recursively. Important named files include:

- `experiment20.ipynb` (V20, recorded results).
- `clinicalModel_melanoma_research_progress_colab.ipynb` (UMCG five-fold output).
- `EfficientNetV2S_HAM10000_RAM_SAFE.ipynb`, `06_29_full_fixed1.ipynb`, and `datasetImballenced_problem_fixed_test2.ipynb` (HAM/newdata dual-branch runs with embedded training logs).
- `2026/09/16/V36_EfficientNetV2S_ChannelSpatialAttention_StrongerHead_DriveCheckpoints.py` (V36).
- `2026/11/03/v37.py` (V37).
- `Correct_Middle_Feature_Fusion.py`, `Two_stage_Dermomodel.py`, `Updated_dermomodel.py`, `Updated_clinicalmodel.py`, `Update_dermomodel_colabSSD.py`.
- `Efficientnet_v2S/Updated_dermomodel_v2S.py`, `EfficientNet_v2M/Updated_dermomodel_v2M.py`, `MobileNetv4/dermomodel_mobilenetV3L.py`.
- `EdgeMap/Updated_dermomodel_v2S+EdgeMap.py` and the edge-map/middle-layer-fusion subfolders.

### Chronological/version inventory

The source contains explicit labels **V1–V40**. The chronological series is represented mainly by:

1. `2026/08/10/experiment2.py` through `2026/08/31/experiment23.py.py`;
2. `2026/09/01/experiment24.py` through `2026/09/22/experiment40*.py`;
3. clinical/UMCG variants in `2026/09/28`–`2026/10/21`;
4. V36/V37 attention scripts in `2026/09/16` and `2026/11/03`.

The labels are ambiguous in places: for example, files named `experiment20.py`, `experiment21.py.py`, etc. contain references to multiple V-number comparisons. Some later files also retain comments such as “V36” while being used as V37. Therefore, filenames and comments must not be used as proof that every label was executed.

### Experiment/configuration comparison

| Experiment/version | Architecture/backbone | Input/configuration | Training and attention | Dataset/result status |
|---|---|---|---|---|
| V20 (`experiment20.ipynb`, cells 4–24) | EfficientNetV2-S, ImageNet weights | 300×300, batch 4 | Stage 1 12 epochs at 1e-4; Stage 2 10 epochs at 5e-6; fine-tune fraction 0.35; weighted focal loss, melanoma weight 1.5, gamma 1.0; augmentation in cell 14 | `newdata`; complete recorded test output |
| UMCG clinical run (`clinicalModel_melanoma_research_progress_colab.ipynb`, cells 3–13) | EfficientNetB3 ImageNet, clinical/edge branch and middle-layer feature fusion | batch 16; 5 folds; 100-epoch maximum | last 20 backbone layers trainable; binary focal loss; class weights with melanoma multiplier 1.5; checkpoint monitors validation accuracy | UMCG; recorded fold metrics, but test-fold leakage |
| HAM/newdata dual branch (`EfficientNetV2S_HAM10000_RAM_SAFE.ipynb`, cells 3–24) | EfficientNetV2-S RGB branch plus edge branch, convolutional edge feature extraction, concatenation and pooled head | 256×256; batch/configuration in cells 5–16 | frozen/fine-tuned EfficientNet variants; channel-attention/SE-style blocks in variants; test accuracy output exists, but protocol varies by notebook | Recorded test output exists; exact fair comparison not established |
| `06_29_full_fixed1.ipynb`, cells 5–17 | EfficientNetV2-S, dual RGB/edge input, CBAM-style channel attention | 256×256; batch 16; 40 epochs; 3-epoch warm-up | last 160 backbone layers trainable; categorical focal loss; class weights; warm-up/cosine schedule; checkpoint/early stopping on validation AUC | Embedded training logs; final recorded test accuracy 0.7555 |
| Imbalance fix (`datasetImballenced_problem_fixed_test2.ipynb`, cells 5–16) | EfficientNetV2-S RGB/edge dual branch; channel/SE-style fusion | 256×256; batch 16; 30 epochs | class-weight calculation and augmentation; checkpoint/early stopping on `val_auc`; last 160 backbone layers trainable | Embedded validation training logs; final full metric set not recorded in the source output |
| V36 (`2026/09/16/...V36...py`) | EfficientNetV2-S → SE channel attention → 7×7 spatial attention → GAP → Dense 512 → Dropout .45 → Dense 128 → Dropout .35 → sigmoid | 300×300; batch 4; 12+10 epochs; 1e-4 then 1e-5; fine-tune 60% | focal gamma 1; melanoma weight 1.5; threshold selected on validation for sensitivity ≥0.70, maximize F1 | Code-only; no persisted metric output |
| V37 (`2026/11/03/v37.py`, cells/comments 1–42) | Same as V36 | 300×300; batch 4; 12+10 epochs; 1e-4 then 1e-5; fine-tune 60% | Controlled change claimed: melanoma focal weight 1.5→1.0; validation-only threshold | Code-only; no persisted metric output; internal print headings still say V36 in multiple places |
| MobileNet alternatives | MobileNetV3Large/Small and MobileNetV4 variants | Varies by script/notebook | Varies; attention/edge-map variants | Some recorded accuracy outputs, but no standardized metric table |
| EfficientNetV2-M alternatives | EfficientNetV2-M | Varies | last 100 layers mentioned in `EfficientNet_v2M/Updated_dermomodel_v2M.py` | Code/comment result only: test accuracy 0.8892 |

### Incomplete, failed, duplicated or provisional items

- Many dated `.py` files contain training code and print statements but no execution output, saved predictions or result artifacts.
- Several notebooks are near-duplicates (`fixed1`, `fixed4`, `fully_fixed`, `newType_fixed2`, `v2s_fullEdited`, `19_fixed1`, and dual-branch variants).
- `experiment20.ipynb` itself records a completed run, but its class-report/confusion-matrix semantics need reconciliation.
- V37 appears to be a copied/renamed V36 pipeline: configuration says V37, while several headings and final messages say V36.
- Checkpoint paths are mostly external Google Drive paths; the actual `.keras` files are not in the workspace and cannot be independently inspected.

## 2. Dataset audit

### `newdata` / HAM-related binary dataset

The executable pipelines use a directory layout:

```text
newdata/
  train/{non_melanoma,melanoma}
  valid/{non_melanoma,melanoma}
  test/{non_melanoma,melanoma}
```

The clearest recorded counts are in `experiment20.ipynb`, cell 6 output:

| Split | Melanoma | Non-melanoma | Total |
|---|---:|---:|---:|
| Train | 7,122 | 7,122 | 14,244 |
| Validation | 111 | 890 | 1,001 |
| Test | 112 | 890 | 1,002 |

Important qualification: the training count is balanced in the recorded V20 directory (the code also uses class-weighted focal loss), whereas validation and test remain highly imbalanced. The source does not establish whether the 7,122 melanoma/non-melanoma files are original images, generated augmentations, oversampled copies, or a mixture. The original HAM10000 source count, lesion/patient grouping, licence, preprocessing provenance, duplicate check and leakage check are **Not found**.

### Preprocessing and augmentation

- V20 uses `image_dataset_from_directory`, resizes to 300×300, and uses class names `["non_melanoma", "melanoma"]` (`experiment20.ipynb`, cells 4, 12 and 17).
- V20 has a Keras augmentation pipeline in cell 14; the exact operations must be transcribed from the notebook cell for the final report, but augmentation is applied in the model/training path rather than to validation/test folders.
- The 256×256 dual-branch notebooks use RGB preprocessing and an edge/Sobel-like branch. Training augmentation is present in the training dataset/model path; validation and test are generally loaded with `shuffle=False`.
- V36/V37 explicitly apply random horizontal/vertical flip, rotation 0.08, zoom 0.10, translation 0.05, contrast 0.10 and brightness 0.08 to training batches only (`2026/11/03/v37.py`, cells 7–8).
- No verified duplicate-image or patient-level split audit was found.

### Other datasets

- **UMCG:** The UMCG clinical notebook uses `/content/drive/MyDrive/UMCG`, creates a stratified five-fold directory at `kfolddata`, and records 170 images per fold split as 136 train and 34 held-out images. Each held-out fold output shows 20 non-melanoma and 14 melanoma (`clinicalModel_melanoma_research_progress_colab.ipynb`, cells 3–5).
- **MED-NODE:** Not found.
- Dataset source descriptions, licence details, acquisition protocol and patient/lesion identifiers: **Not found**.

## 3. HAM/newdata results and fair comparison

### Reliable recorded results

| Source | Protocol | Recorded metrics |
|---|---|---|
| V20, `experiment20.ipynb`, cells 23–24 | Test evaluation at the notebook’s model threshold/default evaluation | Accuracy 0.8922; ROC-AUC 0.9591; loss 0.2572. The output confusion matrix is `[[24, 88], [20, 870]]`. Classification report shows melanoma precision 0.55, recall 0.21, F1 0.31; non-melanoma precision 0.91, recall 0.98, F1 0.94. |
| V20 threshold-selected output, cells 20–24 | Threshold selected from validation; source prints selected threshold 0.415 | ROC-AUC 0.8836; PR-AUC 0.5269; precision 0.3930; sensitivity 0.7054; specificity 0.8629; F1 0.5048. The corresponding accuracy, balanced accuracy and confusion matrix for this selected row are not all visible in the saved output extraction. |
| `06_29_full_fixed1.ipynb`, cell 16 | Dual-branch test evaluation plus TTA code | Test accuracy 0.7555 is printed. AUC/precision/recall are printed by code, but their final values are not recorded in the saved output. |
| `Dual_Stage/Two_stage_Dermomodel_III.ipynb`, cell 18 | Test-time augmentation | Final TTA accuracy 0.88722557. Other required metrics are Not found. |
| `Notebooks/2stage_v2s.ipynb`, cell 15 | Two-stage EfficientNetV2-S | Final test accuracy 0.9142. Other required metrics/protocol are Not found in the saved output. |
| `Notebooks/Updated_dermomodel_v2S+EdgeMap.ipynb`, cell 11 | Edge-map variant | Final test accuracy 0.8782. Other required metrics are Not found. |
| `Notebooks/dermomodel_mobilenetv3L.ipynb`, cell 16 | MobileNetV3Large alternative | Final test accuracy 0.8802. Other required metrics are Not found. |

### V36/V37 methodology

The V36/V37 code computes ROC-AUC and PR-AUC from continuous probabilities, then calculates accuracy, precision, sensitivity/recall, specificity, F1, balanced accuracy and TN/FP/FN/TP from a selected threshold. Thresholds are scanned from 0.01 to 0.995 in increments of 0.005. The selected validation threshold maximizes F1 subject to sensitivity ≥0.70 (`2026/11/03/v37.py`, cells 24–35). Test data is not used for threshold selection in the intended protocol; test-set best-F1 and best-balanced-accuracy rows are explicitly diagnostic only.

However, V37 has no recorded execution output or `V37_results.json` in this workspace. The code creates that file on Google Drive, but the file is absent locally. Therefore all V37 validation/test metrics, threshold, confusion matrix and class counts are **Not found**.

### Fair-comparison conclusion

The experiments were not evaluated under one common protocol:

- input sizes vary (224, 256 and 300);
- batch sizes vary (4 and 16);
- some runs use class weights, some oversampling, some focal loss, and some none;
- some runs report only accuracy, some report AUC, and V20 reports threshold sweeps;
- thresholds are not consistently documented;
- some comparisons use TTA;
- validation and test class distributions differ substantially;
- checkpoints are monitored by different metrics (`val_accuracy`, `val_loss` or `val_auc`);
- some outputs are training logs or comments rather than independently saved predictions.

Consequently, no single “best model” can be declared fairly from the current workspace. V20 is the best-documented complete binary test experiment, not a verified best model overall.

## 4. UMCG experiments and leakage assessment

### Recorded fold results

`clinicalModel_melanoma_research_progress_colab.ipynb`, cell 5 output records:

| Fold | Accuracy | ROC-AUC | TN | FP | FN | TP | Sensitivity | Specificity | Precision | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.8824 | 0.9357 | 16 | 4 | 0 | 14 | 1.0000 | 0.8000 | 0.7778 | 0.8750 |
| 2 | Not visible in extracted output | Not visible | Not found | Not found | Not found | Not found | 0.8571 | 0.9500 | 0.9231 | 0.8889 |
| 3 | Not visible in extracted output | Not visible | 18 | 2 | 4 | 10 | 0.7143 | 0.9000 | 0.8333 | 0.7692 |
| 4 | Not visible in extracted output | Not visible | Not found | Not found | Not found | Not found | 0.7857 | 1.0000 | 1.0000 | 0.8800 |
| 5 | Not visible in extracted output | Not visible | 17 | 3 | 0 | 14 | 1.0000 | 0.8500 | 0.8235 | 0.9032 |
| Mean output | 0.8714 | Not found | Not pooled | Not pooled | Not pooled | Not pooled | 0.8714 | 0.9000 | 0.8715 | 0.8633 |

The notebook code uses each fold’s `test` directory as `val_set` in `model.fit`, monitors `val_accuracy`, applies early stopping on `val_loss`, restores best weights, and then evaluates that same `val_set` (`clinicalModel_melanoma_research_progress_colab.ipynb`, cell 5). This is evaluation leakage: the held-out fold influences training/checkpoint selection and is then reported as test performance. The five-fold means must therefore be labelled provisional/optimistic, not independent cross-validation estimates.

A corrected UMCG protocol should use an inner validation split within each training fold (or nested cross-validation) for early stopping/checkpoint/threshold decisions and reserve the outer fold exclusively for final prediction.

## 5. Implemented methodology

### V36/V37 architecture

```text
RGB image (300x300x3)
  -> ImageNet EfficientNetV2-S feature extractor
  -> ChannelAttention / squeeze-excitation
  -> SpatialAttention: channel mean + channel max -> 7x7 convolution -> sigmoid
  -> GlobalAveragePooling2D
  -> Dense(512, ReLU) -> Dropout(0.45)
  -> Dense(128, ReLU) -> Dropout(0.35)
  -> Dense(1, sigmoid) = P(melanoma)
```

Channel attention uses global average pooling, Dense(C/16, ReLU), Dense(C, sigmoid), reshape to 1×1×C and channel-wise multiplication. Spatial attention concatenates channel-wise average and maximum maps and applies a 7×7 sigmoid convolution. This is implemented in `2026/11/03/v37.py`, cells 11–12.

Training is two-stage: stage 1 freezes the EfficientNet backbone and trains the attention/head at Adam 1e-4 for 12 epochs; stage 2 unfreezes the final 60% of backbone layers, freezes BatchNorm layers, and trains at 1e-5 for 10 epochs. Checkpoints monitor validation AUC and `ReduceLROnPlateau` is used (`v37.py`, cells 14–22). V37’s only intended change from V36 is melanoma focal-loss weight 1.5→1.0.

### V20 architecture

V20 uses an EfficientNetV2-S ImageNet backbone with a binary classifier head and weighted focal loss. The notebook shows a 300×300 input, 12-epoch frozen stage, 10-epoch fine-tuning stage, 0.35 fine-tune fraction, Adam learning rates 1e-4 and 5e-6, focal gamma 1.0 and melanoma weight 1.5 (`experiment20.ipynb`, cells 4, 14–20). Exact head-layer details and augmentation operations should be copied directly from the notebook before final submission; the model summary is present in cell 17 output.

## 6. Evaluation methodology and problems

### Positive practices found

- V36/V37 separate validation threshold selection from test evaluation in code.
- ROC-AUC and average precision/PR-AUC are calculated from probabilities, not hard labels.
- Specificity is explicitly calculated as TN/(TN+FP).
- Class imbalance is acknowledged through focal loss, class weighting or balanced sampling.
- Seeds are set in V37 (`SEED=42`).

### Problems requiring correction or confirmation

1. **UMCG test leakage:** the test fold is used as validation for checkpoint and early-stopping decisions.
2. **Inconsistent class semantics:** V20 declares class order `["non_melanoma", "melanoma"]`, but the printed classification report and confusion-matrix interpretation do not unambiguously align. The matrix `[[24,88],[20,870]]` and the report’s melanoma support/recall should be recomputed from saved predictions.
3. **V20 threshold provenance:** threshold 0.415 is recorded as validation-selected, but the complete validation selection table and selected-threshold confusion matrix are not present in the repository.
4. **Metric incompleteness:** many models report only accuracy; sensitivity, specificity, F1, balanced accuracy, ROC-AUC and PR-AUC are missing.
5. **Threshold inconsistency:** 0.5/default, validation-selected, diagnostic best-F1-on-test and TTA results are mixed across experiments.
6. **No saved predictions:** independent recomputation of metrics is not possible for most runs.
7. **No duplicate/patient-level audit:** image-level random splitting may permit correlated lesions or duplicate images across splits.
8. **External artifacts missing:** checkpoints, final models, threshold JSON/CSV files and V37’s advertised results JSON are stored at Drive paths not present locally.
9. **V37 naming inconsistency:** the file/configuration says V37 but many headings print V36; this must be corrected before treating it as a final reproducible implementation.
10. **Training/evaluation imbalance:** V20 balances training but evaluates on an imbalanced test set; accuracy alone is misleading.

## 7. Findings and recommended final reporting position

### Chronological improvements and negative results

- The project progressed from single EfficientNet/MobileNet baselines to EfficientNetV2-S, dual RGB/edge branches, feature fusion, channel attention, spatial attention and stronger classifier heads.
- Dual-branch and edge-map variants do not show a monotonic improvement: recorded accuracies include 0.7555, 0.8782, 0.8872 (TTA), 0.9142 and 0.8802 under different protocols.
- V20’s accuracy 0.8922 coexists with melanoma recall 0.21 in its classification report, demonstrating why accuracy alone is unsuitable for this imbalanced task.
- UMCG fold variability is material: sensitivity ranges from 0.7143 to 1.0000 and specificity from 0.8000 to 1.0000.
- V36/V37 are the strongest *methodological design* in the repository because they specify validation-only threshold selection and balanced metrics, but they are not the strongest verified results because their runs are absent.

### Recommended model for the report

**Recommendation:** report V36/V37 as the proposed final architecture only after re-running and archiving the complete outputs with an independent test set. Until then, use V20 as the most complete recorded baseline and explicitly label the UMCG results as leakage-affected provisional results. Do not name V37 the best-performing model on current evidence.

For the final report, rerun every shortlisted model with:

- one fixed split or nested patient-level cross-validation;
- identical preprocessing, threshold policy and metrics;
- validation-only checkpoint and threshold selection;
- untouched test data used once;
- saved predictions, confusion matrices, class counts and metric JSON;
- duplicate/near-duplicate and patient/lesion leakage checks.

## 8. Chapter-ready information

### Chapter 1 – Introduction

The workspace supports the motivation of automated melanoma/non-melanoma classification under severe class imbalance and the use of transfer learning/attention. An approved aim, objectives, research questions, clinical motivation wording and supervisor-approved scope are **Not found**.

### Chapter 2 – Related Work

The workspace contains implementation references and comments describing SE/channel attention, CBAM-style spatial attention, EfficientNetV2 and edge-map fusion. A complete bibliography, source papers, DOI list and literature comparison table are **Not found**.

### Chapter 3 – Methodology

The implementable V36/V37 methodology is documented above: ImageNet EfficientNetV2-S, channel attention, spatial attention, global pooling, two-layer dropout head, focal loss and two-stage fine-tuning. The V20 dataset folder protocol and UMCG stratified five-fold construction are also traceable above.

### Chapter 4 – Experimental Setup

Verified settings include V20 (300×300, batch 4, 12+10 epochs, 1e-4/5e-6, melanoma weight 1.5) and V36/V37 (300×300, batch 4, 12+10 epochs, 1e-4/1e-5, 60% fine-tuning). Hardware, exact package versions, training duration, original image provenance and licensing are **Not found** or only partially printed in notebooks.

### Chapter 5 – Results and Discussion

Use the recorded tables in sections 3 and 4, but preserve their protocol labels and limitations. The results do not support a fair claim that attention, edge fusion or V37 is superior.

### Chapter 6 – Conclusion

Supported conclusion: the workspace demonstrates iterative development of EfficientNet-based melanoma classifiers and explores imbalance handling and attention. Unsupported conclusions: clinical readiness, state-of-the-art performance, statistically significant superiority, novelty of the attention block, or generalisation beyond the available datasets.

## INFORMATION STILL REQUIRED FROM THE RESEARCHER

1. Approved research aim, objectives, research questions and contribution statement.
2. Confirmation of the exact source datasets: HAM10000, UMCG and any other sources; licences, citations and access dates.
3. Confirmation of whether `newdata` is HAM10000-derived, how it was generated, and whether images are original, duplicated, oversampled or augmented.
4. Patient/lesion identifiers and the result of a duplicate/near-duplicate and patient-level leakage audit.
5. Exact augmentation operations for each shortlisted experiment, including whether validation/test were ever augmented.
6. Complete V36 and V37 execution logs, `V37_results.json`, checkpoints, saved predictions, thresholds and confusion matrices.
7. Correct class-label order and recomputed V20 confusion matrix/classification report.
8. An independent, leakage-free UMCG evaluation with inner validation or nested cross-validation.
9. Complete per-experiment metric tables: accuracy, precision, sensitivity, specificity, F1, balanced accuracy, ROC-AUC, PR-AUC, threshold and confusion matrix.
10. Exact final-model choice and whether TTA is part of the intended deployment protocol.
11. Hardware, software/package versions, random seeds for all runs and reproducibility details.
12. Supervisor feedback, approved report structure and any required baselines/statistical tests.
13. Literature sources, related-work references and the paper motivating the channel-attention implementation.
14. Confirmation of whether the 0.9142 `2stage_v2s` result and other accuracy-only outputs used the same test split and independent threshold protocol.

