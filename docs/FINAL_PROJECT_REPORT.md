> **Updated Part A Comparison:** `part_a_numerical/04_model_comparison.ipynb` now provides the unified validation-selected comparison across all 11+ Part A candidates (Linear raw/log1p, Ridge, NumPy GD, KNN, Decision Tree, Random Forest, Gradient Boosting, Voting, and Stacking) on the same 2,288 / 573 / 716 split, selecting **Linear Regression (`log1p` target)** (Val MAE `142,419.45`, Test MAE `144,221.02`, RMSE `304,581.55`, R² `0.7120`). See [`submission/ML_Project_Final_Report.md`](../submission/ML_Project_Final_Report.md) and [`models/part_a_model_comparison_test.csv`](../models/part_a_model_comparison_test.csv).

# ML Project — Final Project Report

## Requirements status

| Area | Status | Evidence |
|---|---|---|
| Part A EDA, preprocessing and train/test evaluation | Complete | Existing EDA and model notebooks; saved test metrics and predicted-vs-actual plots |
| Part A LR and tuned KNN | Complete | Existing training notebooks/artifacts; 5-fold KNN search documented |
| Part B LR, KNN and K-Means | Complete | Existing shared extraction and evaluation artifacts; validation tuning, test classification reports, train-only cluster mapping |
| Part C English LR and LinearSVC | Complete | Saved artifacts; SVM validation search and test report |
| Arabic text bonus | Complete | Existing SANAD pipeline, train-only TF-IDF, saved Arabic model/vectorizer |
| Stacking ensemble bonus | Complete with limitation | Saved pipeline; same seeded raw test rows; no improvement over LR |
| NumPy regression bonus | Complete | Original iteration-capped fit retained; an audited converged fit and train-only diagnostics are added |
| Streamlit inference | Complete | Root app loads every available model artifact; prediction smoke checks passed |

## Project overview

The project covers numerical regression, flower image classification, and English/Arabic news classification. Notebooks train and evaluate models; the root Streamlit app loads saved artifacts for inference only.

## Data and evaluation protocol

- **Cars:** `data/CAR DETAILS FROM CAR DEKHO.csv`: 4,340 source rows; 763 duplicate rows removed, leaving 3,577. Seed 42, 80/20 split (2,861 train, 716 test). Encoders/scalers are fit on training data. The persisted split has 43 features.
- **Flowers:** five classes (daisy, dandelion, rose, sunflower, tulip); persisted PCA features have 150 columns. Stratified split: 3,021/648/648 train/validation/test (4,317 total). Per-class counts (train/validation/test) are daisy 535/114/115, dandelion 736/158/158, rose 549/118/117, sunflower 513/110/110, tulip 688/148/148; every class exceeds 100 images.
- **BBC news:** raw source file has 2,225 articles. Stratified 70/15/15 split, seed 42: 1,464/314/314. Cleaning lowercases, removes markup/URLs, punctuation and digits, English stopwords, then lemmatizes. TF-IDF (5,000 terms) is fitted on train only.
- **SANAD Arabic news:** raw source has 21,000 articles in seven balanced categories. Stratified 70/15/15 split: 14,700/3,150/3,150. Cleaning normalizes diacritics/tatweel and letter variants; removes punctuation/numbers and Arabic stopwords; ISRI stemming follows. TF-IDF (5,000 terms) is fit on train only.

## Part A — Numerical regression

| Model | MAE | RMSE | R² | n |
|---|---:|---:|---:|---:|
| Linear Regression | 144,221.02 | 304,581.55 | 0.7120 | 716 |
| KNN Regressor | 163,156.95 | 386,134.43 | 0.5371 | 716 |
| NumPy Linear Regression | 144,278.67 | 304,840.48 | 0.7115 | 716 |
| Stacking Ensemble | 158,168.70 | 356,777.62 | 0.6049 | 716 |

The saved Linear Regression and KNN artifacts are compared on the same persisted 716-row test split. KNN was tuned over 120 settings with five-fold CV on training data in the existing notebook; the saved KNN Regressor uses k=5, uniform weights, Euclidean distance. The prior `knn_regression_test_metrics.json` differed from a direct evaluation of the saved model. Its values were MAE 163,327.34, RMSE 386,197.13, R² 0.5370; the corrected values are MAE 163,156.95, RMSE 386,134.43, R² 0.5371. The JSON lacked run provenance, so the exact earlier run cannot be identified. The current KNN artifact’s stored fit matrix and targets exactly match the persisted training split, and applying the saved train-fitted preprocessor to the reproducible raw test rows exactly recreates the persisted test matrix. The original JSON was backed up to `models/knn_regression_test_metrics.pre_audit_backup.json`; the corrected JSON now records MAE 163,156.95, RMSE 386,134.43, R² 0.5371 plus artifact/split/prediction hashes. This resolves the published metric pairing; see `models/knn_regression_metric_audit.json` for checks and old values.

The stacking pipeline contains train-fitted scaling/one-hot encoding, Ridge, distance-weighted KNN and Random Forest base learners, with Ridge as meta-model. It does not outperform single Linear Regression on this test split. The notebook data cell now reconstructs the same raw-row random_state=42 split because the persisted `numerical_split.joblib` contains processed arrays, not raw columns. Ensemble preprocessing uses year and derived age as separate features, unlike the standalone persisted 43-column preprocessing; it remains a distinct pipeline on the same rows.

NumPy bonus: `NumpyGradientDescentLinearRegression` uses the objective `J(w)=||Xw-y||²/(2m)`, gradient `Xᵀ(Xw-y)/m`, and update `w ← w − η∇J` with NumPy matrix operations. It models log1p(price), then uses expm1 for evaluation. The first version used an extremely strict coefficient-update tolerance (`1e-11`) and stopped at 20,000 iterations even though the gradient was still decreasing; its 20,000-step model remains preserved. Diagnosis found the 44-column augmented design has rank 39 because the one-hot columns are redundant with the intercept. Numeric columns were standardized and one-hot columns are bounded; the stable step was about 0.273. The old coefficient-step stopping rule was therefore a poor convergence indicator for this rank-deficient design. The implementation now uses a relative gradient norm criterion (`tol=1e-6`) and permits up to 100,000 steps. The new version converged after 25,222 updates. A separate 80/20 train/validation diagnostic split was made only from the original 2,861 training rows; its half-MSE fell from 81.31/81.51 at initialization to 0.06978/0.08277 at the stopping point. The final model was refit on all 2,861 training rows and evaluated on the unchanged 716-row test split. Both versions remain close to sklearn Linear Regression and slightly worse on test metrics; detailed before/after metrics are below. The old model artifact remains untouched; the converged fit is saved separately as `models/numpy_linear_regression_converged_model.joblib`.

Comparison chart: [numerical model comparison](figures/numerical_model_comparison.png).

### NumPy convergence version comparison

| Version | Iterations | Stopping state | MAE | RMSE | R² |
|---|---:|---|---:|---:|---:|
| Scikit-learn Linear Regression | — | analytical fit | 144,221.02 | 304,581.55 | 0.7120 |
| Original NumPy fit | 20,000 | iteration cap; old criterion unmet | 144,278.67 | 304,840.48 | 0.7115 |
| NumPy relative-gradient fit | 25,222 | relative gradient ≤ 1e-6 | 144,283.44 | 304,843.93 | 0.7115 |

The updated objective and relative-gradient trajectory is shown in [the convergence diagnostics plot](figures/numpy_gradient_descent_diagnostics.png); sampled loss and gradient values are in `docs/numpy_gradient_descent_loss_curve.csv`, and full diagnostics in `models/numpy_linear_regression_convergence_diagnostics.json`. The first version’s saved model and metric JSON are retained.

## Part B — Flower image classification

Image features total 5,348: HSV histogram 512, HOG 1,764 and resized pixels 3,072. The existing pipeline applies scaling and PCA to 150 dimensions. Validation tuning selected LR C=0.001 and KNN k=15, uniform/cosine. All test metrics below use 648 test images.

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.6265 | 0.6196 | 0.6245 |
| KNN Classifier | 0.5494 | 0.5394 | 0.5437 |
| K-Means (train-only label mapping) | 0.2840 | — | 0.2789 |

### Logistic Regression per-class metrics
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| daisy | 0.5960 | 0.5130 | 0.5514 | 115 |
| dandelion | 0.6324 | 0.7405 | 0.6822 | 158 |
| rose | 0.6068 | 0.6068 | 0.6068 | 117 |
| sunflower | 0.6471 | 0.6000 | 0.6226 | 110 |
| tulip | 0.6414 | 0.6284 | 0.6348 | 148 |

Confusion matrix (true rows, predicted columns; order: daisy, dandelion, rose, sunflower, tulip):
```text
[[59, 23, 13, 14, 6], [11, 117, 6, 15, 9], [8, 10, 71, 5, 23], [6, 21, 3, 66, 14], [15, 14, 24, 2, 93]]
```

### KNN Classifier per-class metrics
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| daisy | 0.5158 | 0.4261 | 0.4667 | 115 |
| dandelion | 0.4852 | 0.7278 | 0.5823 | 158 |
| rose | 0.5946 | 0.3761 | 0.4607 | 117 |
| sunflower | 0.6190 | 0.5909 | 0.6047 | 110 |
| tulip | 0.6058 | 0.5608 | 0.5825 | 148 |

Confusion matrix (true rows, predicted columns; order: daisy, dandelion, rose, sunflower, tulip):
```text
[[49, 39, 7, 7, 13], [22, 115, 2, 12, 7], [7, 35, 44, 9, 22], [6, 25, 2, 65, 12], [11, 23, 19, 12, 83]]
```

K-Means is unsupervised: it learns clusters without labels. Cluster IDs have no natural class meaning; the saved cluster-to-class mapping was learned from training labels only. Mapped test accuracy is low. Test silhouette is 0.0699 and describes feature-space separation, not class correctness.

## Part C — Text classification

English LinearSVC C was selected by validation macro-F1 from [0.01, 0.1, 1, 10, 100]; the selected value is 0.1. English Logistic Regression selected C=1 in the existing notebook. Final test reports follow.

### English Logistic Regression
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| business | 0.9605 | 0.9733 | 0.9669 | 75 |
| entertainment | 0.9474 | 0.9818 | 0.9643 | 55 |
| politics | 0.9655 | 0.9492 | 0.9573 | 59 |
| sport | 1.0000 | 1.0000 | 1.0000 | 74 |
| tech | 0.9796 | 0.9412 | 0.9600 | 51 |

Accuracy 0.9713; macro-F1 0.9697; weighted-F1 0.9713; n=314; vocabulary=5000.
Confusion matrix (rows=true, columns=predicted; order: business, entertainment, politics, sport, tech):
```text
[[73, 0, 1, 0, 1], [0, 54, 1, 0, 0], [1, 2, 56, 0, 0], [0, 0, 0, 74, 0], [2, 1, 0, 0, 48]]
```

### English Linear SVM
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| business | 0.9605 | 0.9733 | 0.9669 | 75 |
| entertainment | 0.9474 | 0.9818 | 0.9643 | 55 |
| politics | 0.9655 | 0.9492 | 0.9573 | 59 |
| sport | 1.0000 | 1.0000 | 1.0000 | 74 |
| tech | 0.9796 | 0.9412 | 0.9600 | 51 |

Accuracy 0.9713; macro-F1 0.9697; weighted-F1 0.9713; n=314; vocabulary=5000.
Confusion matrix (rows=true, columns=predicted; order: business, entertainment, politics, sport, tech):
```text
[[73, 0, 1, 0, 1], [0, 54, 1, 0, 0], [1, 2, 56, 0, 0], [0, 0, 0, 74, 0], [2, 1, 0, 0, 48]]
```

Arabic Logistic Regression and Arabic LinearSVC both use Arabic-specific preprocessing and a train-fitted 5,000-term TF-IDF vectorizer on the 21,000-article SANAD dataset (14,700 train / 3,150 validation / 3,150 test). Validation macro-F1 selected `C=1` for Logistic Regression and `C=1.0` for LinearSVC.

### Arabic Logistic Regression
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Culture | 0.9603 | 0.9667 | 0.9635 | 450 |
| Finance | 0.9911 | 0.9867 | 0.9889 | 450 |
| Medical | 0.9754 | 0.9689 | 0.9721 | 450 |
| Politics | 0.9632 | 0.9889 | 0.9759 | 450 |
| Religion | 0.9634 | 0.9356 | 0.9493 | 450 |
| Sports | 0.9978 | 0.9933 | 0.9955 | 450 |
| Tech | 0.9604 | 0.9711 | 0.9657 | 450 |

Accuracy 0.9730; macro-F1 0.9730; weighted-F1 0.9730; n=3150; vocabulary=5000.
Confusion matrix (rows=true, columns=predicted; order: Culture, Finance, Medical, Politics, Religion, Sports, Tech):
```text
[[435, 0, 0, 2, 13, 0, 0], [0, 444, 2, 1, 0, 0, 3], [0, 0, 436, 1, 2, 0, 11], [3, 0, 1, 445, 0, 1, 0], [13, 1, 2, 9, 421, 0, 4], [0, 0, 0, 2, 1, 447, 0], [2, 3, 6, 2, 0, 0, 437]]
```

### Arabic LinearSVC
| Metric | Value |
|---|---:|
| Selected C (validation macro-F1) | 1.0 |
| Test Accuracy | 0.9778 |
| Macro Precision | 0.9778 |
| Macro Recall | 0.9778 |
| Macro-F1 | 0.9778 |
| Weighted-F1 | 0.9778 |

Saved artifacts: `models/arabic_svm_model.joblib`, `models/arabic_svm_pipeline.joblib`, `models/arabic_logistic_pipeline.joblib`, `models/arabic_svm_test_metrics.json`, `models/arabic_svm_metadata.json`, `models/arabic_model_comparison.json`, `models/arabic_preprocessing_config.json`.

## Streamlit inference

Launch from the project root using the specified environment:

```bash
TF_PY="/mnt/Basic\x20data partition/environments/tf_env/bin/python"
"$TF_PY" -m streamlit run app.py
```

The app offers five numerical model options, three flower models, English Logistic Regression and Linear SVM, and Arabic Logistic Regression and Linear SVM. It loads existing artifacts; no training/tuning occurs in the app.

## Limitations

- Existing notebooks may have inspected test metrics during iterative experiments; this is not represented as a newly untouched blind benchmark.
- The former KNN metric JSON was unprovenanced and inconsistent with the current artifact. It is preserved as a backup; the corrected, hash-attributed metrics and audit are saved in `models/knn_regression_test_metrics.json` and `models/knn_regression_metric_audit.json`.
- The original NumPy gradient descent artifact remains an iteration-capped result; the new versioned artifact meets the documented relative-gradient criterion, not a claim of unique coefficient convergence in the rank-deficient design.
- The ensemble preprocessing differs from the standalone feature pipeline, although the test rows and labels align.
- Image classifier scores are moderate; K-Means mapped performance is weak.
- Dataset provenance is not independently validated; file names and project notebook descriptions are reported.
