# Task 03 · Supervised Prediction Comparison

Practical assignment comparing supervised **regression** and **classification** pipelines with leakage-free feature scaling inside scikit-learn `Pipeline` objects, cross-validation on a development split, model selection, and held-out test evaluation using **Python, NumPy, Pandas, Matplotlib, and scikit-learn**.

---

## Data Provenance & Transparency Note

- **Regression (Independent Task):** Self-created synthetic numeric dataset of **20 rows** generated reproducibly with `seed=42` (`y = 18 + 14x - 0.85x² + ε`, `ε ~ N(0, 1.8²)`).
- **Classification (Independent Task):** Built-in scikit-learn **`load_wine`** dataset (`n=178` samples, `13` physicochemical features, `3` wine cultivar categories).
- **Walkthrough Reproduction Folder:** The original Sheet 3 walkthrough document was not present in the workspace, so [`walkthrough_reproduction/`](walkthrough_reproduction/) reproduces a canonical scikit-learn pipeline walkthrough using built-in teaching datasets (`load_diabetes` for regression and `load_iris` for classification).
- **No confidential or external data** is used anywhere in this folder.

---

## Folder Structure

| Path | Description |
| --- | --- |
| [`requirements.txt`](requirements.txt) | Package dependencies (`numpy`, `pandas`, `matplotlib`, `scikit-learn`) |
| [`walkthrough_reproduction/walkthrough.py`](walkthrough_reproduction/walkthrough.py) | Walkthrough reproduction using `load_diabetes` and `load_iris` |
| [`walkthrough_reproduction/walkthrough_output.txt`](walkthrough_reproduction/walkthrough_output.txt) | Captured walkthrough console output |
| [`independent_task/supervised_comparison.py`](independent_task/supervised_comparison.py) | Main comparison script for synthetic regression and `load_wine` classification |
| [`independent_task/output_summary.txt`](independent_task/output_summary.txt) | Full validation tables, selected models, classification report, and held-out examples |
| [`independent_task/regression_comparison.png`](independent_task/regression_comparison.png) | Fitted regression curves and Train vs 4-fold CV RMSE chart |
| [`independent_task/classification_comparison.png`](independent_task/classification_comparison.png) | 5-fold stratified CV scores and held-out confusion matrix heatmap |
| [`independent_task/test_supervised_comparison.py`](independent_task/test_supervised_comparison.py) | Unit, boundary, and regression tests (`10` test cases) |
| [`independent_task/test_results.txt`](independent_task/test_results.txt) | Captured test execution evidence (`10 / 10` passed) |

---

## Execution Instructions

### Prerequisites
- Python 3.10+ (tested on Python 3.13.2)
- Dependencies in `requirements.txt` (`numpy>=2.0`, `pandas>=2.0`, `matplotlib>=3.8`, `scikit-learn>=1.5`)

```bash
cd task-03-supervised-prediction-comparison
pip install -r requirements.txt

# 1. Run walkthrough reproduction (load_diabetes + load_iris)
python walkthrough_reproduction/walkthrough.py

# 2. Run independent supervised comparison (saves output_summary.txt & charts)
python independent_task/supervised_comparison.py

# 3. Run unit, boundary & regression tests
python -m unittest discover -s independent_task -p "test_*.py" -v
```

---

## Regression vs. Classification Output Types

- **Why regression output is numeric:** A regression task predicts a **continuous quantity** (`skill_index`, e.g., `28.69`, `77.36`) where magnitude, ordering, and distance between values are meaningful (`RMSE`, `MAE`, and residuals measure how far the numeric prediction lies from the true number).
- **Why classification output is a category:** A classification task predicts a **discrete class label** (`class_0`, `class_1`, or `class_2` wine cultivar) representing membership in mutually exclusive groups. Averaging class IDs (e.g., `(0 + 2) / 2 = 1`) has no geometric meaning, so performance is evaluated using discrete/probabilistic metrics (`Accuracy`, `Macro F1`, `Precision`, `Recall`, and confusion matrices).

---

## Feature / Target Definitions & Algorithms

### Track 1: Regression (Synthetic Dataset, `n=20`)
- **Feature (`X`):** `weekly_practice_hours` (continuous numeric, `0.5` to `10.0`)
- **Target (`y`):** `skill_index` (continuous numeric score)
- **Split:** `16` development rows / `4` held-out test rows (`random_state=42`)
- **Validation:** 4-fold `KFold` cross-validation on the same development split
- **Models:** `DummyRegressor(strategy="mean")`, `LinearRegression`, and `PolynomialFeatures(degree ∈ {2, 3, 6}) + LinearRegression` inside `StandardScaler` pipelines.

### Track 2: Classification (`load_wine`, `n=178`)
- **Features (`X`):** 13 continuous physicochemical measurements (e.g., `alcohol`, `malic_acid`, `flavanoids`, `color_intensity`, `proline`)
- **Target (`y`):** 3 wine cultivar categories (`class_0`, `class_1`, `class_2`)
- **Split:** `142` development rows / `36` held-out test rows (`stratify=y, random_state=42`)
- **Validation:** 5-fold `StratifiedKFold` cross-validation on the development split
- **Models (every model wraps `StandardScaler` *inside* its `Pipeline` to prevent data leakage):**
  - `LogisticRegression(max_iter=1000, random_state=42)`
  - `KNeighborsClassifier(n_neighbors=5)`
  - `SVC(kernel="rbf", C=1.0, probability=True, random_state=42)`

---

## Validation Results & Selected Models

### Track 1: Regression Results

| Model | Train RMSE | 4-Fold CV RMSE | 4-Fold CV MAE | 4-Fold CV R² |
| --- | ---: | ---: | ---: | ---: |
| Dummy (mean) | `12.6876` | `13.2931 ± 2.72` | `11.984 ± 2.31` | `-2.297 ± 3.56` |
| Linear Regression | `5.4847` | `5.8642 ± 1.81` | `5.236 ± 1.56` | `-0.768 ± 2.80` |
| Polynomial (deg=2) | `1.4338` | `1.6903 ± 0.33` | `1.392 ± 0.41` | `0.924 ± 0.10` |
| **Polynomial (deg=3)** *(selected)* | `1.2096` | **`1.3510 ± 0.29`** | `1.200 ± 0.18` | `0.962 ± 0.04` |
| Polynomial (deg=6) | `1.0839` | `2.9220 ± 2.29` | `2.272 ± 1.54` | `0.853 ± 0.14` |

- **Selected Regressor (lowest CV RMSE):** `Polynomial (deg=3)`
- **Held-out Test Metrics (`n=4`):** RMSE = `3.4802`, MAE = `3.4613`, R² = `0.9776`

| `practice_hours` | Actual Skill | Predicted Skill | Residual (`actual − pred`) |
| ---: | ---: | ---: | ---: |
| `0.5` | `25.34` | `28.69` | `-3.35` |
| `1.0` | `29.28` | `33.35` | `-4.07` |
| `8.0` | `74.05` | `77.36` | `-3.31` |
| `9.0` | `73.42` | `76.54` | `-3.12` |

![Regression Comparison](independent_task/regression_comparison.png)

### Track 2: Classification Results (`load_wine`)

| Model (Scaled Pipeline) | 5-Fold CV Accuracy | 5-Fold CV Macro F1 |
| --- | ---: | ---: |
| Logistic Regression | `0.9791 ± 0.0277` | `0.9796 ± 0.0273` |
| KNN (`k=5`) | `0.9507 ± 0.0353` | `0.9512 ± 0.0365` |
| **SVM (RBF, `C=1.0`)** *(selected)* | **`0.9862 ± 0.0169`** | **`0.9865 ± 0.0167`** |

- **Selected Classifier (highest CV Macro F1):** `SVM (RBF, C=1.0)`
- **Held-out Test Metrics (`n=36`):** Accuracy = **`0.9722`** (`35 / 36` correct), Macro F1 = **`0.9710`**
- **Held-out Confusion Matrix:** `[[12, 0, 0], [0, 14, 0], [0, 1, 9]]` (1 `class_2` row misclassified as `class_1`)

| Sample Idx | Actual Class | Predicted Class | Confidence | Correct |
| ---: | --- | --- | ---: | --- |
| 0 | `class_0` | `class_0` | `0.9893` | `True` |
| 1 | `class_2` | `class_2` | `0.5472` | `True` |
| 2 | `class_0` | `class_0` | `0.9919` | `True` |
| 3 | `class_1` | `class_1` | `0.8313` | `True` |
| 4 | `class_1` | `class_1` | `0.9534` | `True` |
| 5 | `class_0` | `class_0` | `0.9912` | `True` |

![Classification Comparison](independent_task/classification_comparison.png)

---

## Key Observations & Error Analysis

1. **Variance & overfitting on small regression data (key error observed):** Although `Polynomial (deg=3)` narrowly won 4-fold CV (`1.3510` vs `1.6903` for `deg=2`), its **held-out test RMSE jumped to `3.4802`** with **all 4 residuals negative** (`-3.12` to `-4.07`). Inspecting Panel A shows that `deg=3` bent upward slightly near the low edge (`x = 0.5, 1.0`), whereas the true quadratic curve (`deg=2`) tracks those boundary points closely. Meanwhile `Polynomial (deg=6)` gives the classic overfitting signature: lowest Train RMSE (`1.0839`) but much worse CV RMSE (`2.9220 ± 2.29`).
2. **Feature scaling inside pipelines prevents leakage & aids margin/distance models:** Wrapping `StandardScaler` inside each `Pipeline` ensures every CV fold computes mean/variance strictly on training folds only. Without scaling, `proline` (values in the hundreds/thousands) would dominate `flavanoids`/`malic_acid` (values `< 5`) for KNN and RBF SVM.
3. **Strong baseline vs. non-linear boundary on `load_wine`:** `SVM (RBF)` achieved the best mean CV score and lowest variance across folds (`0.9865 ± 0.0167`), edging out `Logistic Regression` (`0.9796 ± 0.0273`) and `KNN` (`0.9512 ± 0.0365`). On the 36 held-out wines, it made only **1 error** (one `class_2` example predicted as `class_1`).

---

## Walkthrough Reproduction Summary

From [`walkthrough_reproduction/walkthrough_output.txt`](walkthrough_reproduction/walkthrough_output.txt):
- **`load_diabetes` (BMI feature, `353` dev / `89` test):** `DummyRegressor` CV RMSE `77.98 ± 7.18` → `LinearRegression` CV RMSE `62.62 ± 2.65` → held-out test RMSE `63.73`.
- **`load_iris` (`120` dev / `30` test, stratified):** `LogisticRegression` CV Acc `0.9583 ± 0.0264`, `KNN (k=5)` CV Acc `0.9583 ± 0.0264`, selected `LogisticRegression` held-out test Acc `0.9333`.

---

## Limitations & Deployment Disclaimer

- **No claim of real-world deployment performance:** High scores on `load_wine` (`97.2%`) and the synthetic 20-row regression curve reflect clean, low-noise teaching benchmarks only. They do **not** imply similar accuracy, reliability, or fairness on unrelated real-world datasets or production deployments.
- **Small sample size:** Only `16` dev / `4` test rows in the regression track creates high variance in CV rankings and test RMSE (as seen with `deg=3` vs `deg=2`).
- **Fixed hyperparameters:** Models use default/simple settings (`k=5`, `C=1.0`, `gamma="scale"`) without nested hyperparameter tuning.
- **No domain calibration / drift monitoring:** Class probabilities from `SVC(probability=True)` use internal Platt scaling on a small training set and are not externally calibrated.

---

## Testing Evidence

All **10 unit, boundary, and regression tests** passed (`Ran 10 tests in 1.379s — OK`; full output in [`independent_task/test_results.txt`](independent_task/test_results.txt)):
- Verified `StandardScaler` lives inside every classification `Pipeline`.
- Verified regression outputs are continuous floats, classification outputs are discrete class categories, and results are reproducible with fixed seed `42`.
- Verified polynomial models outperform dummy/linear baselines while `deg=6` overfits relative to `deg=3`.
- Verified boundary cases: empty/mismatched/`NaN` inputs raise `ValueError`, single-sample synthetic generation raises `ValueError`, zero/negative feature values predict finitely, duplicate rows run without crashing, and single-row prediction returns valid probabilities summing to `1.0`.
