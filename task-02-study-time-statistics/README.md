# Task 02 · Mathematics & Statistics for Machine Learning — Study-time Statistics

Practical assignment covering descriptive statistics (mean, median, population & sample variance/standard deviation), vector dot products, covariance, Pearson correlation, outlier sensitivity, constant-vector edge-case handling, and batch gradient descent learning-rate comparison (`0.01` vs `0.10`) using **Python, NumPy, and Matplotlib**.

---

## Data Provenance & Transparency Note

- **Independent Task Data:** Self-created synthetic sample of **8 daily paired observations** (`study_hours` and `quiz_marks`), plus a 3D toy vector pair (`[2, 3, -1]` and `[4, -2, 5]`), an outlier variant (`5.0 → 25.0`), and a constant-vector edge case (`[5] * 8`). No external, personal, or confidential data is used.
- **Walkthrough Reproduction Folder:** The original Sheet 3 walkthrough document was not included in the workspace, so [`walkthrough_reproduction/`](walkthrough_reproduction/) reproduces the workflow using the concrete reference inputs supplied in the prompt (`study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`, `quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]`).

---

## Folder Structure

| Path | Description |
| --- | --- |
| [`requirements.txt`](requirements.txt) | Dependencies (`numpy>=2.0`, `matplotlib>=3.8`) |
| [`walkthrough_reproduction/walkthrough.py`](walkthrough_reproduction/walkthrough.py) | Reference walkthrough reproduction script |
| [`walkthrough_reproduction/walkthrough_output.txt`](walkthrough_reproduction/walkthrough_output.txt) | Captured console output for the reference inputs |
| [`walkthrough_reproduction/walkthrough_gd_loss.png`](walkthrough_reproduction/walkthrough_gd_loss.png) | Loss vs iteration chart for the reference inputs |
| [`independent_task/study_time_analysis.py`](independent_task/study_time_analysis.py) | Main independent implementation with step-by-step calculations, edge-case tests, gradient descent comparison, and plots |
| [`independent_task/output_summary.txt`](independent_task/output_summary.txt) | Complete printed calculation tables and results |
| [`independent_task/gd_loss_comparison.png`](independent_task/gd_loss_comparison.png) | Loss vs iteration plot comparing `lr = 0.01` vs `lr = 0.10` (standardized and unscaled) |
| [`independent_task/study_time_analysis.png`](independent_task/study_time_analysis.png) | Scatter plot with linear fit and outlier sensitivity bar chart |
| [`independent_task/test_study_time_stats.py`](independent_task/test_study_time_stats.py) | Unit tests verifying formulas against NumPy and checking edge/error cases |
| [`independent_task/test_results.txt`](independent_task/test_results.txt) | Captured test runner output (`10 / 10` passed) |

---

## Execution Instructions

### Prerequisites
- Python 3.10+ (tested on Python 3.13.2)
- Dependencies in `requirements.txt` (`numpy>=2.0`, `matplotlib>=3.8`)

```bash
cd task-02-study-time-statistics
pip install -r requirements.txt

# 1. Run walkthrough reproduction
python walkthrough_reproduction/walkthrough.py

# 2. Run independent task (prints tables, saves output_summary.txt & charts)
python independent_task/study_time_analysis.py

# 3. Run automated unit tests
python -m unittest discover -s independent_task -p "test_*.py" -v
```

---

## Variance Convention & Statistical Disclaimer

- **Population variance (`ddof=0`):** $\sigma^2 = \frac{1}{N}\sum_{i=1}^{N}(x_i - \mu)^2$ (and $\sigma = \sqrt{\sigma^2}$) treats the 8 observations as the entire population.
- **Sample variance (`ddof=1`, Bessel's correction):** $s^2 = \frac{1}{N-1}\sum_{i=1}^{N}(x_i - \bar{x})^2$ (and $s = \sqrt{s^2}$) gives an unbiased estimate of population variance from a sample. Both conventions are explicitly reported everywhere.
- **Covariance convention:** Reported for both `ddof=0` and `ddof=1`. Pearson correlation $r$ is invariant to `ddof` because the denominator scales cancel out.
- **No causal claim:** Pearson correlation $r = 0.9967$ measures **linear association only** within this small synthetic sample. It does **not** prove that studying more hours causes higher quiz marks; confounding factors (prior knowledge, sleep, topic difficulty, quiz design) and sample size ($n = 8$) prevent causal inference.

---

## Step-by-Step Calculations (Independent Dataset)

`study_hours (x) = [1.2, 1.8, 2.1, 2.6, 3.2, 3.8, 4.3, 5.0]`  
`quiz_marks (y)  = [44, 51, 54, 63, 70, 76, 80, 89]`

| Day | $x$ (hrs) | $y$ (marks) | $x - \bar{x}$ | $(x - \bar{x})^2$ | $y - \bar{y}$ | $(x - \bar{x})(y - \bar{y})$ | $x \cdot y$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.20 | 44.00 | -1.800 | 3.2400 | -21.875 | 39.3750 | 52.80 |
| 2 | 1.80 | 51.00 | -1.200 | 1.4400 | -14.875 | 17.8500 | 91.80 |
| 3 | 2.10 | 54.00 | -0.900 | 0.8100 | -11.875 | 10.6875 | 113.40 |
| 4 | 2.60 | 63.00 | -0.400 | 0.1600 | -2.875 | 1.1500 | 163.80 |
| 5 | 3.20 | 70.00 | 0.200 | 0.0400 | 4.125 | 0.8250 | 224.00 |
| 6 | 3.80 | 76.00 | 0.800 | 0.6400 | 10.125 | 8.1000 | 288.80 |
| 7 | 4.30 | 80.00 | 1.300 | 1.6900 | 14.125 | 18.3625 | 344.00 |
| 8 | 5.00 | 89.00 | 2.000 | 4.0000 | 23.125 | 46.2500 | 445.00 |
| **Sum** | **24.00** | **527.00** | **0.000** | **12.0200** | **0.000** | **142.6000** | **1723.60** |

### Key Computed Results

| Metric | `study_hours` | `quiz_marks` |
| --- | ---: | ---: |
| Mean | `3.0000` | `65.8750` |
| Median | `2.9000` | `66.5000` |
| Population Variance (`ddof=0`) | `1.5025` | `212.8594` |
| Sample Variance (`ddof=1`) | `1.7171` | `243.2679` |
| Population Std Dev (`ddof=0`) | `1.2258` | `14.5897` |
| Sample Std Dev (`ddof=1`) | `1.3104` | `15.5970` |

- **Small vector dot product:** `dot([2, 3, -1], [4, -2, 5]) = (2)(4) + (3)(-2) + (-1)(5) = -3.00`
- **Paired dot product:** `dot(study_hours, quiz_marks) = 1723.60`
- **Covariance:** Population (`ddof=0`) = `17.8250`, Sample (`ddof=1`) = `20.3714`
- **Pearson correlation:** `r = 0.9967`

---

## Outlier Sensitivity & Constant Vector Tests

### Outlier Test (`5.0 → 25.0` hours)

| Metric | Baseline (`max=5.0`) | Outlier (`max=25.0`) | Change |
| --- | ---: | ---: | ---: |
| Mean | `3.0000` | `5.5000` | `+2.5000` (`+83.3%`) |
| Median | `2.9000` | `2.9000` | `0.0000` (**unchanged**) |
| Population Variance (`ddof=0`) | `1.5025` | `55.2525` | `36.77×` |
| Sample Variance (`ddof=1`) | `1.7171` | `63.1457` | `36.77×` |
| Sample Std Dev (`ddof=1`) | `1.3104` | `7.9464` | `+6.6360` |
| Sample Covariance (`ddof=1`) | `20.3714` | `86.4429` | `+66.0715` |
| Pearson `r` | `0.9967` | `0.6975` | `-0.2992` |

**Interpretation:** Replacing a single observation (`5.0` → `25.0`) pulls the **mean** upward by `2.5` hours and inflates **variance** by nearly **37×** because squared deviations amplify extreme points quadratically. By contrast, the **median** remains completely unchanged at `2.90` hours, demonstrating why median (and IQR) are robust statistics when outliers are present. Meanwhile, Pearson `r` drops sharply from `0.9967` to `0.6975`, showing how one high-leverage point weakens measured linear fit.

### Constant Vector Test (`[5, 5, 5, 5, 5, 5, 5, 5]`)
- Mean = `5.0000`, Median = `5.0000`, Variance = `0.0000`, Std Dev = `0.0000`, Covariance = `0.0000`.
- Pearson `r` returns `None` cleanly with the message: *"Correlation undefined: zero standard deviation detected in x (constant vector). Division by zero safely prevented."*

---

## Gradient Descent Comparison (`lr = 0.01` vs `lr = 0.10`)

Objective: batch gradient descent minimizing MSE $L(w, b) = \frac{1}{n}\sum_{i=1}^n (w x_i + b - y_i)^2$ starting from $(w, b) = (0, 0)$ for **120 iterations**.

Exact OLS baseline (standardized `x`): $w^* = 14.5419,\; b^* = 65.8750,\; \text{MSE}^* = 1.3914$.

| Feature Scaling | Learning Rate | Iterations Run | Final `w` | Final `b` | Initial MSE | Final MSE | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Standardized | `0.01` | 120 | `13.2544` | `60.0426` | `4552.38` | `38.5373` | Converging slowly |
| Standardized | `0.10` | 120 | `14.5419` | `65.8750` | `4552.38` | **`1.3914`** | Reached OLS optimum |
| Unscaled | `0.01` | 120 | `17.0814` | `12.2473` | `4552.38` | `48.2264` | Converging slowly |
| Unscaled | `0.10` | 32 | — | — | `4552.38` | `> 1e10` | **Diverged (stopped safely)** |

### Loss vs Iteration Plot

![Gradient Descent Loss Comparison](independent_task/gd_loss_comparison.png)

### Study-time Scatter & Outlier Impact Plot

![Study-time Analysis and Outlier Impact](independent_task/study_time_analysis.png)

### Key Observations (Including Numerical Error Analysis)

1. **Learning rate vs. feature scaling (divergence error explained):** On **unscaled** `study_hours`, `lr = 0.10` overshoots the valley and **diverges by iteration 32** (caught by the `1e10` stability cap before overflowing to `inf`/`NaN`), because the step size exceeds the curvature stability limit ($2 / \lambda_{\max}$ of the Hessian). Standardizing `x` (mean `0`, std `1`) immediately makes `lr = 0.10` stable and drives MSE from `4552.38` to the exact optimum **`1.3914`** (already `2.34` by iteration 20 vs `2113.40` for `lr = 0.01`).
2. **Median vs. mean under outliers:** One extreme entry (`5.0 → 25.0`) multiplies variance by `36.77×` and pulls the mean up by `+83.3%`, yet leaves the median untouched (`2.9000`).
3. **Numerical safety on degenerate inputs:** Constant vectors produce zero standard deviation and would silently trigger `RuntimeWarning: invalid value encountered in divide` (`NaN`) in raw formulas; explicit zero checks return `None` cleanly with a descriptive message.

---

## Walkthrough Reproduction Summary

From [`walkthrough_reproduction/walkthrough_output.txt`](walkthrough_reproduction/walkthrough_output.txt):
- Mean `2.8125`, Median `2.7500`, Pop Var `1.5586`, Sample Var `1.7812`, `dot([1,2,3], [4,5,6]) = 32.00`, `r = 0.9950`
- Standardized GD (100 iterations): `lr = 0.01` → `final_loss = 83.1092`; `lr = 0.10` → `final_loss = 2.2475`

![Walkthrough Reproduction GD Loss](walkthrough_reproduction/walkthrough_gd_loss.png)

---

## Automated Testing Evidence

Run `python -m unittest discover -s independent_task -p "test_*.py" -v` (`10 / 10` tests passed in `1.018s`; full output in [`independent_task/test_results.txt`](independent_task/test_results.txt)):
- Verified descriptive statistics, dot product, covariance, and correlation against NumPy (`1e-10` tolerance).
- Verified outlier sensitivity (`median` unchanged, `mean` and `variance` jump sharply, `r` drops).
- Verified standardized `lr = 0.10` beats `lr = 0.01` and unscaled `lr = 0.10` triggers safe divergence detection.
- Verified constant vector zero-std guard, single-element sample variance (`None`), invalid input checks (`empty`, mismatched lengths, `NaN`, negative learning rate), and end-to-end artifact generation.
