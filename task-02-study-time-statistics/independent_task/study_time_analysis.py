"""Independent Task — Mathematics & Statistics for ML: Study-time Statistics.

Computes descriptive statistics (mean, median, population & sample variance and
standard deviation), dot products, covariance, Pearson correlation (with clean
zero-standard-deviation handling), outlier sensitivity analysis, constant-vector
edge-case testing, and batch gradient descent comparisons at learning rates
0.01 and 0.1 (both standardized and unscaled features).

All datasets are self-created synthetic 8-observation samples with no external
or confidential data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Self-created synthetic 8-day dataset (distinct from the walkthrough reference inputs)
DAYS = [1, 2, 3, 4, 5, 6, 7, 8]
STUDY_HOURS = [1.2, 1.8, 2.1, 2.6, 3.2, 3.8, 4.3, 5.0]
QUIZ_MARKS = [44.0, 51.0, 54.0, 63.0, 70.0, 76.0, 80.0, 89.0]

# Outlier test: replace 5.0 with 25.0 (extreme study-hour entry)
OUTLIER_STUDY_HOURS = [1.2, 1.8, 2.1, 2.6, 3.2, 3.8, 4.3, 25.0]

# Constant vector test: zero variance / zero standard deviation
CONSTANT_VECTOR = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]

# Small 3D vectors for dot product demonstration
SMALL_VEC_A = [2.0, 3.0, -1.0]
SMALL_VEC_B = [4.0, -2.0, 5.0]


@dataclass
class DescriptiveStats:
    """Summary statistics with explicit population (ddof=0) and sample (ddof=1) values."""

    n: int
    total: float
    mean: float
    median: float
    pop_variance: float
    sample_variance: float | None
    pop_std: float
    sample_std: float | None
    minimum: float
    maximum: float


@dataclass
class PairedStats:
    """Dot product, covariance, and Pearson correlation for two equal-length vectors."""

    n: int
    dot_product: float
    pop_covariance: float
    sample_covariance: float | None
    pearson_r: float | None
    note: str | None = None


@dataclass
class GDResult:
    """Outcome of a single batch gradient descent run."""

    learning_rate: float
    feature_mode: str
    iterations_requested: int
    iterations_run: int
    weight: float
    bias: float
    initial_loss: float
    final_loss: float
    losses: list[float]
    diverged: bool
    status_message: str


def _as_1d_float_array(values: Sequence[float], name: str = "values") -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D sequence.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numeric values.")
    return arr


def compute_descriptive_stats(values: Sequence[float]) -> DescriptiveStats:
    """Compute mean, median, and both population (ddof=0) and sample (ddof=1) spread."""
    arr = _as_1d_float_array(values, "values")
    n = int(arr.size)
    total = float(np.sum(arr))
    mean = total / n
    median = float(np.median(arr))

    # Population variance divides by N; sample variance divides by N - 1 (Bessel's correction)
    sq_devs = (arr - mean) ** 2
    pop_var = float(np.sum(sq_devs) / n)
    pop_std = float(np.sqrt(pop_var))

    if n > 1:
        sample_var: float | None = float(np.sum(sq_devs) / (n - 1))
        sample_std: float | None = float(np.sqrt(sample_var))
    else:
        sample_var = None
        sample_std = None

    return DescriptiveStats(
        n=n,
        total=total,
        mean=mean,
        median=median,
        pop_variance=pop_var,
        sample_variance=sample_var,
        pop_std=pop_std,
        sample_std=sample_std,
        minimum=float(np.min(arr)),
        maximum=float(np.max(arr)),
    )


def compute_dot_product(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute dot product sum(a_i * b_i) for two equal-length 1D vectors."""
    a = _as_1d_float_array(vec_a, "vec_a")
    b = _as_1d_float_array(vec_b, "vec_b")
    if a.size != b.size:
        raise ValueError(f"Vectors must have the same length (got {a.size} and {b.size}).")
    return float(np.sum(a * b))


def compute_paired_stats(x_values: Sequence[float], y_values: Sequence[float]) -> PairedStats:
    """Compute dot product, covariance (ddof=0, ddof=1), and Pearson correlation.

    Safely handles constant vectors (zero standard deviation) by returning
    ``pearson_r = None`` instead of dividing by zero or emitting NaN warnings.
    """
    x = _as_1d_float_array(x_values, "x_values")
    y = _as_1d_float_array(y_values, "y_values")
    if x.size != y.size:
        raise ValueError(f"Paired lists must have the same length (got {x.size} and {y.size}).")

    n = int(x.size)
    dot = compute_dot_product(x, y)
    mean_x = float(np.mean(x))
    mean_y = float(np.mean(y))
    dx = x - mean_x
    dy = y - mean_y

    pop_cov = float(np.sum(dx * dy) / n)
    sample_cov: float | None = float(np.sum(dx * dy) / (n - 1)) if n > 1 else None

    std_x = float(np.sqrt(np.sum(dx ** 2) / n))
    std_y = float(np.sqrt(np.sum(dy ** 2) / n))

    if std_x == 0.0 or std_y == 0.0:
        zero_side = (
            "both vectors"
            if std_x == 0.0 and std_y == 0.0
            else ("x" if std_x == 0.0 else "y")
        )
        return PairedStats(
            n=n,
            dot_product=dot,
            pop_covariance=pop_cov,
            sample_covariance=sample_cov,
            pearson_r=None,
            note=(
                f"Correlation undefined: zero standard deviation detected in {zero_side} "
                "(constant vector). Division by zero safely prevented."
            ),
        )

    pearson_r = pop_cov / (std_x * std_y)
    # Clamp tiny floating-point rounding drift outside [-1, 1]
    pearson_r = float(np.clip(pearson_r, -1.0, 1.0))

    return PairedStats(
        n=n,
        dot_product=dot,
        pop_covariance=pop_cov,
        sample_covariance=sample_cov,
        pearson_r=pearson_r,
    )


def run_gradient_descent(
    x_values: Sequence[float],
    y_values: Sequence[float],
    learning_rate: float,
    iterations: int = 120,
    standardize_x: bool = True,
    divergence_cap: float = 1e10,
) -> GDResult:
    """Minimize MSE loss L(w, b) = (1/n) * sum((w*x_i + b - y_i)^2) via batch GD.

    Detects numerical divergence cleanly instead of overflowing to inf/NaN.
    """
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if iterations <= 0:
        raise ValueError("iterations must be a positive integer.")

    x_raw = _as_1d_float_array(x_values, "x_values")
    y = _as_1d_float_array(y_values, "y_values")
    if x_raw.size != y.size:
        raise ValueError("x_values and y_values must have equal length.")

    if standardize_x:
        std_x = float(np.std(x_raw, ddof=0))
        if std_x == 0.0:
            raise ValueError("Cannot standardize a constant x vector (std = 0).")
        x = (x_raw - float(np.mean(x_raw))) / std_x
        mode = "standardized"
    else:
        x = x_raw.copy()
        mode = "unscaled"

    n = float(x.size)
    w = 0.0
    b = 0.0
    losses: list[float] = []
    diverged = False
    status_message = "Converged/completed requested iterations."

    for step in range(1, iterations + 1):
        y_hat = w * x + b
        error = y_hat - y
        loss = float(np.mean(error ** 2))

        if not np.isfinite(loss) or loss > divergence_cap:
            diverged = True
            losses.append(float(min(loss, divergence_cap)) if np.isfinite(loss) else divergence_cap)
            status_message = (
                f"Diverged at iteration {step}: loss exceeded stability cap "
                f"({divergence_cap:.0e}) because lr={learning_rate} is too large "
                f"for {mode} feature scale."
            )
            break

        losses.append(loss)
        dw = (2.0 / n) * float(np.dot(error, x))
        db = (2.0 / n) * float(np.sum(error))
        w -= learning_rate * dw
        b -= learning_rate * db

    return GDResult(
        learning_rate=learning_rate,
        feature_mode=mode,
        iterations_requested=iterations,
        iterations_run=len(losses),
        weight=w,
        bias=b,
        initial_loss=losses[0],
        final_loss=losses[-1],
        losses=losses,
        diverged=diverged,
        status_message=status_message,
    )


def format_calculation_steps(
    x_values: Sequence[float],
    y_values: Sequence[float],
    x_stats: DescriptiveStats,
    y_stats: DescriptiveStats,
    paired: PairedStats,
) -> list[str]:
    """Generate a row-by-row table of deviations, squared deviations, and cross-products."""
    header = (
        f"{'Day':>3} | {'x (hrs)':>7} | {'y (marks)':>9} | {'x - mx':>8} | "
        f"{'(x-mx)^2':>9} | {'y - my':>8} | {'(x-mx)(y-my)':>12} | {'x*y':>7}"
    )
    sep = "-" * len(header)
    rows = [header, sep]
    for i, (xv, yv) in enumerate(zip(x_values, y_values), start=1):
        dx = xv - x_stats.mean
        dy = yv - y_stats.mean
        rows.append(
            f"{i:>3} | {xv:>7.2f} | {yv:>9.2f} | {dx:>8.3f} | "
            f"{dx**2:>9.4f} | {dy:>8.3f} | {dx*dy:>12.4f} | {xv*yv:>7.2f}"
        )
    rows.append(sep)
    rows.append(
        f"Sum x = {x_stats.total:.2f}, Mean mx = {x_stats.mean:.4f}, "
        f"Sum (x-mx)^2 = {x_stats.pop_variance * x_stats.n:.4f}"
    )
    rows.append(
        f"Sum y = {y_stats.total:.2f}, Mean my = {y_stats.mean:.4f}, "
        f"Sum (y-my)^2 = {y_stats.pop_variance * y_stats.n:.4f}"
    )
    rows.append(
        f"Sum (x-mx)(y-my) = {paired.pop_covariance * paired.n:.4f}, "
        f"Dot product sum(x*y) = {paired.dot_product:.2f}"
    )
    return rows


def plot_gd_loss_comparison(
    gd_std_001: GDResult,
    gd_std_010: GDResult,
    gd_raw_001: GDResult,
    gd_raw_010: GDResult,
    output_path: Path,
) -> Path:
    """Save a 2-panel loss-vs-iteration chart comparing lr=0.01 and lr=0.1."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=150)

    # Panel A: Standardized features (both converge cleanly)
    ax1.plot(
        range(1, len(gd_std_001.losses) + 1),
        gd_std_001.losses,
        label=f"lr = 0.01 (final: {gd_std_001.final_loss:.2f})",
        color="#1f77b4",
        linewidth=2.2,
    )
    ax1.plot(
        range(1, len(gd_std_010.losses) + 1),
        gd_std_010.losses,
        label=f"lr = 0.10 (final: {gd_std_010.final_loss:.2f})",
        color="#2ca02c",
        linewidth=2.2,
        linestyle="--",
    )
    ax1.set_title("A. Standardized Features (Both Converge)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Iteration", fontweight="bold")
    ax1.set_ylabel("MSE Loss", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, fontsize=9)

    # Panel B: Unscaled features (lr=0.1 diverges — log scale for visibility)
    ax2.plot(
        range(1, len(gd_raw_001.losses) + 1),
        gd_raw_001.losses,
        label=f"lr = 0.01 (converging, final: {gd_raw_001.final_loss:.2f})",
        color="#1f77b4",
        linewidth=2.2,
    )
    ax2.plot(
        range(1, len(gd_raw_010.losses) + 1),
        gd_raw_010.losses,
        label=f"lr = 0.10 (diverged @ iter {gd_raw_010.iterations_run})",
        color="#d62728",
        linewidth=2.2,
        linestyle=":",
        marker="o",
        markersize=3.5,
    )
    ax2.set_yscale("log")
    ax2.set_title("B. Unscaled Features (lr=0.1 Diverges)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Iteration", fontweight="bold")
    ax2.set_ylabel("MSE Loss (log scale)", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5, which="both")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, fontsize=9)

    fig.suptitle(
        "Gradient Descent Loss vs Iteration: Learning Rate 0.01 vs 0.10",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_study_time_and_outlier(
    study_hours: Sequence[float],
    quiz_marks: Sequence[float],
    outlier_hours: Sequence[float],
    base_stats: DescriptiveStats,
    outlier_stats: DescriptiveStats,
    base_r: float,
    outlier_r: float,
    output_path: Path,
) -> Path:
    """Save a 2-panel visualization of the paired data and outlier sensitivity."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(study_hours, dtype=float)
    y = np.asarray(quiz_marks, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(float(np.min(x)) - 0.2, float(np.max(x)) + 0.2, 100)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=150)

    # Panel A: Scatter + OLS line
    ax1.scatter(x, y, color="#1f77b4", s=70, edgecolor="#1a1a1a", zorder=4, label="Daily observations (n=8)")
    ax1.plot(
        x_line,
        slope * x_line + intercept,
        color="#ff7f0e",
        linewidth=2.2,
        label=f"Linear fit: y = {slope:.2f}x + {intercept:.2f} (r = {base_r:.3f})",
        zorder=3,
    )
    ax1.set_title("A. Study Hours vs Quiz Marks (Baseline)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Daily Study Hours", fontweight="bold")
    ax1.set_ylabel("Quiz Marks", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, fontsize=8.8)

    # Panel B: Outlier impact bar comparison (5.0 -> 25.0)
    metrics = ["Mean\n(hours)", "Median\n(hours)", "Sample Std Dev\n(hours)", "Sample Variance\n(hours^2)"]
    base_vals = [
        base_stats.mean,
        base_stats.median,
        base_stats.sample_std or 0.0,
        base_stats.sample_variance or 0.0,
    ]
    out_vals = [
        outlier_stats.mean,
        outlier_stats.median,
        outlier_stats.sample_std or 0.0,
        outlier_stats.sample_variance or 0.0,
    ]
    idx = np.arange(len(metrics))
    width = 0.36
    b1 = ax2.bar(idx - width / 2, base_vals, width, label="Baseline (max=5.0)", color="#2ca02c", edgecolor="#222222", linewidth=0.6)
    b2 = ax2.bar(idx + width / 2, out_vals, width, label="Outlier (5.0 -> 25.0)", color="#d62728", edgecolor="#222222", linewidth=0.6)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.2,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    ax2.set_xticks(idx)
    ax2.set_xticklabels(metrics, fontsize=9)
    ax2.set_ylim(0, max(out_vals) * 1.18)
    ax2.set_title(
        f"B. Outlier Impact (r drops {base_r:.3f} -> {outlier_r:.3f})",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax2.set_ylabel("Value", fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, fontsize=8.8)

    fig.suptitle(
        "Study-time Exploratory Analysis & Outlier Sensitivity (Synthetic Data)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_analysis(output_dir: Path | str | None = None) -> dict[str, object]:
    """Execute all calculations, edge-case tests, plots, and save text summary."""
    out_dir = Path(output_dir) if output_dir else Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Baseline descriptive & paired statistics
    study_stats = compute_descriptive_stats(STUDY_HOURS)
    marks_stats = compute_descriptive_stats(QUIZ_MARKS)
    paired_base = compute_paired_stats(STUDY_HOURS, QUIZ_MARKS)
    small_dot = compute_dot_product(SMALL_VEC_A, SMALL_VEC_B)

    # 2. Outlier test (5.0 -> 25.0)
    outlier_stats = compute_descriptive_stats(OUTLIER_STUDY_HOURS)
    paired_outlier = compute_paired_stats(OUTLIER_STUDY_HOURS, QUIZ_MARKS)

    # 3. Constant vector test ([5, 5, 5, 5, 5, 5, 5, 5])
    const_stats = compute_descriptive_stats(CONSTANT_VECTOR)
    paired_const = compute_paired_stats(CONSTANT_VECTOR, QUIZ_MARKS)

    # 4. Gradient descent comparisons (lr = 0.01 vs lr = 0.1)
    gd_std_001 = run_gradient_descent(STUDY_HOURS, QUIZ_MARKS, learning_rate=0.01, iterations=120, standardize_x=True)
    gd_std_010 = run_gradient_descent(STUDY_HOURS, QUIZ_MARKS, learning_rate=0.1, iterations=120, standardize_x=True)
    gd_raw_001 = run_gradient_descent(STUDY_HOURS, QUIZ_MARKS, learning_rate=0.01, iterations=120, standardize_x=False)
    gd_raw_010 = run_gradient_descent(STUDY_HOURS, QUIZ_MARKS, learning_rate=0.1, iterations=120, standardize_x=False)

    # Also compute exact OLS solution in standardized space for comparison
    x_std = (np.asarray(STUDY_HOURS) - study_stats.mean) / study_stats.pop_std
    ols_w, ols_b = np.polyfit(x_std, np.asarray(QUIZ_MARKS), 1)
    ols_mse = float(np.mean((ols_w * x_std + ols_b - np.asarray(QUIZ_MARKS)) ** 2))

    # 5. Generate plots
    gd_chart = plot_gd_loss_comparison(
        gd_std_001, gd_std_010, gd_raw_001, gd_raw_010, out_dir / "gd_loss_comparison.png"
    )
    analysis_chart = plot_study_time_and_outlier(
        STUDY_HOURS,
        QUIZ_MARKS,
        OUTLIER_STUDY_HOURS,
        study_stats,
        outlier_stats,
        paired_base.pearson_r or 0.0,
        paired_outlier.pearson_r or 0.0,
        out_dir / "study_time_analysis.png",
    )

    # 6. Build readable report
    lines = [
        "=" * 78,
        "TASK 02 · STUDY-TIME STATISTICS & GRADIENT DESCENT REPORT",
        "=" * 78,
        "Data Provenance: Self-created synthetic sample of 8 daily observations.",
        f"study_hours : {STUDY_HOURS}",
        f"quiz_marks  : {QUIZ_MARKS}",
        "",
        "1. STEP-BY-STEP CALCULATION TABLE (BASELINE)",
        *format_calculation_steps(STUDY_HOURS, QUIZ_MARKS, study_stats, marks_stats, paired_base),
        "",
        "2. DESCRIPTIVE STATISTICS (POPULATION ddof=0 vs SAMPLE ddof=1)",
        f"Study Hours (n={study_stats.n}):",
        f"  Mean                         : {study_stats.mean:.4f}",
        f"  Median                       : {study_stats.median:.4f}",
        f"  Population variance (ddof=0) : {study_stats.pop_variance:.4f}  [sum((x-mx)^2) / N]",
        f"  Sample variance (ddof=1)     : {study_stats.sample_variance:.4f}  [sum((x-mx)^2) / (N-1)]",
        f"  Population std dev (ddof=0)  : {study_stats.pop_std:.4f}",
        f"  Sample std dev (ddof=1)      : {study_stats.sample_std:.4f}",
        f"Quiz Marks (n={marks_stats.n}):",
        f"  Mean                         : {marks_stats.mean:.4f}",
        f"  Median                       : {marks_stats.median:.4f}",
        f"  Population variance (ddof=0) : {marks_stats.pop_variance:.4f}",
        f"  Sample variance (ddof=1)     : {marks_stats.sample_variance:.4f}",
        f"  Population std dev (ddof=0)  : {marks_stats.pop_std:.4f}",
        f"  Sample std dev (ddof=1)      : {marks_stats.sample_std:.4f}",
        "",
        "3. DOT PRODUCTS, COVARIANCE & PEARSON CORRELATION",
        f"  Small vectors a = {SMALL_VEC_A}, b = {SMALL_VEC_B}",
        f"  dot(a, b) = (2)(4) + (3)(-2) + (-1)(5) = {small_dot:.2f}",
        f"  dot(study_hours, quiz_marks)           = {paired_base.dot_product:.2f}",
        f"  Population covariance (ddof=0)         = {paired_base.pop_covariance:.4f}",
        f"  Sample covariance (ddof=1)             = {paired_base.sample_covariance:.4f}",
        f"  Pearson correlation (r)                = {paired_base.pearson_r:.4f}",
        "  Note: Correlation measures linear association only; it does NOT prove",
        "        that more study hours cause higher quiz marks.",
        "",
        "4. OUTLIER SENSITIVITY TEST (5.0 -> 25.0 HOURS)",
        f"  outlier_study_hours : {OUTLIER_STUDY_HOURS}",
        f"  Mean                : {study_stats.mean:.4f} -> {outlier_stats.mean:.4f} ({(outlier_stats.mean - study_stats.mean):+.4f})",
        f"  Median              : {study_stats.median:.4f} -> {outlier_stats.median:.4f} ({(outlier_stats.median - study_stats.median):+.4f})  [UNCHANGED]",
        f"  Population variance : {study_stats.pop_variance:.4f} -> {outlier_stats.pop_variance:.4f} ({outlier_stats.pop_variance / study_stats.pop_variance:.2f}x)",
        f"  Sample variance     : {study_stats.sample_variance:.4f} -> {outlier_stats.sample_variance:.4f} ({outlier_stats.sample_variance / study_stats.sample_variance:.2f}x)",
        f"  Sample std dev      : {study_stats.sample_std:.4f} -> {outlier_stats.sample_std:.4f}",
        f"  Sample covariance   : {paired_base.sample_covariance:.4f} -> {paired_outlier.sample_covariance:.4f}",
        f"  Pearson r           : {paired_base.pearson_r:.4f} -> {paired_outlier.pearson_r:.4f}",
        "",
        "5. CONSTANT VECTOR TEST ([5, 5, 5, 5, 5, 5, 5, 5])",
        f"  Mean                : {const_stats.mean:.4f}",
        f"  Median              : {const_stats.median:.4f}",
        f"  Population variance : {const_stats.pop_variance:.4f}",
        f"  Sample variance     : {const_stats.sample_variance:.4f}",
        f"  Population std dev  : {const_stats.pop_std:.4f}",
        f"  Sample std dev      : {const_stats.sample_std:.4f}",
        f"  Sample covariance   : {paired_const.sample_covariance:.4f}",
        f"  Pearson r           : {paired_const.pearson_r}",
        f"  Guard message       : {paired_const.note}",
        "",
        "6. GRADIENT DESCENT COMPARISON (lr = 0.01 vs lr = 0.10, 120 iterations)",
        f"  Exact OLS baseline (standardized x): w*={ols_w:.4f}, b*={ols_b:.4f}, MSE*={ols_mse:.4f}",
        "",
        "  [A] Standardized study_hours (mean=0, std=1):",
        f"    lr=0.01 | iters={gd_std_001.iterations_run:>3} | w={gd_std_001.weight:>7.4f} | b={gd_std_001.bias:>7.4f} | initial_MSE={gd_std_001.initial_loss:>8.2f} | final_MSE={gd_std_001.final_loss:>8.4f}",
        f"    lr=0.10 | iters={gd_std_010.iterations_run:>3} | w={gd_std_010.weight:>7.4f} | b={gd_std_010.bias:>7.4f} | initial_MSE={gd_std_010.initial_loss:>8.2f} | final_MSE={gd_std_010.final_loss:>8.4f}",
        f"    Check at iter 20: loss(lr=0.01)={gd_std_001.losses[19]:.2f} vs loss(lr=0.10)={gd_std_010.losses[19]:.4f}",
        "",
        "  [B] Unscaled study_hours (raw scale):",
        f"    lr=0.01 | iters={gd_raw_001.iterations_run:>3} | w={gd_raw_001.weight:>7.4f} | b={gd_raw_001.bias:>7.4f} | initial_MSE={gd_raw_001.initial_loss:>8.2f} | final_MSE={gd_raw_001.final_loss:>8.4f}",
        f"    lr=0.10 | iters={gd_raw_010.iterations_run:>3} | diverged={gd_raw_010.diverged} | {gd_raw_010.status_message}",
        "=" * 78,
        f"Saved charts: {gd_chart.name}, {analysis_chart.name}",
    ]

    report_text = "\n".join(lines)
    (out_dir / "output_summary.txt").write_text(report_text + "\n", encoding="utf-8")
    print(report_text)

    return {
        "study_stats": study_stats,
        "marks_stats": marks_stats,
        "paired_base": paired_base,
        "small_dot": small_dot,
        "outlier_stats": outlier_stats,
        "paired_outlier": paired_outlier,
        "const_stats": const_stats,
        "paired_const": paired_const,
        "gd_std_001": gd_std_001,
        "gd_std_010": gd_std_010,
        "gd_raw_001": gd_raw_001,
        "gd_raw_010": gd_raw_010,
        "ols_mse": ols_mse,
    }


if __name__ == "__main__":
    run_analysis()
