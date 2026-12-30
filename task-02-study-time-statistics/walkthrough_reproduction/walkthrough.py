"""Walkthrough Reproduction — Study-time Statistics Reference Example.

Reproduces the core statistical, vector, and gradient-descent workflow using
the concrete reference inputs provided in the task clarifications:
    study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    quiz_marks  = [42, 48, 55, 62, 68, 74, 81, 88]

Note: The original Sheet 3 walkthrough file was not present in the workspace,
so this script transparently reproduces the supplied reference inputs and
standard NumPy/Matplotlib steps.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REFERENCE_STUDY_HOURS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
REFERENCE_QUIZ_MARKS = [42.0, 48.0, 55.0, 62.0, 68.0, 74.0, 81.0, 88.0]
REF_VEC_A = [1.0, 2.0, 3.0]
REF_VEC_B = [4.0, 5.0, 6.0]


def run_gradient_descent_linear(
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float,
    iterations: int = 80,
) -> tuple[float, float, list[float]]:
    """Run batch gradient descent minimizing MSE for y_hat = w*x + b."""
    n = float(x.size)
    w, b = 0.0, 0.0
    losses: list[float] = []

    for _ in range(iterations):
        y_hat = w * x + b
        error = y_hat - y
        loss = float(np.mean(error ** 2))
        losses.append(loss)
        if not np.isfinite(loss) or loss > 1e12:
            break
        dw = (2.0 / n) * float(np.dot(error, x))
        db = (2.0 / n) * float(np.sum(error))
        w -= learning_rate * dw
        b -= learning_rate * db

    return w, b, losses


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    x = np.array(REFERENCE_STUDY_HOURS, dtype=float)
    y = np.array(REFERENCE_QUIZ_MARKS, dtype=float)
    x_std = (x - np.mean(x)) / np.std(x, ddof=0)

    mean_x = float(np.mean(x))
    median_x = float(np.median(x))
    pop_var_x = float(np.var(x, ddof=0))
    sample_var_x = float(np.var(x, ddof=1))
    pop_std_x = float(np.std(x, ddof=0))
    sample_std_x = float(np.std(x, ddof=1))

    dot_small = float(np.dot(REF_VEC_A, REF_VEC_B))
    dot_paired = float(np.dot(x, y))
    sample_cov = float(np.cov(x, y, ddof=1)[0, 1])
    corr = float(np.corrcoef(x, y)[0, 1])

    w_001, b_001, losses_001 = run_gradient_descent_linear(x_std, y, 0.01, iterations=100)
    w_010, b_010, losses_010 = run_gradient_descent_linear(x_std, y, 0.1, iterations=100)

    lines = [
        "=" * 64,
        "WALKTHROUGH REPRODUCTION (REFERENCE INPUTS)",
        "=" * 64,
        f"study_hours : {REFERENCE_STUDY_HOURS}",
        f"quiz_marks  : {REFERENCE_QUIZ_MARKS}",
        "",
        "Study-hour Summary Statistics:",
        f"  Mean                      : {mean_x:.4f}",
        f"  Median                    : {median_x:.4f}",
        f"  Population variance (ddof=0): {pop_var_x:.4f}",
        f"  Sample variance (ddof=1)    : {sample_var_x:.4f}",
        f"  Population std dev (ddof=0) : {pop_std_x:.4f}",
        f"  Sample std dev (ddof=1)     : {sample_std_x:.4f}",
        "",
        "Vector & Paired Metrics:",
        f"  dot([1, 2, 3], [4, 5, 6])   : {dot_small:.2f}",
        f"  dot(study_hours, quiz_marks): {dot_paired:.2f}",
        f"  Sample covariance (ddof=1)  : {sample_cov:.4f}",
        f"  Pearson correlation (r)     : {corr:.4f}",
        "",
        "Gradient Descent on Standardized study_hours (100 iterations):",
        f"  lr=0.01 -> w={w_001:.4f}, b={b_001:.4f}, initial_loss={losses_001[0]:.2f}, final_loss={losses_001[-1]:.4f}",
        f"  lr=0.10 -> w={w_010:.4f}, b={b_010:.4f}, initial_loss={losses_010[0]:.2f}, final_loss={losses_010[-1]:.4f}",
        "=" * 64,
    ]
    report = "\n".join(lines)
    (out_dir / "walkthrough_output.txt").write_text(report + "\n", encoding="utf-8")
    print(report)

    # Save loss plot
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    ax.plot(range(1, len(losses_001) + 1), losses_001, label="lr = 0.01", linewidth=2.2)
    ax.plot(range(1, len(losses_010) + 1), losses_010, label="lr = 0.10", linewidth=2.2, linestyle="--")
    ax.set_title("Walkthrough Reproduction: GD Loss vs Iteration (Standardized Features)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Iteration", fontweight="bold")
    ax.set_ylabel("Mean Squared Error (MSE)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "walkthrough_gd_loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
