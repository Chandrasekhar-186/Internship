"""Task 03 · Supervised Prediction Comparison (Regression & Classification).

Compares multiple supervised models using leakage-free scikit-learn Pipelines
and cross-validation on a development split before evaluating the selected model
on held-out test examples.

Tracks:
  1. Regression — Self-created synthetic numeric dataset (20 rows) modeling
     diminishing returns of weekly practice hours on a continuous skill index.
     Compares DummyRegressor, LinearRegression, Polynomial (deg=2), and
     Polynomial (deg=3) pipelines on the same development split.
  2. Classification — Built-in scikit-learn ``load_wine`` dataset (178 samples,
     13 physicochemical features, 3 cultivar categories). Compares Logistic
     Regression, K-Nearest Neighbors, and RBF SVM with ``StandardScaler`` inside
     every Pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import load_wine
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42


@dataclass
class ModelCVResult:
    """Cross-validation metrics on the development split."""

    name: str
    primary_mean: float
    primary_std: float
    secondary_mean: float
    secondary_std: float
    extra_mean: float | None = None
    extra_std: float | None = None


def create_synthetic_regression_data(
    n_samples: int = 20, seed: int = RANDOM_STATE
) -> tuple[np.ndarray, np.ndarray]:
    """Create a reproducible synthetic numeric dataset (diminishing-returns curve).

    Feature X: weekly_practice_hours (continuous, 0.5 to 10.0)
    Target  y: skill_index (continuous numeric score, 0-100 scale)
    True DGP : y = 18 + 14*x - 0.85*x^2 + Gaussian noise (sigma=1.8)
    """
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2 to form a regression dataset.")
    rng = np.random.default_rng(seed)
    x = np.linspace(0.5, 10.0, n_samples)
    noise = rng.normal(loc=0.0, scale=1.8, size=n_samples)
    y = 18.0 + 14.0 * x - 0.85 * (x ** 2) + noise
    return x.reshape(-1, 1), y


def build_regression_models() -> dict[str, Pipeline | DummyRegressor]:
    """Define baseline, linear, and polynomial regression pipelines."""
    return {
        "Dummy (mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Polynomial (deg=2)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("model", LinearRegression()),
            ]
        ),
        "Polynomial (deg=3)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(degree=3, include_bias=False)),
                ("model", LinearRegression()),
            ]
        ),
        "Polynomial (deg=6)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(degree=6, include_bias=False)),
                ("model", LinearRegression()),
            ]
        ),
    }


def build_classification_models() -> dict[str, Pipeline]:
    """Define Logistic Regression, KNN, and RBF SVM with scaling inside pipelines."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "KNN (k=5)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "SVM (RBF, C=1.0)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVC(kernel="rbf", C=1.0, probability=True, random_state=RANDOM_STATE)),
            ]
        ),
    }


def validate_xy(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate feature matrix and target vector before modeling."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("Feature matrix X must be a non-empty 2D array.")
    if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError("Target vector y must be 1D and match the number of rows in X.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("Feature matrix X must contain only finite numeric values.")
    if np.issubdtype(y_arr.dtype, np.number) and not np.all(np.isfinite(y_arr)):
        raise ValueError("Target vector y must contain only finite values.")
    return X_arr, y_arr


def evaluate_regression_track() -> dict[str, Any]:
    """Run CV comparison on dev split and test the selected regressor on held-out rows."""
    X, y = create_synthetic_regression_data(n_samples=20, seed=RANDOM_STATE)
    X, y = validate_xy(X, y)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    models = build_regression_models()

    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    cv_results: list[ModelCVResult] = []
    fitted_models: dict[str, Any] = {}

    for name, model in models.items():
        scores = cross_validate(model, X_dev, y_dev, cv=cv, scoring=scoring)
        rmse_vals = -scores["test_rmse"]
        mae_vals = -scores["test_mae"]
        r2_vals = scores["test_r2"]
        cv_results.append(
            ModelCVResult(
                name=name,
                primary_mean=float(np.mean(rmse_vals)),
                primary_std=float(np.std(rmse_vals)),
                secondary_mean=float(np.mean(mae_vals)),
                secondary_std=float(np.std(mae_vals)),
                extra_mean=float(np.mean(r2_vals)),
                extra_std=float(np.std(r2_vals)),
            )
        )
        fitted = clone(model).fit(X_dev, y_dev)
        fitted_models[name] = fitted

    # Select lowest CV RMSE model strictly from development cross-validation
    best_result = min(cv_results, key=lambda r: r.primary_mean)
    best_model = fitted_models[best_result.name]
    y_pred_test = best_model.predict(X_test)

    # Also compute training RMSE for overfitting diagnostics
    train_rmse = {
        name: float(np.sqrt(mean_squared_error(y_dev, mdl.predict(X_dev))))
        for name, mdl in fitted_models.items()
    }

    test_metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred_test))),
        "mae": float(mean_absolute_error(y_test, y_pred_test)),
        "r2": float(r2_score(y_test, y_pred_test)),
    }

    held_out_df = pd.DataFrame(
        {
            "practice_hours": X_test.ravel().round(2),
            "actual_skill": y_test.round(2),
            "predicted_skill": y_pred_test.round(2),
            "residual": (y_test - y_pred_test).round(2),
        }
    ).sort_values("practice_hours").reset_index(drop=True)

    return {
        "X_all": X,
        "y_all": y,
        "X_dev": X_dev,
        "X_test": X_test,
        "y_dev": y_dev,
        "y_test": y_test,
        "cv_results": cv_results,
        "train_rmse": train_rmse,
        "fitted_models": fitted_models,
        "selected_name": best_result.name,
        "selected_model": best_model,
        "test_metrics": test_metrics,
        "held_out_table": held_out_df,
    }


def evaluate_classification_track() -> dict[str, Any]:
    """Run stratified CV comparison on load_wine dev split and test selected classifier."""
    wine = load_wine()
    X, y = validate_xy(wine.data, wine.target)
    class_names = list(wine.target_names)
    feature_names = list(wine.feature_names)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_classification_models()

    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
    }

    cv_results: list[ModelCVResult] = []
    fitted_models: dict[str, Pipeline] = {}

    for name, pipeline in models.items():
        scores = cross_validate(pipeline, X_dev, y_dev, cv=cv, scoring=scoring)
        acc_vals = scores["test_accuracy"]
        f1_vals = scores["test_f1_macro"]
        cv_results.append(
            ModelCVResult(
                name=name,
                primary_mean=float(np.mean(acc_vals)),
                primary_std=float(np.std(acc_vals)),
                secondary_mean=float(np.mean(f1_vals)),
                secondary_std=float(np.std(f1_vals)),
            )
        )
        fitted_models[name] = clone(pipeline).fit(X_dev, y_dev)

    # Select best classifier by highest CV macro F1 (tie-break: CV accuracy)
    best_result = max(cv_results, key=lambda r: (r.secondary_mean, r.primary_mean))
    best_model = fitted_models[best_result.name]

    y_pred_test = best_model.predict(X_test)
    y_proba_test = best_model.predict_proba(X_test)

    cm = confusion_matrix(y_test, y_pred_test)
    cls_report = classification_report(
        y_test, y_pred_test, target_names=class_names, digits=4
    )

    sample_rows = []
    for idx in range(min(6, len(y_test))):
        pred_cls = int(y_pred_test[idx])
        actual_cls = int(y_test[idx])
        sample_rows.append(
            {
                "sample_idx": idx,
                "actual_class": class_names[actual_cls],
                "predicted_class": class_names[pred_cls],
                "confidence": round(float(y_proba_test[idx, pred_cls]), 4),
                "correct": pred_cls == actual_cls,
            }
        )
    sample_df = pd.DataFrame(sample_rows)

    return {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "feature_names": feature_names,
        "class_names": class_names,
        "dev_size": int(len(y_dev)),
        "test_size": int(len(y_test)),
        "cv_results": cv_results,
        "selected_name": best_result.name,
        "selected_model": best_model,
        "test_accuracy": float(accuracy_score(y_test, y_pred_test)),
        "test_f1_macro": float(f1_score(y_test, y_pred_test, average="macro")),
        "confusion_matrix": cm,
        "classification_report": cls_report,
        "sample_predictions": sample_df,
    }


def plot_regression_comparison(reg: dict[str, Any], output_path: Path) -> Path:
    """Plot fitted regression curves and CV RMSE comparison."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=150)

    # Panel A: Curves on synthetic data
    x_grid = np.linspace(0.3, 10.2, 200).reshape(-1, 1)
    ax1.scatter(
        reg["X_dev"].ravel(),
        reg["y_dev"],
        color="#1f77b4",
        s=55,
        edgecolor="#222222",
        zorder=5,
        label="Dev split (n=16)",
    )
    ax1.scatter(
        reg["X_test"].ravel(),
        reg["y_test"],
        color="#d62728",
        marker="s",
        s=68,
        edgecolor="#222222",
        zorder=6,
        label="Held-out test (n=4)",
    )

    styles = {
        "Dummy (mean)": ("#7f7f7f", ":", 1.6),
        "Linear Regression": ("#ff7f0e", "--", 2.0),
        "Polynomial (deg=2)": ("#2ca02c", "-", 2.4),
        "Polynomial (deg=3)": ("#9467bd", "-.", 1.7),
        "Polynomial (deg=6)": ("#8c564b", ":", 1.5),
    }
    for name, mdl in reg["fitted_models"].items():
        color, ls, lw = styles.get(name, ("#333333", "-", 1.5))
        ax1.plot(
            x_grid.ravel(),
            mdl.predict(x_grid),
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=name,
            zorder=3,
        )

    ax1.set_ylim(20, 90)
    ax1.set_title("A. Fitted Regression Models (Synthetic Data)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Weekly Practice Hours", fontweight="bold")
    ax1.set_ylabel("Skill Index (Numeric Target)", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8, loc="lower right", frameon=True)

    # Panel B: Train RMSE vs 4-fold CV RMSE
    names = [r.name for r in reg["cv_results"]]
    cv_rmse = [r.primary_mean for r in reg["cv_results"]]
    tr_rmse = [reg["train_rmse"][n] for n in names]
    idx = np.arange(len(names))
    w = 0.36

    b1 = ax2.bar(idx - w / 2, tr_rmse, w, label="Train RMSE", color="#6baed6", edgecolor="#222222", linewidth=0.6)
    b2 = ax2.bar(idx + w / 2, cv_rmse, w, label="4-Fold CV RMSE", color="#2ca02c", edgecolor="#222222", linewidth=0.6)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.35,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )

    ax2.set_xticks(idx)
    ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylim(0, max(cv_rmse) * 1.2)
    ax2.set_title(
        f"B. Train vs CV RMSE (Selected: {reg['selected_name']})",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax2.set_ylabel("RMSE (Lower is Better)", fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8.5, frameon=True)

    fig.suptitle(
        "Regression Comparison: Dummy vs Linear vs Polynomial Pipelines",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_classification_comparison(cls: dict[str, Any], output_path: Path) -> Path:
    """Plot 5-fold CV metrics for wine classifiers and held-out confusion matrix."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=150)

    # Panel A: CV Accuracy & Macro F1
    names = [r.name for r in cls["cv_results"]]
    acc_means = [r.primary_mean for r in cls["cv_results"]]
    acc_stds = [r.primary_std for r in cls["cv_results"]]
    f1_means = [r.secondary_mean for r in cls["cv_results"]]
    f1_stds = [r.secondary_std for r in cls["cv_results"]]

    idx = np.arange(len(names))
    w = 0.34
    b1 = ax1.bar(
        idx - w / 2,
        acc_means,
        w,
        yerr=acc_stds,
        capsize=4,
        label="CV Accuracy",
        color="#1f77b4",
        edgecolor="#222222",
        linewidth=0.6,
    )
    b2 = ax1.bar(
        idx + w / 2,
        f1_means,
        w,
        yerr=f1_stds,
        capsize=4,
        label="CV Macro F1",
        color="#ff7f0e",
        edgecolor="#222222",
        linewidth=0.6,
    )

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h - 0.045,
            f"{h:.3f}",
            ha="center",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="white",
        )

    ax1.set_xticks(idx)
    ax1.set_xticklabels(names, fontsize=9.2)
    ax1.set_ylim(0.80, 1.03)
    ax1.set_title("A. 5-Fold Stratified CV (Scaled Pipelines)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylabel("Score (Higher is Better)", fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.8, loc="lower right", frameon=True)

    # Panel B: Confusion Matrix on held-out test split
    cm = cls["confusion_matrix"]
    class_names = cls["class_names"]
    im = ax2.imshow(cm, cmap="Blues", interpolation="nearest")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    ax2.set_xticks(range(len(class_names)))
    ax2.set_yticks(range(len(class_names)))
    ax2.set_xticklabels(class_names, fontsize=9.5)
    ax2.set_yticklabels(class_names, fontsize=9.5)
    ax2.set_xlabel("Predicted Category", fontweight="bold")
    ax2.set_ylabel("Actual Category", fontweight="bold")
    ax2.set_title(
        f"B. Held-Out Confusion Matrix ({cls['selected_name']})\nTest Acc = {cls['test_accuracy']:.4f}, Macro F1 = {cls['test_f1_macro']:.4f}",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax2.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "#1a1a1a",
            )

    fig.suptitle(
        "Wine Classification Comparison: Logistic Regression vs KNN vs SVM",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_all(output_dir: Path | str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run regression and classification comparisons, save charts and report."""
    out_dir = Path(output_dir) if output_dir else Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    reg = evaluate_regression_track()
    cls = evaluate_classification_track()

    reg_chart = plot_regression_comparison(reg, out_dir / "regression_comparison.png")
    cls_chart = plot_classification_comparison(cls, out_dir / "classification_comparison.png")

    lines = [
        "=" * 78,
        "TASK 03 · SUPERVISED PREDICTION COMPARISON REPORT",
        "=" * 78,
        "TRACK 1: REGRESSION (SYNTHETIC NUMERIC DATASET, n=20, 16 dev / 4 held-out)",
        "Feature: weekly_practice_hours (0.5 to 10.0) | Target: skill_index (continuous)",
        "CV Scheme: 4-Fold KFold on development split (same split for every model)",
        "",
        f"{'Model':<22} | {'Train RMSE':>10} | {'CV RMSE':>14} | {'CV MAE':>12} | {'CV R^2':>13}",
        "-" * 80,
    ]
    for r in reg["cv_results"]:
        lines.append(
            f"{r.name:<22} | {reg['train_rmse'][r.name]:>10.4f} | "
            f"{r.primary_mean:>6.4f} +/- {r.primary_std:<5.2f} | "
            f"{r.secondary_mean:>5.3f} +/- {r.secondary_std:<4.2f} | "
            f"{r.extra_mean:>6.3f} +/- {r.extra_std:<4.2f}"
        )

    lines.extend(
        [
            "",
            f"Selected Regressor (lowest CV RMSE): {reg['selected_name']}",
            f"Held-out Test Metrics -> RMSE: {reg['test_metrics']['rmse']:.4f}, "
            f"MAE: {reg['test_metrics']['mae']:.4f}, R^2: {reg['test_metrics']['r2']:.4f}",
            "",
            "Held-out Regression Examples:",
            reg["held_out_table"].to_string(index=False),
            "",
            "=" * 78,
            f"TRACK 2: CLASSIFICATION (BUILT-IN load_wine, n={cls['n_samples']}, "
            f"{cls['n_features']} features, {len(cls['class_names'])} classes)",
            f"Split: {cls['dev_size']} dev / {cls['test_size']} held-out (stratified)",
            "Scaling: StandardScaler placed INSIDE every scikit-learn Pipeline (no leakage)",
            "CV Scheme: 5-Fold StratifiedKFold on development split",
            "",
            f"{'Model (Scaled Pipeline)':<24} | {'CV Accuracy':>16} | {'CV Macro F1':>16}",
            "-" * 62,
        ]
    )
    for r in cls["cv_results"]:
        lines.append(
            f"{r.name:<24} | {r.primary_mean:>7.4f} +/- {r.primary_std:<6.4f} | "
            f"{r.secondary_mean:>7.4f} +/- {r.secondary_std:<6.4f}"
        )

    lines.extend(
        [
            "",
            f"Selected Classifier (highest CV Macro F1): {cls['selected_name']}",
            f"Held-out Test Accuracy : {cls['test_accuracy']:.4f}",
            f"Held-out Test Macro F1 : {cls['test_f1_macro']:.4f}",
            "",
            "Held-out Classification Report:",
            cls["classification_report"].rstrip(),
            "",
            "Sample Held-out Predictions (first 6 test rows):",
            cls["sample_predictions"].to_string(index=False),
            "",
            "Confusion Matrix (rows=actual, cols=predicted):",
            str(cls["confusion_matrix"]),
            "=" * 78,
            f"Saved charts: {reg_chart.name}, {cls_chart.name}",
            "Note: Results apply only to these teaching/synthetic datasets and must NOT",
            "      be generalized to unrelated real-world deployments.",
        ]
    )

    text = "\n".join(lines)
    (out_dir / "output_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return reg, cls


if __name__ == "__main__":
    run_all()
