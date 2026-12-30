"""Unit, boundary, and regression tests for Task 03 · Supervised Prediction Comparison."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from supervised_comparison import (
    build_classification_models,
    build_regression_models,
    create_synthetic_regression_data,
    evaluate_classification_track,
    evaluate_regression_track,
    run_all,
    validate_xy,
)


class TestSupervisedComparisonNormal(unittest.TestCase):
    """Verify model pipelines, CV selection, and output types."""

    def test_scaling_is_inside_classification_pipelines(self) -> None:
        models = build_classification_models()
        self.assertEqual(set(models.keys()), {"Logistic Regression", "KNN (k=5)", "SVM (RBF, C=1.0)"})
        for name, mdl in models.items():
            self.assertIsInstance(mdl, Pipeline, f"{name} must be a Pipeline")
            self.assertIn("scaler", mdl.named_steps, f"{name} must scale inside the Pipeline")
            self.assertIsInstance(mdl.named_steps["scaler"], StandardScaler)

    def test_regression_models_beat_dummy_and_output_is_numeric(self) -> None:
        reg = evaluate_regression_track()
        rmse_map = {r.name: r.primary_mean for r in reg["cv_results"]}

        # Nonlinear models substantially outperform dummy and linear baselines
        self.assertLess(rmse_map["Linear Regression"], rmse_map["Dummy (mean)"])
        self.assertLess(rmse_map["Polynomial (deg=2)"], rmse_map["Linear Regression"])
        self.assertLess(rmse_map["Polynomial (deg=3)"], rmse_map["Linear Regression"])
        # Degree 6 overfits relative to degree 3 on CV
        self.assertGreater(rmse_map["Polynomial (deg=6)"], rmse_map["Polynomial (deg=3)"])

        # Output is continuous numeric float
        preds = reg["selected_model"].predict(reg["X_test"])
        self.assertTrue(np.issubdtype(preds.dtype, np.floating))
        self.assertEqual(preds.shape, (len(reg["y_test"]),))

    def test_classification_track_outputs_categories_and_high_accuracy(self) -> None:
        cls = evaluate_classification_track()
        self.assertGreaterEqual(cls["test_accuracy"], 0.90)
        self.assertGreaterEqual(cls["test_f1_macro"], 0.90)
        self.assertEqual(cls["confusion_matrix"].sum(), cls["test_size"])

        # Predictions are discrete class labels from {0, 1, 2}
        preds = cls["selected_model"].predict(
            np.zeros((2, cls["n_features"]))
        )
        self.assertTrue(np.issubdtype(preds.dtype, np.integer))
        self.assertTrue(set(preds.tolist()).issubset({0, 1, 2}))

    def test_reproducibility_with_fixed_seed(self) -> None:
        reg1 = evaluate_regression_track()
        reg2 = evaluate_regression_track()
        self.assertEqual(reg1["selected_name"], reg2["selected_name"])
        self.assertAlmostEqual(
            reg1["test_metrics"]["rmse"], reg2["test_metrics"]["rmse"], places=12
        )

    def test_end_to_end_run_all_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            run_all(tmp_dir)
            for fname in (
                "output_summary.txt",
                "regression_comparison.png",
                "classification_comparison.png",
            ):
                p = tmp_dir / fname
                self.assertTrue(p.exists() and p.stat().st_size > 0)


class TestBoundaryAndRegressionCases(unittest.TestCase):
    """Verify edge cases: empty, single item, zero/negative values, duplicates, invalid."""

    def test_empty_and_mismatched_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            validate_xy(np.empty((0, 2)), np.array([]))
        with self.assertRaises(ValueError):
            validate_xy(np.array([[1.0], [2.0]]), np.array([1.0]))
        with self.assertRaises(ValueError):
            validate_xy(np.array([[1.0, float("nan")]]), np.array([1.0]))

    def test_single_sample_rejected_for_synthetic_split(self) -> None:
        with self.assertRaises(ValueError):
            create_synthetic_regression_data(n_samples=1)

    def test_zero_and_negative_values_predict_cleanly(self) -> None:
        models = build_regression_models()
        X, y = create_synthetic_regression_data(n_samples=20, seed=42)
        poly2 = models["Polynomial (deg=2)"].fit(X, y)
        edge_X = np.array([[-2.5], [0.0], [10.0]])
        preds = poly2.predict(edge_X)
        self.assertEqual(preds.shape, (3,))
        self.assertTrue(np.all(np.isfinite(preds)))

    def test_duplicate_rows_do_not_crash_regression_or_scaling(self) -> None:
        X_dup = np.array([[1.0], [1.0], [2.0], [2.0], [3.0], [3.0]])
        y_dup = np.array([10.0, 10.0, 20.0, 20.0, 30.0, 30.0])
        X_val, y_val = validate_xy(X_dup, y_dup)
        lin = build_regression_models()["Linear Regression"].fit(X_val, y_val)
        preds = lin.predict(np.array([[2.0]]))
        self.assertAlmostEqual(float(preds[0]), 20.0, places=6)

    def test_single_row_prediction_works_on_fitted_wine_pipeline(self) -> None:
        cls = evaluate_classification_track()
        single_row = np.zeros((1, cls["n_features"]))
        pred = cls["selected_model"].predict(single_row)
        proba = cls["selected_model"].predict_proba(single_row)
        self.assertEqual(pred.shape, (1,))
        self.assertAlmostEqual(float(proba.sum()), 1.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
