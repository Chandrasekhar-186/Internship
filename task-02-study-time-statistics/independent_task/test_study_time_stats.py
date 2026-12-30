"""Unit tests for Task 02 · Study-time Statistics & Gradient Descent."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from study_time_analysis import (
    CONSTANT_VECTOR,
    OUTLIER_STUDY_HOURS,
    QUIZ_MARKS,
    SMALL_VEC_A,
    SMALL_VEC_B,
    STUDY_HOURS,
    compute_descriptive_stats,
    compute_dot_product,
    compute_paired_stats,
    run_analysis,
    run_gradient_descent,
)


class TestDescriptiveAndPairedStats(unittest.TestCase):
    """Validate normal statistical calculations against NumPy references."""

    def test_study_hours_stats_match_numpy(self) -> None:
        stats = compute_descriptive_stats(STUDY_HOURS)
        arr = np.asarray(STUDY_HOURS, dtype=float)

        self.assertEqual(stats.n, 8)
        self.assertAlmostEqual(stats.mean, float(np.mean(arr)), places=10)
        self.assertAlmostEqual(stats.median, float(np.median(arr)), places=10)
        self.assertAlmostEqual(stats.pop_variance, float(np.var(arr, ddof=0)), places=10)
        self.assertAlmostEqual(stats.sample_variance, float(np.var(arr, ddof=1)), places=10)
        self.assertAlmostEqual(stats.pop_std, float(np.std(arr, ddof=0)), places=10)
        self.assertAlmostEqual(stats.sample_std, float(np.std(arr, ddof=1)), places=10)
        self.assertGreater(stats.sample_variance, stats.pop_variance)

    def test_dot_product_matches_numpy(self) -> None:
        self.assertAlmostEqual(compute_dot_product(SMALL_VEC_A, SMALL_VEC_B), -3.0, places=10)
        self.assertAlmostEqual(
            compute_dot_product(STUDY_HOURS, QUIZ_MARKS),
            float(np.dot(STUDY_HOURS, QUIZ_MARKS)),
            places=10,
        )

    def test_covariance_and_correlation_match_numpy(self) -> None:
        paired = compute_paired_stats(STUDY_HOURS, QUIZ_MARKS)
        expected_pop_cov = float(np.cov(STUDY_HOURS, QUIZ_MARKS, ddof=0)[0, 1])
        expected_sample_cov = float(np.cov(STUDY_HOURS, QUIZ_MARKS, ddof=1)[0, 1])
        expected_r = float(np.corrcoef(STUDY_HOURS, QUIZ_MARKS)[0, 1])

        self.assertAlmostEqual(paired.pop_covariance, expected_pop_cov, places=10)
        self.assertAlmostEqual(paired.sample_covariance, expected_sample_cov, places=10)
        self.assertIsNotNone(paired.pearson_r)
        self.assertAlmostEqual(paired.pearson_r, expected_r, places=10)

    def test_outlier_shifts_mean_and_variance_not_median(self) -> None:
        base = compute_descriptive_stats(STUDY_HOURS)
        out = compute_descriptive_stats(OUTLIER_STUDY_HOURS)
        base_p = compute_paired_stats(STUDY_HOURS, QUIZ_MARKS)
        out_p = compute_paired_stats(OUTLIER_STUDY_HOURS, QUIZ_MARKS)

        self.assertAlmostEqual(base.median, out.median, places=10)
        self.assertGreater(out.mean, base.mean + 2.0)
        self.assertGreater(out.sample_variance, base.sample_variance * 30.0)
        self.assertLess(out_p.pearson_r, base_p.pearson_r)


class TestGradientDescentAndBoundaries(unittest.TestCase):
    """Validate GD learning-rate comparisons and edge/error cases."""

    def test_standardized_gd_010_converges_faster_than_001(self) -> None:
        r001 = run_gradient_descent(STUDY_HOURS, QUIZ_MARKS, learning_rate=0.01, iterations=120, standardize_x=True)
        r010 = run_gradient_descent(STUDY_HOURS, QUIZ_MARKS, learning_rate=0.10, iterations=120, standardize_x=True)

        self.assertFalse(r001.diverged)
        self.assertFalse(r010.diverged)
        self.assertLess(r010.final_loss, r001.final_loss)
        self.assertLess(r010.losses[19], r001.losses[19])

    def test_unscaled_gd_010_diverges_safely(self) -> None:
        r001 = run_gradient_descent(STUDY_HOURS, QUIZ_MARKS, learning_rate=0.01, iterations=120, standardize_x=False)
        r010 = run_gradient_descent(STUDY_HOURS, QUIZ_MARKS, learning_rate=0.10, iterations=120, standardize_x=False)

        self.assertFalse(r001.diverged)
        self.assertLess(r001.final_loss, r001.initial_loss)
        self.assertTrue(r010.diverged)
        self.assertLess(r010.iterations_run, 120)
        self.assertTrue(all(np.isfinite(loss) for loss in r010.losses))

    def test_constant_vector_zero_std_handled_cleanly(self) -> None:
        stats = compute_descriptive_stats(CONSTANT_VECTOR)
        paired = compute_paired_stats(CONSTANT_VECTOR, QUIZ_MARKS)

        self.assertEqual(stats.mean, 5.0)
        self.assertEqual(stats.median, 5.0)
        self.assertEqual(stats.pop_variance, 0.0)
        self.assertEqual(stats.sample_variance, 0.0)
        self.assertEqual(stats.pop_std, 0.0)
        self.assertEqual(stats.sample_std, 0.0)
        self.assertIsNone(paired.pearson_r)
        self.assertIsNotNone(paired.note)

        with self.assertRaises(ValueError):
            run_gradient_descent(CONSTANT_VECTOR, QUIZ_MARKS, learning_rate=0.01, standardize_x=True)

    def test_single_value_sample_variance_is_none(self) -> None:
        stats = compute_descriptive_stats([7.0])
        self.assertEqual(stats.pop_variance, 0.0)
        self.assertIsNone(stats.sample_variance)
        self.assertIsNone(stats.sample_std)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            compute_descriptive_stats([])
        with self.assertRaises(ValueError):
            compute_dot_product([1.0, 2.0], [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            compute_paired_stats([1.0, 2.0], [3.0])
        with self.assertRaises(ValueError):
            compute_descriptive_stats([1.0, float("nan")])
        with self.assertRaises(ValueError):
            run_gradient_descent(STUDY_HOURS, QUIZ_MARKS, learning_rate=-0.01)

    def test_end_to_end_run_analysis_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            run_analysis(tmp_dir)
            for fname in ("output_summary.txt", "gd_loss_comparison.png", "study_time_analysis.png"):
                fpath = tmp_dir / fname
                self.assertTrue(fpath.exists() and fpath.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
