"""Unit tests for Task 01 · Expense Data Cleaning & Exploratory Analysis.

Covers normal workflows and boundary / edge cases using Python's built-in
``unittest`` framework (zero extra test dependencies).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from expense_analysis import (
    REQUIRED_COLUMNS,
    clean_expenses,
    compute_summary_statistics,
    load_expenses,
    plot_category_totals,
    run_pipeline,
)

BASE_DIR = Path(__file__).resolve().parent


def _make_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


class TestNormalCases(unittest.TestCase):
    """Verify expected behavior on realistic, well-formed, and dirty datasets."""

    def test_project_dataset_cleaning_and_audit(self) -> None:
        raw_df = load_expenses(BASE_DIR / "expenses.csv")
        clean_df, report = clean_expenses(raw_df)

        self.assertEqual(report.raw_rows, 25)
        self.assertEqual(report.exact_duplicates_removed, 1)
        self.assertEqual(report.normalized_duplicates_removed, 2)
        self.assertEqual(report.missing_dates_dropped, 1)
        self.assertEqual(report.invalid_amounts_dropped, 1)
        self.assertEqual(report.missing_categories_filled, 1)
        self.assertEqual(report.missing_payment_methods_filled, 1)
        self.assertEqual(report.missing_amounts_imputed, 2)
        self.assertEqual(report.clean_rows, 20)
        self.assertEqual(len(clean_df), 20)

        # No nulls or non-positive amounts remain
        self.assertFalse(clean_df.isna().any().any())
        self.assertTrue((clean_df["amount"] > 0).all())
        # Dates are ISO YYYY-MM-DD and sorted ascending
        self.assertTrue(clean_df["date"].is_monotonic_increasing)
        self.assertTrue(clean_df["date"].str.match(r"^\d{4}-\d{2}-\d{2}$").all())

        # Specific imputations: Health median (600, 450) -> 525; Food median (1450, 180, 220, 980) -> 600
        health_imputed = clean_df.loc[clean_df["expense_id"] == "EXP007", "amount"].iloc[0]
        food_imputed = clean_df.loc[clean_df["expense_id"] == "EXP022", "amount"].iloc[0]
        self.assertAlmostEqual(health_imputed, 525.00, places=2)
        self.assertAlmostEqual(food_imputed, 600.00, places=2)

    def test_normalization_and_comma_currency_parsing(self) -> None:
        raw_df = _make_df(
            [
                {
                    "expense_id": " exp100 ",
                    "date": "Mar 05 2026",
                    "category": "  food & dining  ",
                    "description": "  Team   lunch  ",
                    "amount": "1,250.50",
                    "payment_method": "credit card ",
                },
                {
                    "expense_id": "exp101",
                    "date": "2026/03/06",
                    "category": "TRANSPORT",
                    "description": "Airport shuttle",
                    "amount": "Rs. 450",
                    "payment_method": "upi",
                },
            ]
        )
        clean_df, report = clean_expenses(raw_df)
        self.assertEqual(report.clean_rows, 2)
        self.assertEqual(clean_df.loc[0, "expense_id"], "EXP100")
        self.assertEqual(clean_df.loc[0, "date"], "2026-03-05")
        self.assertEqual(clean_df.loc[0, "category"], "Food & Dining")
        self.assertEqual(clean_df.loc[0, "description"], "Team lunch")
        self.assertAlmostEqual(clean_df.loc[0, "amount"], 1250.50, places=2)
        self.assertEqual(clean_df.loc[0, "payment_method"], "Credit Card")

        self.assertEqual(clean_df.loc[1, "date"], "2026-03-06")
        self.assertEqual(clean_df.loc[1, "category"], "Transport")
        self.assertAlmostEqual(clean_df.loc[1, "amount"], 450.00, places=2)
        self.assertEqual(clean_df.loc[1, "payment_method"], "UPI")

    def test_summary_statistics_and_category_totals_sum(self) -> None:
        raw_df = load_expenses(BASE_DIR / "expenses.csv")
        clean_df, _ = clean_expenses(raw_df)
        summary = compute_summary_statistics(clean_df)

        self.assertEqual(summary["count"], 20)
        self.assertAlmostEqual(summary["total"], 14070.50, places=2)
        cat_df = summary["category_totals"]
        self.assertAlmostEqual(cat_df["total_amount"].sum(), summary["total"], places=2)
        self.assertAlmostEqual(cat_df["share_percent"].sum(), 100.0, places=1)
        self.assertEqual(cat_df["transaction_count"].sum(), 20)
        # Top spending category should be Food
        self.assertEqual(cat_df.loc[0, "category"], "Food")

    def test_end_to_end_pipeline_creates_all_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clean_out = tmp_dir / "clean.csv"
            summary_out = tmp_dir / "category_totals.csv"
            chart_out = tmp_dir / "chart.png"

            clean_df, report, summary = run_pipeline(
                input_csv=BASE_DIR / "expenses.csv",
                clean_csv=clean_out,
                chart_path=chart_out,
                summary_csv=summary_out,
            )

            self.assertEqual(report.clean_rows, len(clean_df))
            self.assertGreater(summary["total"], 0)
            self.assertTrue(clean_out.exists() and clean_out.stat().st_size > 0)
            self.assertTrue(summary_out.exists() and summary_out.stat().st_size > 0)
            self.assertTrue(chart_out.exists() and chart_out.stat().st_size > 0)


class TestBoundaryCases(unittest.TestCase):
    """Verify graceful handling of empty, malformed, extreme, and edge-case inputs."""

    def test_empty_dataframe(self) -> None:
        empty_df = pd.DataFrame(columns=REQUIRED_COLUMNS)
        clean_df, report = clean_expenses(empty_df)
        summary = compute_summary_statistics(clean_df)

        self.assertTrue(clean_df.empty)
        self.assertEqual(report.raw_rows, 0)
        self.assertEqual(report.clean_rows, 0)
        self.assertEqual(summary["count"], 0)
        self.assertEqual(summary["total"], 0.0)
        self.assertEqual(summary["std"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            chart_path = Path(tmp) / "empty.png"
            plot_category_totals(summary["category_totals"], chart_path)
            self.assertTrue(chart_path.exists() and chart_path.stat().st_size > 0)

    def test_single_valid_record_std_is_zero(self) -> None:
        raw_df = _make_df(
            [
                {
                    "expense_id": "EXP001",
                    "date": "2026-03-01",
                    "category": "Food",
                    "description": "Solo meal",
                    "amount": "250.00",
                    "payment_method": "Cash",
                }
            ]
        )
        clean_df, _ = clean_expenses(raw_df)
        summary = compute_summary_statistics(clean_df)

        self.assertEqual(summary["count"], 1)
        self.assertEqual(summary["total"], 250.0)
        self.assertEqual(summary["mean"], 250.0)
        self.assertEqual(summary["median"], 250.0)
        self.assertEqual(summary["std"], 0.0)

    def test_all_duplicates_collapse_to_single_row(self) -> None:
        row = {
            "expense_id": "EXP001",
            "date": "2026-03-01",
            "category": "Food",
            "description": "Coffee",
            "amount": "150",
            "payment_method": "UPI",
        }
        raw_df = _make_df(
            [
                row,
                row.copy(),
                {**row, "expense_id": "EXP002", "category": " food ", "payment_method": "upi"},
            ]
        )
        clean_df, report = clean_expenses(raw_df)
        self.assertEqual(len(clean_df), 1)
        self.assertEqual(report.exact_duplicates_removed, 1)
        self.assertEqual(report.normalized_duplicates_removed, 1)

    def test_zero_and_negative_amounts_dropped(self) -> None:
        raw_df = _make_df(
            [
                {
                    "expense_id": "E1",
                    "date": "2026-03-01",
                    "category": "Food",
                    "description": "Zero entry",
                    "amount": "0",
                    "payment_method": "Cash",
                },
                {
                    "expense_id": "E2",
                    "date": "2026-03-02",
                    "category": "Food",
                    "description": "Negative entry",
                    "amount": "-50.5",
                    "payment_method": "Cash",
                },
                {
                    "expense_id": "E3",
                    "date": "2026-03-03",
                    "category": "Food",
                    "description": "Valid entry",
                    "amount": "100",
                    "payment_method": "Cash",
                },
            ]
        )
        clean_df, report = clean_expenses(raw_df)
        self.assertEqual(report.invalid_amounts_dropped, 2)
        self.assertEqual(len(clean_df), 1)
        self.assertEqual(clean_df.loc[0, "expense_id"], "E3")

    def test_missing_amount_fallback_to_overall_median(self) -> None:
        # Category "Unique" has no valid amounts, so imputation must use overall median (200.0)
        raw_df = _make_df(
            [
                {
                    "expense_id": "E1",
                    "date": "2026-03-01",
                    "category": "Food",
                    "description": "Lunch",
                    "amount": "100",
                    "payment_method": "Cash",
                },
                {
                    "expense_id": "E2",
                    "date": "2026-03-02",
                    "category": "Food",
                    "description": "Dinner",
                    "amount": "300",
                    "payment_method": "Cash",
                },
                {
                    "expense_id": "E3",
                    "date": "2026-03-03",
                    "category": "Unique",
                    "description": "Mystery item",
                    "amount": "",
                    "payment_method": "UPI",
                },
            ]
        )
        clean_df, report = clean_expenses(raw_df)
        self.assertEqual(report.missing_amounts_imputed, 1)
        imputed_val = clean_df.loc[clean_df["expense_id"] == "E3", "amount"].iloc[0]
        self.assertAlmostEqual(imputed_val, 200.0, places=2)
        self.assertTrue(any("overall median" in note for note in report.notes))

    def test_all_amounts_missing_drops_rows(self) -> None:
        raw_df = _make_df(
            [
                {
                    "expense_id": "E1",
                    "date": "2026-03-01",
                    "category": "Food",
                    "description": "Blank 1",
                    "amount": np.nan,
                    "payment_method": "UPI",
                },
                {
                    "expense_id": "E2",
                    "date": "2026-03-02",
                    "category": "Transport",
                    "description": "Blank 2",
                    "amount": "not_a_number",
                    "payment_method": "Cash",
                },
            ]
        )
        clean_df, report = clean_expenses(raw_df)
        self.assertTrue(clean_df.empty)
        self.assertEqual(report.clean_rows, 0)
        self.assertEqual(report.invalid_amounts_dropped, 2)

    def test_missing_and_invalid_dates_dropped(self) -> None:
        raw_df = _make_df(
            [
                {
                    "expense_id": "E1",
                    "date": "",
                    "category": "Food",
                    "description": "No date",
                    "amount": "100",
                    "payment_method": "Cash",
                },
                {
                    "expense_id": "E2",
                    "date": "not-a-date",
                    "category": "Food",
                    "description": "Bad date",
                    "amount": "100",
                    "payment_method": "Cash",
                },
                {
                    "expense_id": "E3",
                    "date": "2026-03-10",
                    "category": "Food",
                    "description": "Good date",
                    "amount": "100",
                    "payment_method": "Cash",
                },
            ]
        )
        clean_df, report = clean_expenses(raw_df)
        self.assertEqual(report.missing_dates_dropped, 2)
        self.assertEqual(len(clean_df), 1)
        self.assertEqual(clean_df.loc[0, "expense_id"], "E3")

    def test_missing_text_fields_filled_with_defaults(self) -> None:
        raw_df = _make_df(
            [
                {
                    "expense_id": "E1",
                    "date": "2026-03-01",
                    "category": "   ",
                    "description": "",
                    "amount": "150",
                    "payment_method": np.nan,
                }
            ]
        )
        clean_df, report = clean_expenses(raw_df)
        self.assertEqual(clean_df.loc[0, "category"], "Uncategorized")
        self.assertEqual(clean_df.loc[0, "description"], "No description")
        self.assertEqual(clean_df.loc[0, "payment_method"], "Unknown")
        self.assertEqual(report.missing_categories_filled, 1)
        self.assertEqual(report.missing_descriptions_filled, 1)
        self.assertEqual(report.missing_payment_methods_filled, 1)

    def test_missing_required_column_raises_value_error(self) -> None:
        bad_df = pd.DataFrame([{"expense_id": "E1", "amount": 100}])
        with self.assertRaises(ValueError):
            clean_expenses(bad_df)

    def test_nonexistent_input_file_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_expenses(BASE_DIR / "does_not_exist.csv")


if __name__ == "__main__":
    unittest.main(verbosity=2)
