"""Expense Data Cleaning & Exploratory Analysis (Task 01 · Data Preprocessing).

Cleans a raw fictional expense CSV using NumPy and Pandas, computes descriptive
statistics and category-wise totals, exports the cleaned dataset and summary
table, and saves a labelled bar chart using Matplotlib.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "expense_id",
    "date",
    "category",
    "description",
    "amount",
    "payment_method",
]

PAYMENT_METHOD_MAP = {
    "upi": "UPI",
    "cash": "Cash",
    "debit card": "Debit Card",
    "credit card": "Credit Card",
    "net banking": "Net Banking",
    "unknown": "Unknown",
}


@dataclass
class CleaningReport:
    """Audit metrics captured during the data-cleaning pipeline."""

    raw_rows: int = 0
    exact_duplicates_removed: int = 0
    normalized_duplicates_removed: int = 0
    missing_dates_dropped: int = 0
    invalid_amounts_dropped: int = 0
    missing_categories_filled: int = 0
    missing_payment_methods_filled: int = 0
    missing_descriptions_filled: int = 0
    missing_amounts_imputed: int = 0
    clean_rows: int = 0
    notes: list[str] = field(default_factory=list)


def load_expenses(csv_path: Path | str) -> pd.DataFrame:
    """Load the raw expense CSV file and validate required columns."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=True)
    df.columns = [str(col).strip().lower() for col in df.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s): {', '.join(missing_cols)}")

    return df[REQUIRED_COLUMNS].copy()


def _normalize_text_series(series: pd.Series, default: str) -> tuple[pd.Series, int]:
    """Trim whitespace, collapse internal spaces, fill blanks, and return fill count."""
    cleaned = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    missing_mask = cleaned.isna() | (cleaned == "")
    filled_count = int(missing_mask.sum())
    cleaned = cleaned.mask(missing_mask, default)
    return cleaned, filled_count


def _parse_amount_series(series: pd.Series) -> pd.Series:
    """Strip common formatting characters (commas, currency tags) and convert to float."""
    raw = (
        series.astype("string")
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace(r"^(?:INR|Rs\.?|₹|\$)\s*", "", regex=True)
    )
    raw = raw.replace("", pd.NA)
    return pd.to_numeric(raw, errors="coerce").astype(float)


def _normalize_payment_method(value: str) -> str:
    """Normalize payment method labels while preserving acronyms such as UPI."""
    key = value.strip().lower()
    return PAYMENT_METHOD_MAP.get(key, value.strip().title())


def clean_expenses(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean, deduplicate, impute, and validate expense records.

    Steps:
    1. Validate schema and drop exact raw duplicates.
    2. Trim/standardize text fields and fill missing categorical fields.
    3. Parse mixed unambiguous dates and drop rows with missing/invalid dates.
    4. Parse formatted numeric amounts, drop negative/zero entries, and impute
       missing amounts using the category median (overall median fallback).
    5. Remove duplicate records after normalization (both ID-exact and content-exact).
    6. Sort chronologically and reset index.
    """
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s): {', '.join(missing_cols)}")

    report = CleaningReport(raw_rows=len(raw_df))
    if raw_df.empty:
        return pd.DataFrame(columns=REQUIRED_COLUMNS), report

    df = raw_df[REQUIRED_COLUMNS].copy()

    # 1. Remove exact raw duplicates first
    before = len(df)
    df = df.drop_duplicates(keep="first")
    report.exact_duplicates_removed = before - len(df)

    # 2. Standardize text columns & fill missing values
    df["expense_id"] = df["expense_id"].astype("string").str.strip().str.upper()

    category_clean, cat_filled = _normalize_text_series(df["category"], "Uncategorized")
    df["category"] = category_clean.str.title()
    report.missing_categories_filled = cat_filled

    desc_clean, desc_filled = _normalize_text_series(df["description"], "No description")
    df["description"] = desc_clean
    report.missing_descriptions_filled = desc_filled

    pm_clean, pm_filled = _normalize_text_series(df["payment_method"], "Unknown")
    df["payment_method"] = pm_clean.map(_normalize_payment_method)
    report.missing_payment_methods_filled = pm_filled

    # 3. Parse dates (supporting ISO, slash YYYY/MM/DD, and text month formats)
    date_str = df["date"].astype("string").str.strip().replace("", pd.NA)
    parsed_dates = pd.to_datetime(date_str, format="mixed", errors="coerce")
    bad_date_mask = parsed_dates.isna()
    report.missing_dates_dropped = int(bad_date_mask.sum())
    df = df.loc[~bad_date_mask].copy()
    df["date"] = parsed_dates.loc[~bad_date_mask].dt.strftime("%Y-%m-%d")

    if df.empty:
        report.clean_rows = 0
        return pd.DataFrame(columns=REQUIRED_COLUMNS), report

    # 4. Parse amounts and drop negative / zero entries (non-positive expenses)
    df["amount"] = _parse_amount_series(df["amount"])
    invalid_amt_mask = df["amount"].notna() & (df["amount"] <= 0)
    report.invalid_amounts_dropped = int(invalid_amt_mask.sum())
    df = df.loc[~invalid_amt_mask].copy()

    # 5. Remove duplicates after text/date/amount normalization
    #    Catches both same-ID casing/whitespace duplicates and content-identical entries.
    before_norm_dedup = len(df)
    content_cols = ["date", "category", "description", "amount", "payment_method"]
    df = df.drop_duplicates(subset=content_cols, keep="first")
    report.normalized_duplicates_removed = before_norm_dedup - len(df)

    # 6. Impute missing amounts with category median (falling back to overall median)
    missing_amt_mask = df["amount"].isna()
    report.missing_amounts_imputed = int(missing_amt_mask.sum())
    if report.missing_amounts_imputed > 0:
        valid_amounts = df.loc[~missing_amt_mask, "amount"].to_numpy(dtype=float)
        if valid_amounts.size == 0:
            df = df.loc[~missing_amt_mask].copy()
            report.invalid_amounts_dropped += report.missing_amounts_imputed
            report.missing_amounts_imputed = 0
            report.notes.append(
                "All amounts were missing; rows could not be imputed and were dropped."
            )
        else:
            overall_median = float(np.median(valid_amounts))
            category_medians = df.groupby("category")["amount"].median()
            for idx in df.index[missing_amt_mask]:
                cat = df.at[idx, "category"]
                cat_med = category_medians.get(cat, np.nan)
                fill_val = float(cat_med) if pd.notna(cat_med) else overall_median
                df.at[idx, "amount"] = round(fill_val, 2)
                source = f"{cat} median" if pd.notna(cat_med) else "overall median"
                report.notes.append(
                    f"Imputed missing amount for {df.at[idx, 'expense_id']} "
                    f"({cat}) with {source}: {fill_val:.2f}"
                )

    df["amount"] = df["amount"].round(2).astype(float)

    # 7. Sort chronologically, then by expense_id, and reset index
    df = df.sort_values(by=["date", "expense_id"], ascending=[True, True]).reset_index(
        drop=True
    )
    report.clean_rows = len(df)
    return df, report


def compute_summary_statistics(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive statistics using NumPy and category-wise totals using Pandas."""
    if clean_df.empty:
        empty_cat = pd.DataFrame(
            columns=[
                "category",
                "total_amount",
                "transaction_count",
                "average_amount",
                "share_percent",
            ]
        )
        return {
            "count": 0,
            "total": 0.0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p25": 0.0,
            "p75": 0.0,
            "category_totals": empty_cat,
            "payment_totals": pd.DataFrame(
                columns=["payment_method", "total_amount", "transaction_count"]
            ),
        }

    amounts = clean_df["amount"].to_numpy(dtype=float)
    total = float(np.sum(amounts))

    category_totals = (
        clean_df.groupby("category", as_index=False)["amount"]
        .agg(
            total_amount="sum",
            transaction_count="count",
            average_amount="mean",
        )
        .sort_values(by="total_amount", ascending=False)
        .reset_index(drop=True)
    )
    category_totals["total_amount"] = category_totals["total_amount"].round(2)
    category_totals["average_amount"] = category_totals["average_amount"].round(2)
    category_totals["share_percent"] = np.where(
        total > 0, (category_totals["total_amount"] / total) * 100.0, 0.0
    ).round(2)

    payment_totals = (
        clean_df.groupby("payment_method", as_index=False)["amount"]
        .agg(total_amount="sum", transaction_count="count")
        .sort_values(by="total_amount", ascending=False)
        .reset_index(drop=True)
    )
    payment_totals["total_amount"] = payment_totals["total_amount"].round(2)

    return {
        "count": int(amounts.size),
        "total": round(total, 2),
        "mean": round(float(np.mean(amounts)), 2),
        "median": round(float(np.median(amounts)), 2),
        "std": round(float(np.std(amounts, ddof=1)) if amounts.size > 1 else 0.0, 2),
        "min": round(float(np.min(amounts)), 2),
        "max": round(float(np.max(amounts)), 2),
        "p25": round(float(np.percentile(amounts, 25)), 2),
        "p75": round(float(np.percentile(amounts, 75)), 2),
        "category_totals": category_totals,
        "payment_totals": payment_totals,
    }


def plot_category_totals(
    category_totals: pd.DataFrame,
    output_path: Path | str,
    title: str = "Category-wise Expense Totals (March 2026)",
) -> Path:
    """Create and save a clean, labelled bar chart of category-wise expense totals."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    if category_totals.empty:
        ax.text(
            0.5,
            0.5,
            "No valid expense data available to display",
            ha="center",
            va="center",
            fontsize=12,
            color="#555555",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        ax.set_title(title, fontsize=14, fontweight="bold", pad=16)
    else:
        categories = category_totals["category"].tolist()
        totals = category_totals["total_amount"].to_numpy(dtype=float)
        shares = category_totals["share_percent"].to_numpy(dtype=float)
        grand_total = float(np.sum(totals))

        palette = [
            "#1f77b4",
            "#2ca02c",
            "#ff7f0e",
            "#9467bd",
            "#17becf",
            "#d62728",
            "#8c564b",
            "#7f7f7f",
        ]
        colors = [palette[i % len(palette)] for i in range(len(categories))]

        bars = ax.bar(
            categories,
            totals,
            color=colors,
            edgecolor="#222222",
            linewidth=0.6,
            width=0.62,
            zorder=3,
        )

        # Add value and percentage labels above each bar
        max_val = float(np.max(totals))
        y_pad = max_val * 0.025 if max_val > 0 else 1.0
        for bar, val, pct in zip(bars, totals, shares):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + y_pad,
                f"INR {val:,.2f}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#222222",
            )

        ax.set_ylim(0, max_val * 1.22 if max_val > 0 else 10)
        ax.set_title(title, fontsize=14, fontweight="bold", pad=28, color="#1a1a1a")
        ax.set_xlabel("Expense Category", fontsize=11, fontweight="bold", labelpad=10)
        ax.set_ylabel("Total Expense (INR)", fontsize=11, fontweight="bold", labelpad=10)

        ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#b0b0b0", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#444444")
        ax.spines["bottom"].set_color("#444444")

        ax.tick_params(axis="x", rotation=22, labelsize=9.5)
        ax.tick_params(axis="y", labelsize=9.5)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _pos: f"{x:,.0f}")
        )

        # Subtitle showing grand total and number of categories
        ax.text(
            0.5,
            1.02,
            f"Grand Total: INR {grand_total:,.2f} across {len(categories)} categories",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color="#555555",
            transform=ax.transAxes,
        )

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def format_report_text(report: CleaningReport, summary: dict[str, Any]) -> str:
    """Format a readable console summary of the cleaning audit and statistics."""
    lines = [
        "=" * 64,
        "EXPENSE DATA CLEANING & EXPLORATORY ANALYSIS SUMMARY",
        "=" * 64,
        f"Raw rows loaded                 : {report.raw_rows}",
        f"Exact duplicates removed        : {report.exact_duplicates_removed}",
        f"Normalized duplicates removed   : {report.normalized_duplicates_removed}",
        f"Rows dropped (missing/bad date) : {report.missing_dates_dropped}",
        f"Rows dropped (amount <= 0)      : {report.invalid_amounts_dropped}",
        f"Missing categories filled       : {report.missing_categories_filled}",
        f"Missing payment methods filled  : {report.missing_payment_methods_filled}",
        f"Missing descriptions filled     : {report.missing_descriptions_filled}",
        f"Missing amounts imputed         : {report.missing_amounts_imputed}",
        f"Clean rows retained             : {report.clean_rows}",
    ]

    if report.notes:
        lines.append("\nImputation / Processing Notes:")
        for note in report.notes:
            lines.append(f"  - {note}")

    lines.extend(
        [
            "",
            "Descriptive Statistics (INR):",
            f"  Transactions  : {summary['count']}",
            f"  Total         : {summary['total']:,.2f}",
            f"  Mean          : {summary['mean']:,.2f}",
            f"  Median        : {summary['median']:,.2f}",
            f"  Std Dev (s)   : {summary['std']:,.2f}",
            f"  Min / Max     : {summary['min']:,.2f} / {summary['max']:,.2f}",
            f"  IQR (Q1 - Q3) : {summary['p25']:,.2f} - {summary['p75']:,.2f}",
            "",
            "Category-wise Totals (INR):",
        ]
    )

    cat_df = summary["category_totals"]
    if cat_df.empty:
        lines.append("  (no data)")
    else:
        lines.append(cat_df.to_string(index=False))

    lines.extend(["", "Payment Method Breakdown (INR):"])
    pm_df = summary["payment_totals"]
    if pm_df.empty:
        lines.append("  (no data)")
    else:
        lines.append(pm_df.to_string(index=False))

    lines.append("=" * 64)
    return "\n".join(lines)


def run_pipeline(
    input_csv: Path | str,
    clean_csv: Path | str,
    chart_path: Path | str,
    summary_csv: Path | str | None = None,
) -> tuple[pd.DataFrame, CleaningReport, dict[str, Any]]:
    """Run the end-to-end preprocessing, analysis, export, and plotting pipeline."""
    raw_df = load_expenses(input_csv)
    clean_df, report = clean_expenses(raw_df)

    clean_out = Path(clean_csv)
    clean_out.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(clean_out, index=False, float_format="%.2f")

    summary = compute_summary_statistics(clean_df)

    if summary_csv is not None:
        summary_out = Path(summary_csv)
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary["category_totals"].to_csv(summary_out, index=False)

    plot_category_totals(summary["category_totals"], chart_path)
    return clean_df, report, summary


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Clean expense data, compute category totals, and plot a bar chart."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=base_dir / "expenses.csv",
        help="Path to raw expenses CSV (default: expenses.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=base_dir / "clean.csv",
        help="Path to write cleaned CSV (default: clean.csv)",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=base_dir / "category_totals.csv",
        help="Path to write category totals CSV (default: category_totals.csv)",
    )
    parser.add_argument(
        "--chart",
        type=Path,
        default=base_dir / "category_expenses.png",
        help="Path to save the labelled bar chart PNG (default: category_expenses.png)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, report, summary = run_pipeline(
        input_csv=args.input,
        clean_csv=args.output,
        chart_path=args.chart,
        summary_csv=args.summary,
    )
    print(format_report_text(report, summary))
    print(f"Saved cleaned dataset to : {args.output}")
    print(f"Saved category totals to : {args.summary}")
    print(f"Saved bar chart to       : {args.chart}")


if __name__ == "__main__":
    main()
