# Task 01 · Data Preprocessing — Expense Data Cleaning & Exploratory Analysis

Week 1 practical assignment implementing an end-to-end **data cleaning, exploratory analysis, visualization, and automated testing** pipeline on a fictional personal expense dataset using **Python, NumPy, Pandas, and Matplotlib**.

> All data in this project is **100% fictional** and contains no personal, confidential, or credential information.

---

## Project Contents

| File | Description |
| --- | --- |
| [`expenses.csv`](expenses.csv) | Original raw fictional dataset (25 records, March 2026) with intentional missing values, duplicates, casing/whitespace noise, mixed date formats, comma-formatted numbers, and invalid entries |
| [`expense_analysis.py`](expense_analysis.py) | Modular Python source code for loading, cleaning, deduplicating, imputing, analyzing, exporting, and plotting |
| [`clean.csv`](clean.csv) | Cleaned, standardized, chronologically sorted dataset (20 valid records) |
| [`category_totals.csv`](category_totals.csv) | Category-wise totals, transaction counts, averages, and percentage shares |
| [`category_expenses.png`](category_expenses.png) | Labelled bar chart of category-wise expense totals (INR) |
| [`test_expense_analysis.py`](test_expense_analysis.py) | Automated `unittest` suite covering normal workflows and boundary/edge cases |
| [`test_results.txt`](test_results.txt) | Captured execution log showing all 14 tests passing |
| [`requirements.txt`](requirements.txt) | Python package dependencies (`numpy`, `pandas`, `matplotlib`) |

---

## Data Dictionary

| Column | Type (Cleaned) | Description |
| --- | --- | --- |
| `expense_id` | `string` | Unique identifier formatted in uppercase (e.g., `EXP001`) |
| `date` | `YYYY-MM-DD` | Standardized transaction date |
| `category` | `string` | Normalized Title Case spending category (`Uncategorized` if originally missing) |
| `description` | `string` | Trimmed description (`No description` if originally missing) |
| `amount` | `float` (2 dp) | Positive transaction amount in INR (missing values imputed) |
| `payment_method` | `string` | Standardized payment mode (`UPI`, `Cash`, `Debit Card`, `Credit Card`, `Net Banking`, or `Unknown`) |

---

## Data Cleaning Pipeline & Audit Summary

`expense_analysis.py` applies the following deterministic steps:

1. **Schema Validation & Exact Deduplication:** Validates required columns and removes exact raw duplicate rows.
2. **Text Normalization & Default Imputation:** Trims leading/trailing whitespace, collapses internal spaces, standardizes casing (preserving acronyms like `UPI`), and fills missing `category` → `Uncategorized`, `description` → `No description`, and `payment_method` → `Unknown`.
3. **Date Parsing:** Parses mixed unambiguous date formats (`YYYY-MM-DD`, `YYYY/MM/DD`, `Mon DD YYYY`) into ISO `YYYY-MM-DD` and drops rows with missing or unparseable dates.
4. **Amount Parsing & Range Validation:** Strips thousands separators and currency prefixes (e.g., `"1,200.00"`, `"Rs. 450"`), converts to float, and drops non-positive (`<= 0`) amounts.
5. **Post-Normalization Deduplication:** Drops records that match on `date`, `category`, `description`, `amount`, and `payment_method` — catching both casing/whitespace duplicates and content-identical entries with different IDs.
6. **Median Imputation (NumPy / Pandas):** Imputes remaining missing `amount` values using the corresponding **category median**, falling back to the overall dataset median when a category has no valid amounts. If all amounts are missing, those rows are dropped cleanly.
7. **Sorting & Export:** Sorts chronologically by `date` (then `expense_id`), resets index, and saves `clean.csv` with 2-decimal formatting.

| Audit Metric | Count | Details |
| --- | ---: | --- |
| Raw rows loaded | 25 | From `expenses.csv` |
| Exact duplicates removed | 1 | Duplicate `EXP001` row |
| Normalized duplicates removed | 2 | `EXP005` (casing/whitespace) and `EXP023` (content match to `EXP010`) |
| Rows dropped (missing/bad date) | 1 | `EXP021` (empty date) |
| Rows dropped (`amount <= 0`) | 1 | `EXP020` (`-120.00`) |
| Missing categories filled | 1 | `EXP012` → `Uncategorized` |
| Missing payment methods filled | 1 | `EXP014` → `Unknown` |
| Missing descriptions filled | 0 | None missing in source dataset |
| Missing amounts imputed | 2 | `EXP007` (Health median: `525.00`), `EXP022` (Food median: `600.00`) |
| **Clean rows retained** | **20** | Saved to `clean.csv` |

---

## Execution Instructions

### Prerequisites
- Python 3.10+ (tested on Python 3.13.2)
- Packages listed in `requirements.txt` (`numpy>=2.0`, `pandas>=2.0`, `matplotlib>=3.8`)

### 1. Install Dependencies
```bash
cd task-01-data-preprocessing
pip install -r requirements.txt
```

### 2. Run Cleaning, Analysis & Chart Generation
```bash
python expense_analysis.py
```

Optional CLI flags are supported to run against custom files:
```bash
python expense_analysis.py \
  --input expenses.csv \
  --output clean.csv \
  --summary category_totals.csv \
  --chart category_expenses.png
```

### 3. Run Automated Tests (Normal & Boundary Cases)
```bash
python -m unittest discover -s . -p "test_*.py" -v
```

---

## Exploratory Analysis & Observations

### Descriptive Statistics (INR)

| Metric | Value |
| --- | ---: |
| Valid Transactions | 20 |
| Grand Total | 14,070.50 |
| Mean | 703.52 |
| Median | 537.00 |
| Sample Std Dev (`ddof=1`) | 540.81 |
| Minimum / Maximum | 140.00 / 1,999.00 |
| Interquartile Range (Q1 – Q3) | 327.50 – 844.25 |

### Category-wise Expense Totals

| Category | Total (INR) | Transactions | Average (INR) | Share (%) |
| --- | ---: | ---: | ---: | ---: |
| Food | 3,430.00 | 5 | 686.00 | 24.38% |
| Education | 2,798.00 | 2 | 1,399.00 | 19.89% |
| Utilities | 2,649.50 | 2 | 1,324.75 | 18.83% |
| Shopping | 1,749.00 | 2 | 874.50 | 12.43% |
| Health | 1,575.00 | 3 | 525.00 | 11.19% |
| Transport | 1,060.00 | 3 | 353.33 | 7.53% |
| Entertainment | 549.00 | 2 | 274.50 | 3.90% |
| Uncategorized | 260.00 | 1 | 260.00 | 1.85% |

### Payment Method Breakdown

| Payment Method | Total (INR) | Transactions |
| --- | ---: | ---: |
| UPI | 4,214.00 | 7 |
| Credit Card | 3,549.00 | 3 |
| Net Banking | 2,649.50 | 2 |
| Debit Card | 2,098.00 | 4 |
| Unknown | 980.00 | 1 |
| Cash | 580.00 | 3 |

### Category-wise Bar Chart

![Category-wise Expense Totals (March 2026)](category_expenses.png)

### Key Observations

1. **Top spending concentration:** The top three categories — **Food (24.4%)**, **Education (19.9%)**, and **Utilities (18.8%)** — account for **63.1%** (`INR 8,877.50`) of total monthly expenditure.
2. **Frequency vs. ticket size:** **Food** leads total spending due to transaction frequency (5 entries), whereas **Education** (`INR 1,399.00` avg) and **Utilities** (`INR 1,324.75` avg) have the highest average spend per transaction.
3. **Right-skewed distribution:** The mean (`INR 703.52`) exceeds the median (`INR 537.00`), pulled upward by larger one-off expenses such as the online course (`INR 1,999.00`) and electricity bill (`INR 1,850.50`).
4. **Digital payment dominance:** **UPI** is the most frequently used mode (7 of 20 transactions, `INR 4,214.00`), while **Cash** represents just `INR 580.00` (4.1% of spend).
5. **Impact of data cleaning:** Without preprocessing, duplicates and formatting inconsistencies would have distorted category counts and totals, and uncleaned text (`"  food  "`, `"TRANSPORT"`) would have split categories into separate chart bars.

---

## Limitations

- **Fictional, small sample size:** With 20 clean records across a single fictional month (March 2026), findings illustrate methodology rather than generalizable or seasonal spending patterns.
- **Imputation bias:** Filling missing amounts with category medians (`EXP007`, `EXP022`) preserves central tendency and keeps records intact, but reduces measured variance and introduces estimated values (e.g., `Health` ends up with 3 entries averaging its exact median `INR 525.00`).
- **Negative amounts treated as errors:** Non-positive entries are dropped unconditionally (`EXP020`); in a real accounting ledger, legitimate refunds/credits should be separated into a distinct transaction type rather than discarded.
- **Content-based deduplication trade-off:** Deduplicating by `(date, category, description, amount, payment_method)` catches duplicate entries with different IDs (`EXP023`), but could inadvertently remove two genuinely identical purchases made on the same day with the same description and payment method.
- **Single-currency assumption:** Currency symbols/prefixes are stripped to parse numbers without performing foreign-exchange conversion.
- **Ambiguous date formats:** Only unambiguous date formats (`YYYY-MM-DD`, `YYYY/MM/DD`, `Mon DD YYYY`) are used in the dataset; slash formats like `08/03/2026` require explicit locale (`dayfirst=True/False`) rules.

---

## Testing Evidence

All **14 unit tests** passed (`Ran 14 tests in 0.414s — OK`). Full verbatim runner output is stored in [`test_results.txt`](test_results.txt).

### Normal Cases (`TestNormalCases`)
- `test_project_dataset_cleaning_and_audit` — Verifies exact audit counts, null-free output, positive amounts, ISO date sorting, and median imputation values on `expenses.csv`.
- `test_normalization_and_comma_currency_parsing` — Verifies trimming, casing, acronym preservation (`UPI`), comma/currency stripping (`"1,250.50"`, `"Rs. 450"`), and mixed date parsing.
- `test_summary_statistics_and_category_totals_sum` — Verifies grand total reconciliation, share percentages summing to 100%, transaction counts, and top category ranking.
- `test_end_to_end_pipeline_creates_all_artifacts` — Runs `run_pipeline()` into a temp directory and asserts `clean.csv`, `category_totals.csv`, and chart PNG are generated and non-empty.

### Boundary & Edge Cases (`TestBoundaryCases`)
- `test_empty_dataframe` — Handles 0-row input gracefully and renders an informational empty chart instead of crashing.
- `test_single_valid_record_std_is_zero` — Ensures single-row input avoids `NaN` sample standard deviation.
- `test_all_duplicates_collapse_to_single_row` — Confirms exact and normalized/content duplicates collapse cleanly to 1 row.
- `test_zero_and_negative_amounts_dropped` — Confirms `0` and negative values are filtered out.
- `test_missing_amount_fallback_to_overall_median` — Verifies fallback to overall median when a category has no valid amounts.
- `test_all_amounts_missing_drops_rows` — Verifies rows are dropped when no valid numeric amounts exist for imputation.
- `test_missing_and_invalid_dates_dropped` — Verifies empty and unparseable dates are dropped safely.
- `test_missing_text_fields_filled_with_defaults` — Verifies blank/NaN text fields fill with `Uncategorized`, `No description`, and `Unknown`.
- `test_missing_required_column_raises_value_error` — Verifies explicit `ValueError` on missing schema columns.
- `test_nonexistent_input_file_raises_file_not_found` — Verifies explicit `FileNotFoundError` for missing input path.
