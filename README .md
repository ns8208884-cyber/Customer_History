# Customer History Preparation

## Purpose
Prepare fictional customer churn practice data: inspect missing values, encode `contract` without leakage, and produce clean history plus a split plan.

## Supplied inputs
- `practice-data.csv`: 160 rows and 6 columns.
- `data-dictionary.csv`: definitions for the six supplied fields.
- `validation-template.csv`: original three-case template; completed evidence is in `validation_report.csv`.

## Data inspection
- Missing cells: 0. No imputation was required for the supplied rows.
- Exact duplicate rows: 0.
- Unique customer IDs: 8; repeated ID occurrences: 152.
- Contract categories: {'Quarterly': 55, 'Annual': 54, 'Monthly': 51}.
- Churn values: [0, 1].
Repeated IDs are retained because the input has no timestamp/event key to establish whether separate rows are duplicate events.

## Workflow
1. Read the supplied input and dictionary/template.
2. Inspect schema, missing values, duplicates, and category/target domains.
3. Split by `customer_id` with `GroupShuffleSplit(test_size=0.25, random_state=42)`.
4. Fit numeric median and contract most-frequent imputers on training rows only.
5. Fit one-hot contract encoder on training rows only (`handle_unknown='ignore'`).
6. Transform train, test, and full table with the fitted training preprocessors.
7. Export clean table, separate partitions, split plan, and validation report.

## Leakage prevention
The split occurs before fitting preprocessing. Imputer statistics and encoder categories are learned only from training rows. Test rows are transformed but never used to fit. `churn` is retained as the target and does not fit preprocessing. `customer_id` is used only for grouping/audit and must not be a model feature.

## Outputs
`clean_customer_history.csv`, `train_customer_history.csv`, `test_customer_history.csv`, `split_plan.txt`, `validation_report.csv`, and `prepare_customer_history.py`.

## Validation
Five cases are recorded with expected result, observed result, PASS/FAIL, and evidence. Missing-value, invalid-label, and unseen-category cases use clearly labeled synthetic test fixtures because the supplied dataset has no missing values or invalid categories.

## Setup / reproduction
Python 3.9+; install `pandas numpy scikit-learn`. Keep this script and `practice-data.csv` in the same folder, then run `python prepare_customer_history.py`.

## Assumptions and limitations
- One row represents one history observation; repeated IDs may be repeated observations.
- Only eight unique IDs exist, so group holdout size is small and model-performance estimates would be unstable.
- No timestamp is supplied, so time-based splitting is not possible.
- Raw `contract` is kept for audit. Exclude `customer_id`, raw `contract`, and `split` from model features; use one-hot contract columns instead.
- Synthetic fixtures are used only for validation, not added to the customer history output.
