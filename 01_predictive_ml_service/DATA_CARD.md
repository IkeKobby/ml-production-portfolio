# Data Card — Customer Churn Dataset

## Dataset Overview

| Field | Value |
|---|---|
| **Name** | sample_churn (placeholder) |
| **Domain** | Customer subscription / telecom-style churn |
| **Format** | CSV |
| **Location** | `data/sample/sample_churn.csv` |
| **License** | Synthetic sample — replace with licensed production data |

## Schema

| Column | Type | Description |
|---|---|---|
| customer_id | string | Unique customer identifier |
| tenure | int | Months as customer |
| monthly_charges | float | Monthly bill amount |
| total_charges | float | Lifetime charges |
| contract_type | categorical | Month-to-month, One year, Two year |
| internet_service | categorical | Service type |
| payment_method | categorical | Payment method |
| churn | int (0/1) | Target: 1 = churned |

## Data Collection

- **Source:** Placeholder synthetic sample for development
- **TODO:** Replace with Kaggle Telco Churn, internal CRM export, or other licensed dataset

## Quality Checks

Implemented in `src/data/validate.py`:

- Required column presence
- Missing rate thresholds
- Empty dataset detection
- Target column validation

## Preprocessing

- Numeric: median imputation + standard scaling
- Categorical: most-frequent imputation + one-hot encoding
- Feature engineering: `charges_per_tenure`, `avg_monthly_spend`

## Privacy & Compliance

- Remove PII before committing data to repo
- Do not commit raw production exports
- Document retention policy when using real data

## Known Limitations

- Sample size is small (10 rows) — sufficient for scaffold tests only
- Not representative of production distributions
- No temporal split for leakage testing yet
