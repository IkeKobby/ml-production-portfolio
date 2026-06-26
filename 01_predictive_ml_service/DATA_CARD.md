# Data Card — Customer Churn Dataset

## Dataset Overview

| Field | Value |
|---|---|
| **Name** | synthetic_churn_v0.2 |
| **Domain** | Customer subscription / telecom-style churn |
| **Format** | Parquet (processed), CSV (sample) |
| **Location** | `data/processed/churn_train.parquet`, `data/sample/sample_churn.csv` |
| **License** | Synthetic — replace with licensed production data |

## Dataset Description

v0.2 generates a **2000-row synthetic dataset** via `generate_sample_churn_dataset()` when no external file is available. The generator produces realistic churn patterns driven by tenure, contract type, internet service, and monthly charges.

```bash
python scripts/run_ingestion.py --generate   # writes data/processed/churn_train.parquet
```

## Feature Schema

| Column | Type | Description |
|---|---|---|
| customer_id | string | Unique customer identifier (excluded from training) |
| tenure | int | Months as customer |
| monthly_charges | float | Monthly bill amount |
| total_charges | float | Lifetime charges |
| contract_type | categorical | Month-to-month, One year, Two year |
| internet_service | categorical | DSL, Fiber optic, No |
| payment_method | categorical | Electronic check, Mailed check, Bank transfer, Credit card |
| charges_per_tenure | float | Engineered: monthly_charges / (tenure + 1) |
| avg_monthly_spend | float | Engineered: total_charges / (tenure + 1) |
| churn | int (0/1) | **Target:** 1 = churned |

## Target Definition

- **churn = 1:** Customer churned / cancelled subscription
- **churn = 0:** Customer retained
- Typical positive rate: ~14% (synthetic generator)

## Validation Checks

Implemented in `src/data/validate.py`:

- Required column presence
- Target column exists
- No duplicate column names
- Minimum row count (default 50)
- No fully empty columns
- Target leakage detection in feature list
- Missing rate thresholds

## Data Collection

- **v0.2 source:** Synthetic generator (`src/data/ingest.py`)
- **Sample CSV:** 10-row fixture at `data/sample/sample_churn.csv` for quick tests
- **Future options:** Kaggle Telco Customer Churn, internal CRM export

## Limitations

- **v0.2 baseline** — demonstrates pipeline architecture, not optimized production performance
- Synthetic distributions may not match real telecom/SaaS data
- Small sample CSV (10 rows) is for unit tests only
- Processed Parquet and model artifacts are **generated locally** and not committed

## Privacy & Compliance

- Remove PII before committing real data to the repo
- Do not commit raw production exports
- Document retention policy when using licensed datasets
