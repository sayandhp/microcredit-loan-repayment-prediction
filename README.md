# Microcredit Loan Repayment Probability Prediction

- **Author:** Sayandh P
- **Course:** Data Science
- **Instructor:** Sanjana
- **Repository:** https://github.com/sayandhp/microcredit-loan-repayment-prediction

Binary classification pipeline predicting 5-day mobile balance microcredit repayment probabilities (`label = 1` repaid, `label = 0` defaulted) for a fixed wireless telecom operator and MFI partner.

## What the Pipeline Does

`src/eda_and_modeling.py` loads `data/Data file.csv` (209,593 × 37, documented in `data/Data_Description.xlsx`), drops the exported index column and 1 duplicate row (209,592 left), and audits negative/sentinel values (`aon`, `rental30/90`, `daily_decr30/90`, `last_rech_date`). It runs a stratified 80/20 split *before* computing imputation medians or clipping bounds to avoid leakage, flags bad rows first, then builds 43 derived features (75 total) covering spend trends, recharge pace, debt-to-spend ratios, payback history, calendar fields, and `log1p` copies.

Tuning runs 3-fold stratified `RandomizedSearchCV` on a 40,000-row sample scoring `neg_log_loss` so predicted probabilities stay calibrated. Each winner is then refit on all 167,673 training rows and scored on the 41,919 held-out test rows.

*Note: `data/Data file.csv`, `*.rar`, and `outputs/*.joblib` are excluded via `.gitignore` to keep the repo small. Drop `Data file.csv` into `data/` before running the script.*

## Key Findings & Model Results (Test Set @ 0.50)

| Model | Log Loss | Brier | ROC-AUC | PR-AUC (Def) | Accuracy | Prec (0) | Rec (0) | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost Classifier (best)** | **0.1863** | **0.0560** | **0.9410** | **0.7520** | **92.52%** | 0.7767 | **0.5623** | **0.8052** |
| LightGBM Classifier | 0.1869 | 0.0562 | 0.9408 | 0.7510 | 92.46% | 0.7730 | 0.5604 | 0.8038 |
| Random Forest | 0.1946 | 0.0577 | 0.9337 | 0.7390 | 92.29% | 0.7867 | 0.5239 | 0.7930 |
| Decision Tree | 0.2210 | 0.0657 | 0.9054 | 0.6572 | 91.19% | 0.7023 | 0.5109 | 0.7711 |
| Logistic Regression | 0.2552 | 0.0751 | 0.8701 | 0.5824 | 90.06% | 0.7842 | 0.2806 | 0.6795 |

- Loans pay back 6 on 5 IDR (+1 / −5) and 12 on 10 IDR (+2 / −10), putting break-even at `p* = 5/6 = 0.8333`. Gating approvals at `p ≥ 0.81` lifts expected net profit from **+344.2 IDR** (approve all) to **+768.1 IDR per 1,000 applications** (`+423.9 IDR/1k`).
- August 2016 (40,674 rows) has **0.00% observed defaults** vs. 15.95% in June and 15.04% in July. That looks like a censoring or extraction cutoff and is flagged in Sections 4 and 11 of the report.

## Reports

All three versions follow the 11-section report format and pull metrics from `outputs/metrics.json`:

- [PDF Report](./report/Microcredit_Loan_Project_Report.pdf)
- [Word Report (.docx)](./report/Microcredit_Loan_Project_Report.docx)
- [Markdown Report](./report/Microcredit_Loan_Project_Report.md)

## Setup & Run

```bash
python -m venv .venv
# Activate .venv and place Data file.csv in data/, then:
pip install pandas numpy scipy scikit-learn matplotlib seaborn xgboost lightgbm joblib openpyxl python-docx reportlab pillow
python src/eda_and_modeling.py
python src/generate_report.py
```
