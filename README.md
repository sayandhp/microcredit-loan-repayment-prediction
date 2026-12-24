# Microcredit Loan Repayment Probability Prediction

- **Author:** Sayandh P
- **Course:** Data Science
- **Instructor:** Sanjana
- **Repository:** https://github.com/sayandhp/microcredit-loan-repayment-prediction

A calibrated, leakage-safe machine learning pipeline built for a **fixed wireless telecom operator & Microfinance Institution (MFI)** to predict 5-day microcredit loan repayment probabilities and optimize lending thresholds under exact 5:1 loss-to-profit economics (IDR).

## Highlights

- **Dataset:** `Data file.csv` (209,593 × 37; 1 duplicate removed → 209,592 rows; 87.52% Non-defaulter / 12.48% Defaulter) + `Data_Description.xlsx` *(raw CSV excluded via `.gitignore` due to size)*.
- **Preprocessing & Feature Engineering:** Stratified 80/20 split *before* computing clipping/imputation stats, anomaly flags preserved prior to cleaning, **43 engineered behavioral features** (**75 total**).
- **Best Model:** **XGBoost Classifier** — Log Loss: **0.1863** | Brier: **0.0560** | ROC-AUC: **0.9410** | PR-AUC (Defaulter): **0.7520** | Accuracy: **92.52%**.
- **Business Impact:** Under the exact 5:1 payoff ratio (loan 5 → +1 / −5; loan 10 → +2 / −10; break-even `p* = 0.8333`), gating approvals at `p ≥ 0.81` lifts expected net profit from **+344.2 IDR** to **+768.1 IDR per 1,000 applications** (`+423.9 IDR/1k` gain).
- **Data-Quality Discovery:** August 2016 transactions (40,674 rows) show 0.00% observed defaults vs. 15.95% (June) and 15.04% (July), flagged as a likely right-censoring artifact to audit prior to production deployment.

## Model Comparison (Test Set @ Threshold 0.50)

| Model | Log Loss | Brier | ROC-AUC | PR-AUC (Def) | Accuracy | Prec (0) | Rec (0) | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost Classifier ★** | **0.1863** | **0.0560** | **0.9410** | **0.7520** | **92.52%** | 0.7767 | **0.5623** | **0.8052** |
| LightGBM Classifier | 0.1869 | 0.0562 | 0.9408 | 0.7510 | 92.46% | 0.7730 | 0.5604 | 0.8038 |
| Random Forest | 0.1946 | 0.0577 | 0.9337 | 0.7390 | 92.29% | 0.7867 | 0.5239 | 0.7930 |
| Decision Tree | 0.2210 | 0.0657 | 0.9054 | 0.6572 | 91.19% | 0.7023 | 0.5109 | 0.7711 |
| Logistic Regression | 0.2552 | 0.0751 | 0.8701 | 0.5824 | 90.06% | 0.7842 | 0.2806 | 0.6795 |

## Reports (11-Section Standard Format)

- [PDF Report](./report/Microcredit_Loan_Project_Report.pdf)
- [Word Report (.docx)](./report/Microcredit_Loan_Project_Report.docx)
- [Markdown Report](./report/Microcredit_Loan_Project_Report.md)

## How to Run

```bash
python -m venv .venv
# Activate venv, place Data file.csv in data/, then:
pip install pandas numpy scipy scikit-learn matplotlib seaborn xgboost lightgbm joblib openpyxl python-docx reportlab pillow
python src/eda_and_modeling.py
python src/generate_report.py
```
