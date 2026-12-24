# Microcredit Loan Repayment Probability Prediction
**Calibrated classification and IDR profit-based threshold tuning for 5-day mobile balance microcredit loans.**

> **Project 2  •  Microcredit Repayment Prediction**
> **Prepared By:** Sayandh P | **Course:** Data Science | **Instructor:** Sanjana | **Client:** Telecom Operator & Microfinance Institution (MFI) Partner | **Date:** December 2026
> **GitHub Repository:** [https://github.com/sayandhp/microcredit-loan-repayment-prediction](https://github.com/sayandhp/microcredit-loan-repayment-prediction)

## Executive KPI Summary

| Best Model | Test Log Loss | Test ROC-AUC | PR-AUC (Default) | Opt Cutoff Profit |
| --- | --- | --- | --- | --- |
| **XGBoost** | **0.1863** | **0.9410** | **0.7520** | **+768.1 / 1k** |

## Table of Contents

1. [Introduction](#1-introduction)
2. [Problem Statement](#2-problem-statement)
3. [Data Collection and Preprocessing](#3-data-collection-and-preprocessing)
4. [Exploratory Data Analysis (EDA)](#4-exploratory-data-analysis-eda)
5. [Feature Engineering](#5-feature-engineering)
6. [Model Selection and Training](#6-model-selection-and-training)
7. [Hyperparameter Tuning](#7-hyperparameter-tuning)
8. [Model Evaluation](#8-model-evaluation)
9. [Feature Importance Analysis](#9-feature-importance-analysis)
10. [Business Implications](#10-business-implications)
11. [Conclusion and Future Steps](#11-conclusion-and-future-steps)

## 1. Introduction

Microfinance institutions (MFIs) lend small amounts to low-income borrowers who don't have bank collateral or formal credit scores. Globally the sector holds roughly **$70 billion in loans** across **200 million clients**. Delivering those loans through mobile telecom accounts is much cheaper than running physical branches, and subscribers can get credit right when they run short.

In this project, a fixed wireless budget telecom provider partners with an MFI to issue **5-day microcredit advances on mobile balances** in Indonesian Rupiah (IDR). Because a single default wipes out the profit from five repaid loans, predicting repayment probability accurately matters far more than just scoring overall accuracy.

> **Quick Summary:** I audited **209,593** loan records, built **75** leakage-safe features, and tuned five classifiers. **XGBoost Classifier** got the best test **Log Loss (0.1863)** and **ROC-AUC (0.9410)**, with defaulter PR-AUC of **0.7520**. Applying the 5:1 loan payoff math, filtering approvals at **p ≥ 0.81** lifts expected net profit from **+344.2 IDR** (approve everyone) to **+768.1 IDR per 1,000 applications** (a **+423.9 IDR/1k** jump).

## 2. Problem Statement

The loan rules are fixed in Indonesian Rupiah (IDR). A **5 IDR loan** must be paid back at **6 IDR** (+1 profit if repaid, −5 loss if defaulted). A **10 IDR loan** must be paid back at **12 IDR** (+2 profit if repaid, −10 loss if defaulted). Repaying within **5 days** gives **label = 1** (non-defaulter); missing that window gives **label = 0** (defaulter).

That 5:1 loss-to-profit ratio sets the exact break-even repayment probability: **p* = Loss / (Profit + Loss) = 5 / 6 = 0.8333 (83.33%)**. If a model outputs a well-calibrated probability, lending decisions follow directly from expected value instead of blindly cutting at 0.50.

### Goals

- Predict calibrated repayment probabilities P(label = 1 | X) for every loan transaction.
- Engineer behavioral features from 30-day and 90-day recharge, spend, balance, and payback logs.
- Train and tune 4–5 distinct classifiers using Log Loss so probabilities stay honest.
- Evaluate Log Loss, Brier Score, ROC-AUC, PR-AUC (for defaulters), Precision, Recall, F1, and Accuracy.
- Map predicted probabilities to risk tiers and profit-maximizing approval cutoffs in IDR.

## 3. Data Collection and Preprocessing

**Data file.csv** (documented in **Data_Description.xlsx**) holds **209,593 loan transactions** and **36 columns** between **2016-06-01** and **2016-08-21**. There are **186,243 unique mobile numbers (msisdn)**, all inside one telecom circle (**pcircle = ['UPW']**). Note that the Excel data dictionary itself flags uncertain wording for four columns (*rental30, rental90, fr_ma_rech30, fr_ma_rech90*), so I treat them purely as observed numeric signals rather than trusting the labels blindly.

### Data Quality Audit

There are **0 explicit NaN cells**, **1 exact duplicate row** (dropped), and one exported index column (dropped). Even with zero NaNs, several numeric columns contain negative values and huge sentinel spikes—for example **aon** (age on network) has values over 100,000 days plus negative entries, and **last_rech_date_ma/da** and **fr_ma_rech30** show similar corruptions.

**Table 3.1 — Negative and Extreme Sentinel (>100k) Values Found and Cleaned**

| Feature | Negative Count | Extreme (>100k) | Cleaning Rule |
| --- | --- | --- | --- |
| aon | 1,539 | 2,089 | Flagged + replaced with train median |
| daily_decr30 | 1,839 | 0 | Flagged + clipped to 0.1–99.9th train pct |
| daily_decr90 | 1,839 | 0 | Flagged + clipped to 0.1–99.9th train pct |
| rental30 | 5,628 | 0 | Flagged + clipped to 0.1–99.9th train pct |
| rental90 | 5,929 | 0 | Flagged + clipped to 0.1–99.9th train pct |
| last_rech_date_ma | 1,315 | 1,047 | Flagged + clipped to 0.1–99.9th train pct |
| last_rech_date_da | 14 | 1,047 | Flagged + clipped to 0.1–99.9th train pct |
| fr_ma_rech30 | 0 | 1,047 | Flagged + clipped to 0.1–99.9th train pct |
| medianmarechprebal30 | 1,646 | 0 | Flagged + clipped to 0.1–99.9th train pct |
| medianmarechprebal90 | 1,730 | 0 | Flagged + clipped to 0.1–99.9th train pct |

![Figure 3.1 — Counts of negative and sentinel (>100,000) values across numeric columns.](../outputs/figures/06_anomaly_audit.png)
*Figure 3.1 — Counts of negative and sentinel (>100,000) values across numeric columns.*

### Split First, Clean Second

- Split the data 80/20 stratified on **label** first (**167,673 train** / **41,919 test**) before calculating any medians, clipping percentiles, or scalers.
- Dropped **msisdn** (subscriber ID) and **pcircle** (constant 'UPW') so models don't memorize phone numbers or keep zero-variance noise.
- Created binary anomaly flags (*is_aon_anomaly, is_neg_rental30, is_neg_decr30, is_neg_prebal30, is_neg_last_rech_ma*) before replacing bad **aon** values with the training median (**525 days**) and clipping tails to the 0.1st–99.9th training percentiles.

## 4. Exploratory Data Analysis (EDA)

### Class Balance

The target is imbalanced about 7:1: **183,431 rows (87.52%)** repaid on time (**label = 1**) and **26,162 rows (12.48%)** defaulted (**label = 0**). A dummy model that predicts '1' every time gets 87.52% accuracy while approving every single default, so accuracy alone is useless here.

![Figure 4.1 — Target class counts and percentages (~7:1 imbalance).](../outputs/figures/01_target_distribution.png)
*Figure 4.1 — Target class counts and percentages (~7:1 imbalance).*

### Monthly Breakdown & August 2016 Label Anomaly

Transactions span June through August 2016, and the monthly default rates look strange: **June has 83,154 loans (15.95% default)**, **July has 85,765 loans (15.04% default)**, and **August has 40,674 loans (0.00% default—100% repaid)**. Zero defaults across 40k loans almost certainly points to right-censoring or an upstream extraction cutoff where August default flags weren't populated yet. I kept **pdate_month** in this baseline run to stay faithful to the raw extract, but Section 11 flags dropping it and re-testing strictly on matured June–July cohorts before any real deployment.

![Figure 4.2 — Loan volume and observed default rate by month, day of week, and day of month.](../outputs/figures/02_temporal_trends.png)
*Figure 4.2 — Loan volume and observed default rate by month, day of week, and day of month.*

### Behavioral Differences

Repayers and defaulters separate cleanly on basic usage medians. Repayers (label 1) have a median **daily_decr30** of **2,127.7** vs. **33.5** for defaulters. Their median **rental30** balance is **1,152.1** vs. **591.6**. Median **cnt_ma_rech30** is **3** vs. **1**, and median **sumamnt_ma_rech30** is **5,498** vs. **773**.

![Figure 4.3 — Boxplots of six core behavioral features split by repayment outcome (fliers hidden).](../outputs/figures/03_key_feature_distributions.png)
*Figure 4.3 — Boxplots of six core behavioral features split by repayment outcome (fliers hidden).*

![Figure 4.4 — Pairwise correlation matrix across core numeric columns and target label.](../outputs/figures/04_correlation_heatmap.png)
*Figure 4.4 — Pairwise correlation matrix across core numeric columns and target label.*

### Loan Size, Recharge Activity, and Past Payback

Subscribers with zero main-account recharges in the past 30 days default far more often than those recharging 4+ times. Past payback speed splits risk just as sharply (0 (No hist): 79.0%, 1–3d: 98.6%, 4–5d: 97.7%, 6–10d: 95.4%, >10d: 89.2%)—users with no prior payback history sit at much higher risk than users who have already repaid a loan within 1–5 days.

![Figure 4.5 — Repayment rates by max loan size (30d), recharge count (30d), and payback speed.](../outputs/figures/05_loan_size_and_payback_patterns.png)
*Figure 4.5 — Repayment rates by max loan size (30d), recharge count (30d), and payback speed.*

## 5. Feature Engineering

The raw table has 30-day and 90-day counters side by side, which naturally suggest ratios and differences. I added **43 features** (bringing the final matrix to **75 columns**) in **src/eda_and_modeling.py**.

**Table 5.1 — Engineered Feature Groups**

| Group | Features | What It Captures |
| --- | --- | --- |
| Calendar | pdate_month, pdate_day, pdate_dayofweek, is_weekend | Day-of-month and weekend patterns around payday and top-up timing. |
| Spend & Balance Trend | decr_ratio_30_90, decr_diff_30_90, rental_ratio_30_90, rental_to_decr_30 | Checks whether recent 30d usage or balance is dropping relative to the 90d baseline. |
| Recharge Pace | avg_ma_rech_amt_30/90, ma_rech_cnt_ratio_30_90, ma_rech_amt_ratio_30_90, rech_drop_30_vs_90, recent_rech_intensity, prebal_to_last_rech_30 | Spots falling top-up amounts or fading recharge frequency before default. |
| Debt & Payback | avg_loan_amt_30/90, loan_to_rech_ratio_30, loan_to_decr_ratio_30, total_loans_per_tenure_mo, payback_diff_30_90, is_late_payback_30/90, no_payback_hist_30 | Compares borrowed total against actual recharge volume and flags >5 day payback history. |
| Flags & Tenure | is_aon_anomaly, is_neg_rental30, is_neg_decr30, is_neg_prebal30, is_neg_last_rech_ma, has_ma_rech_30, has_da_rech_30, aon_months | Keeps data-anomaly markers intact after tail clipping and scales network tenure to months. |
| Log1p Copies | log_daily_decr30/90, log_rental30/90, log_sumamnt_ma_rech30/90, log_last_rech_amt_ma, log_medianamnt_ma_rech30/90 | Flattens heavy-tailed Rupiah values so Logistic Regression learns cleaner log-odds. |

## 6. Model Selection and Training

The prompt text says *'45 models'*—clearly a dropped hyphen from *'4–5 models'*, matching Project 1. I trained and compared **5 classifiers** spanning linear, single-tree, bagging, and two gradient-boosting implementations.

**Table 6.1 — Five Models Trained**

| Model | Type | Why It's Here |
| --- | --- | --- |
| Logistic Regression | Linear (L2) | Fast baseline with StandardScaler inside a Pipeline and readable signed log-odds. |
| Decision Tree | Single tree | Easy-to-read threshold rules for credit policy checks. |
| Random Forest | Bagging trees | Cuts variance over a single tree and handles non-linear feature interactions. |
| XGBoost Classifier | Histogram boosting | Depth-wise regularized trees; usually fast and accurate on noisy tabular data. |
| LightGBM Classifier | Leaf-wise boosting | Handles 167k+ training rows quickly with strong probability calibration. |

To keep tuning fast on ~210k rows, RandomizedSearchCV ran on a **stratified 40,000-row subset** using **3-fold StratifiedKFold**. Once the best settings were picked, each model was refit on the full **167,673-row training split** and scored on the untouched **41,919-row test split**.

## 7. Hyperparameter Tuning

RandomizedSearchCV optimized **neg_log_loss** instead of accuracy. Log Loss penalizes confident wrong predictions heavily, which keeps predicted probabilities honest enough to compare directly against the 0.8333 break-even cutoff.

**Table 7.1 — Optimal Parameters from 3-Fold Stratified RandomizedSearchCV**

| Model | Best Parameters | CV Log Loss (40k) |
| --- | --- | --- |
| XGBoost Classifier | subsample=0.8, n_estimators=350, min_child_weight=5, max_depth=8, learning_rate=0.03, colsample_bytree=0.85 | 0.19264 |
| LightGBM Classifier | subsample=0.8, num_leaves=63, n_estimators=250, min_child_samples=150, learning_rate=0.03, colsample_bytree=0.85 | 0.19323 |
| Random Forest | n_estimators=200, min_samples_leaf=10, max_features=0.3, max_depth=20 | 0.20561 |
| Decision Tree | min_samples_split=250, min_samples_leaf=100, max_depth=8 | 0.22782 |
| Logistic Regression | C=5.0 | 0.25356 |

## 8. Model Evaluation

All five refit models were evaluated on the held-out test set (n = **41,919**). Probability quality uses **Log Loss** and **Brier Score**; ranking uses **ROC-AUC** and **PR-AUC for defaulter class 0**; hard-label stats use **Accuracy, Precision, Recall, and Macro F1** at a 0.50 threshold.

**Table 8.1 — Test-Set Metrics at Threshold 0.50**

| Model | Log Loss | Brier | ROC-AUC | PR-AUC (Def) | Accuracy | Prec (1) | Rec (1) | Prec (0) | Rec (0) | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost Classifier (best) | 0.1863 | 0.0560 | 0.9410 | 0.7520 | 92.52% | 0.9399 | 0.9769 | 0.7767 | 0.5623 | 0.8052 |
| LightGBM Classifier | 0.1869 | 0.0561 | 0.9408 | 0.7510 | 92.46% | 0.9397 | 0.9765 | 0.7730 | 0.5604 | 0.8037 |
| Random Forest | 0.1946 | 0.0577 | 0.9337 | 0.7390 | 92.28% | 0.9352 | 0.9798 | 0.7867 | 0.5239 | 0.7930 |
| Decision Tree | 0.2210 | 0.0657 | 0.9054 | 0.6572 | 91.19% | 0.9329 | 0.9691 | 0.7023 | 0.5109 | 0.7711 |
| Logistic Regression | 0.2552 | 0.0751 | 0.8701 | 0.5824 | 90.06% | 0.9060 | 0.9890 | 0.7842 | 0.2806 | 0.6795 |

![Figure 8.1 — Test Log Loss, ROC-AUC, and Macro F1 across all five models.](../outputs/figures/07_model_comparison.png)
*Figure 8.1 — Test Log Loss, ROC-AUC, and Macro F1 across all five models.*

![Figure 8.2 — ROC curves (left) and Defaulter-class Precision-Recall curves (right).](../outputs/figures/08_roc_pr_curves.png)
*Figure 8.2 — ROC curves (left) and Defaulter-class Precision-Recall curves (right).*

### Why XGBoost Classifier Won

**XGBoost Classifier** posted the lowest test **Log Loss (0.1863)**, lowest **Brier Score (0.0560)**, highest **ROC-AUC (0.9410)**, and highest **Defaulter PR-AUC (0.7520)**. LightGBM finished right behind (0.1869 Log Loss, 0.9408 ROC-AUC), showing the boosting family captures interactions between recharge frequency, spending drops, and payback history well while staying close to the calibration diagonal (Figure 8.3).

![Figure 8.3 — XGBoost Classifier confusion matrices at 0.50 vs. 0.81, plus calibration curves.](../outputs/figures/09_confusion_matrices_and_calibration.png)
*Figure 8.3 — XGBoost Classifier confusion matrices at 0.50 vs. 0.81, plus calibration curves.*

### Profit-Based Threshold Sweep

Using 0.50 throws away money because each missed defaulter costs five times what a repaid loan earns. Sweeping the approval threshold from 0.30 to 0.95 puts peak net profit at **p ≥ 0.81**, very close to the theoretical break-even point **p* = 5/6 = 0.8333**.

**Table 8.2 — XGBoost Classifier Metrics and Exact Net Profit Across Cutoffs**

| Operating Point | Threshold | Def Prec (0) | Def Rec (0) | Def F1 (0) | Macro F1 | TN / FP | Net Profit / 1k |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Default Cutoff | 0.500 | 0.7767 | 0.5623 | 0.6523 | 0.8052 | 2,942 / 2,290 | +677.4 IDR |
| Max Macro-F1 | 0.610 | 0.7054 | 0.6416 | 0.6720 | 0.8138 | 3,357 / 1,875 | +716.2 IDR |
| Optimal Profit (Data) | 0.810 | 0.5405 | 0.8037 | 0.6463 | 0.7907 | 4,205 / 1,027 | +768.1 IDR |
| Break-Even p* = 5/6 | 0.833 | 0.5126 | 0.8232 | 0.6318 | 0.7802 | 4,307 / 925 | +767.7 IDR |

![Figure 8.4 — Precision/Recall/Macro-F1 vs. cutoff (left) and Net Profit per 1,000 loans in IDR (right).](../outputs/figures/10_threshold_expected_profit.png)
*Figure 8.4 — Precision/Recall/Macro-F1 vs. cutoff (left) and Net Profit per 1,000 loans in IDR (right).*

## 9. Feature Importance Analysis

I looked at **XGBoost Classifier** gain importances alongside standardized **Logistic Regression** coefficients so we see both which variables dominate splits and which way they push risk.

![Figure 9.1 — Top 20 XGBoost Classifier features (left) and signed Logistic Regression log-odds (right).](../outputs/figures/11_feature_importance.png)
*Figure 9.1 — Top 20 XGBoost Classifier features (left) and signed Logistic Regression log-odds (right).*

**Table 9.1 — Top 14 XGBoost Classifier Features (Gain Importance)**

| Feature | Importance |
| --- | --- |
| cnt_ma_rech90 | 0.3645 |
| daily_decr90 | 0.0750 |
| pdate_month | 0.0677 |
| no_payback_hist_30 | 0.0502 |
| sumamnt_ma_rech90 | 0.0445 |
| log_daily_decr30 | 0.0193 |
| log_daily_decr90 | 0.0182 |
| pdate_day | 0.0166 |
| loan_to_decr_ratio_30 | 0.0154 |
| is_late_payback_90 | 0.0146 |
| daily_decr30 | 0.0139 |
| cnt_loans30 | 0.0127 |
| recent_rech_intensity | 0.0124 |
| payback90 | 0.0109 |

**Table 9.2 — Top Signed Logistic Regression Coefficients**

| Higher Repay Prob (+) | Coef | Higher Default Risk (−) | Coef |
| --- | --- | --- | --- |
| log_sumamnt_ma_rech30 | +1.5800 | decr_diff_30_90 | -5.4132 |
| daily_decr90 | +1.3670 | cnt_ma_rech30 | -1.2528 |
| recent_rech_intensity | +0.9703 | amnt_loans90 | -1.1050 |
| cnt_ma_rech90 | +0.8468 | log_medianamnt_ma_rech90 | -1.0659 |
| rental90 | +0.7127 | loan_to_decr_ratio_30 | -1.0237 |
| avg_loan_amt_30 | +0.6219 | log_daily_decr90 | -0.9198 |
| log_sumamnt_ma_rech90 | +0.5663 | rental30 | -0.8234 |
| pdate_month | +0.5405 | no_payback_hist_30 | -0.5381 |

**cnt_ma_rech90** dominates XGBoost splits (0.3645), followed by **daily_decr90**, **pdate_month** (reflecting the August artifact flagged in Section 4), **no_payback_hist_30**, and **sumamnt_ma_rech90**. Subscribers who recharge regularly, spend steadily, and already repaid previous loans carry the lowest default risk. Having no repayment history, higher loan-to-spend ratios (**loan_to_decr_ratio_30**), or sharp drops in recent activity push default risk up. Note that **decr_diff_30_90** shows a large negative linear weight mainly because of collinearity with **daily_decr90** and **log_daily_decr30/90** inside Logistic Regression.

## 10. Business Implications

Grouping test predictions into five probability bands lines up almost perfectly with the 0.8333 break-even threshold: every band below 0.83 loses money, and every band above it makes money.

**Table 10.1 — Test-Set Default Rate and Realized Net Profit by Risk Tier (XGBoost Classifier)**

| Risk Tier (Repay Prob) | Apps | Share % | Avg Pred Prob | Actual Default % | Realized Net Profit |
| --- | --- | --- | --- | --- | --- |
| Very High Risk (<0.50) | 3,788 | 9.0% | 24.12% | 77.67% | -13,968 IDR |
| High Risk (0.50–0.70) | 1,936 | 4.6% | 60.74% | 38.58% | -2,703 IDR |
| Medium Risk (0.70–0.83) | 2,677 | 6.4% | 77.43% | 23.09% | -1,083 IDR |
| Low Risk (0.83–0.92) | 3,973 | 9.5% | 88.29% | 12.56% | +1,007 IDR |
| Prime (≥0.92) | 29,545 | 70.5% | 98.37% | 1.44% | +31,175 IDR |

![Figure 10.1 — Actual default rate (left) and realized net profit/loss in IDR (right) by risk tier.](../outputs/figures/12_risk_segmentation.png)
*Figure 10.1 — Actual default rate (left) and realized net profit/loss in IDR (right) by risk tier.*

### Simple Lending Rules

- Approve p ≥ 0.833 (Low Risk & Prime) automatically—together they make up ~80% of volume and generate all positive profit.
- For Medium Risk (0.70 ≤ p &lt; 0.833), cap the offer at 5 IDR instead of 10 IDR and send SMS reminders on Day 3 and Day 4.
- Decline loans below p = 0.70 and offer prepaid bundles instead so losses stay contained.
- Moving from approving all loans (**+344.2 IDR/1k**) to gating at **p ≥ 0.81** adds **+423.9 IDR per 1,000 applications**—more than doubling net profit.
- Per-row repayment probabilities, default scores, risk tiers, and suggested actions for the full test set are in **outputs/test_predictions_probabilities.csv**.

## 11. Conclusion and Future Steps

### Summary

**src/eda_and_modeling.py** audits **209,593** loan records, builds **43** behavioral features without leakage, tunes five models on Log Loss, and simulates IDR profit across approval cutoffs. **XGBoost Classifier** finished best (Log Loss **0.1863**, ROC-AUC **0.9410**, PR-AUC for defaulters **0.7520**), catching 80.4% of defaults at the profit-optimal cutoff **p ≥ 0.81**.

### Limitations

- August 2016 (40,674 rows, 19.4% of the file) shows **0.00% defaults** compared with 15.95% in June and 15.04% in July. Drop *pdate_month* and re-validate strictly on matured June–July data before shipping this to production.
- Every record comes from one telecom circle ('UPW') over less than three months in 2016, so seasonal and regional behavior is untested.
- Data_Description.xlsx flags ambiguous definitions for *rental30/90* and *fr_ma_rech30/90*; confirm how upstream ETL computes them.
- Repeat subscribers (*msisdn*) appear across multiple rows. A subscriber-grouped or out-of-time split is still needed to measure cold-start borrower accuracy separately, and rejected applicants aren't observed.

### Next Steps

- Audit the August 2016 label gap with data engineering and rerun training without calendar-month features.
- Add out-of-time validation (train June, test July) plus a GroupKFold check on *msisdn*.
- Test isotonic or Platt calibration on a separate holdout slice, and try blending XGBoost + LightGBM.
- Attach per-prediction SHAP reason codes so decline messages explain the main driver (like low recent recharge count).
- Serve **outputs/best_model.joblib** behind a scoring endpoint and monitor weekly PSI, calibration drift, and actual default rates.
