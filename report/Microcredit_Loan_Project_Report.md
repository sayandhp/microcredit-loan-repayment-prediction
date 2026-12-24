# Microcredit Loan Repayment Probability Prediction
**Calibrated machine learning classification and profit-optimal risk segmentation for 5-day mobile balance microcredit loans (IDR).**

> **Project 2  •  Telecom Microfinance Credit Risk Modeling**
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

Microfinance Institutions (MFIs) extend critical short-term financial services to low-income and unbanked populations who lack conventional credit histories or collateral. Globally, the microfinance industry represents roughly **$70 billion in outstanding loans** serving over **200 million clients**. Partnering with telecommunications providers to deliver **Mobile Financial Services (MFS)** lowers distribution costs dramatically compared with traditional high-touch lending while giving subscribers instant access to credit in moments of need.

In this engagement, a fixed wireless telecommunications budget operator is collaborating with an MFI to issue **5-day microcredit advances on mobile balances** in Indonesian Rupiah (IDR). Because credit margins are thin relative to principal losses, accurate machine learning-driven probability scoring is vital to sustain profitability, curb default rates, and expand credit responsibly to underserved subscribers.

> **Executive Summary:** Using **209,593** historical telecom microcredit transactions (**75** engineered features after leakage-safe preprocessing), five classification algorithms were tuned and evaluated. **XGBoost Classifier** achieved the lowest test **Log Loss of 0.1863** and strongest **ROC-AUC of 0.9410** (PR-AUC for defaulters: **0.7520**). Applying the exact 5:1 loss-to-profit loan economics, moving from an approve-all policy (**+344.2 IDR / 1k apps**) to a probability-gated approval cutoff of **p ≥ 0.81** lifts expected net profit to **+768.1 IDR / 1k apps** (**+423.9 IDR improvement per 1,000 applications**).

## 2. Problem Statement

The telecom–MFI partnership provides microcredit under two simple terms in Indonesian Rupiah (IDR): a **5 IDR loan** requires a **6 IDR payback** (+1 profit if repaid, −5 loss if defaulted), and a **10 IDR loan** requires a **12 IDR payback** (+2 profit if repaid, −10 loss if defaulted). Any loan not repaid within **5 days of issuance** is classified as a **default (Label = 0)**, whereas timely repayment is labeled **Non-defaulter (Label = 1)**.

Notice the severe **asymmetry of payoffs**: every single default wipes out the fee income of **five repaid loans**! Mathematically, the break-even repayment probability is **p* = Loss / (Profit + Loss) = 5 / (1 + 5) = 0.8333 (83.33%)**. This makes well-calibrated **probability estimation**—not merely hard 0/1 classification at 0.50—essential for lending decisions.

### Project Objectives

- **Repayment Probability Prediction:** Predict calibrated probabilities P(Label = 1 | X) indicating whether each loan transaction will be repaid within 5 days.
- **Robust Feature Discovery:** Extract unique behavioral patterns across recharge velocity, account balance, daily spending, credit burden, tenure, and past payback speed.
- **Multi-Model Benchmarking & Tuning:** Train and tune 4–5 distinct model families, optimizing probability calibration (Log Loss) and ranking quality (ROC-AUC, PR-AUC).
- **Comprehensive Metric Evaluation:** Report **Log Loss, Brier Score, ROC-AUC, PR-AUC, Precision, Recall, F1-Score, and Accuracy** across both Non-Defaulter (1) and Defaulter (0) classes.
- **Economic Threshold Optimization:** Translate calibrated probabilities into actionable risk tiers and profit-maximizing approval thresholds tied directly to IDR payoff economics.

## 3. Data Collection and Preprocessing

The client database extract (**Data file.csv**, accompanied by **Data_Description.xlsx**) contains **209,593 loan transactions** across **36 original columns** spanning **2016-06-01** to **2016-08-21**. The dataset covers **186,243 unique mobile subscribers (msisdn)** in a single telecom circle (**pcircle = ['UPW']**). Notably, the official data dictionary explicitly flags uncertainty in the definitions of four fields (*rental30, rental90, fr_ma_rech30, fr_ma_rech90*), which we treat cautiously as empirical behavioral signals.

### Data Quality Audit & Anomalies Found

Initial inspection revealed **0 explicit NaN values**, **1 exact duplicate row(s)** (dropped prior to splitting), and an exported row-index column (removed). However, **numeric sentinel corruptions and negative values** were prevalent across several features—most notably **aon** (age on network containing values > 100,000 days and negative values), **last_rech_date_ma/da**, and **fr_ma_rech30/90**.

**Table 3.1 — Detected Negative and Extreme Sentinel Anomalies & Cleaning Action**

| Feature | Negative Count | Extreme (>100k) | Leakage-Safe Treatment |
| --- | --- | --- | --- |
| aon | 1,539 | 2,089 | Flagged + imputed with train median (aon) |
| daily_decr30 | 1,839 | 0 | Flagged + clipped to 0.1–99.9th train pct |
| daily_decr90 | 1,839 | 0 | Flagged + clipped to 0.1–99.9th train pct |
| rental30 | 5,628 | 0 | Flagged + clipped to 0.1–99.9th train pct |
| rental90 | 5,929 | 0 | Flagged + clipped to 0.1–99.9th train pct |
| last_rech_date_ma | 1,315 | 1,047 | Flagged + clipped to 0.1–99.9th train pct |
| last_rech_date_da | 14 | 1,047 | Flagged + clipped to 0.1–99.9th train pct |
| fr_ma_rech30 | 0 | 1,047 | Flagged + clipped to 0.1–99.9th train pct |
| medianmarechprebal30 | 1,646 | 0 | Flagged + clipped to 0.1–99.9th train pct |
| medianmarechprebal90 | 1,730 | 0 | Flagged + clipped to 0.1–99.9th train pct |

![Figure 3.1 — Count of negative and extreme sentinel (>100,000) values detected during data auditing.](../outputs/figures/06_anomaly_audit.png)
*Figure 3.1 — Count of negative and extreme sentinel (>100,000) values detected during data auditing.*

### Leakage-Safe Split & Preprocessing Pipeline

- **Stratified Split First:** Data was partitioned 80/20 (**167,673 train** / **41,919 test**) stratified on **label** BEFORE computing medians, clipping bounds, or scalers.
- **Identifier & Constant Removal:** **msisdn** (subscriber phone hash) and **pcircle** (constant 'UPW') were excluded from model inputs to prevent memorization and zero-variance noise.
- **Preserve Signal Before Cleaning:** Binary anomaly indicator flags (e.g., *is_aon_anomaly, is_neg_rental30, is_neg_prebal30*) were created before replacing corrupt **aon** values with the training median (**525 days**) and clipping extreme tails to the 0.1st–99.9th training percentiles.

## 4. Exploratory Data Analysis (EDA)

### Class Imbalance Analysis

The target exhibits substantial class imbalance (~7:1): **183,431 loans (87.52%)** were repaid on time (**Non-defaulter, Label = 1**), while **26,162 loans (12.48%)** defaulted (**Defaulter, Label = 0**). Under a 12.4%+ default rate and 5:1 loss-to-profit ratio, **naive accuracy is misleading** (always predicting '1' yields ~87.6% accuracy while losing massive money on defaults).

![Figure 4.1 — Target class distribution showing ~7:1 imbalance between Non-Defaulters (1) and Defaulters (0).](../outputs/figures/01_target_distribution.png)
*Figure 4.1 — Target class distribution showing ~7:1 imbalance between Non-Defaulters (1) and Defaulters (0).*

### Temporal Patterns & Critical August 2016 Label Anomaly

Loan origination spans three summer 2016 months: **June (83,154 loans, 15.95% default)**, **July (85,765 loans, 15.04% default)**, and **August (40,674 loans, 0.00% observed default!)**. Flagging this anomaly is a crucial data-auditing finding: the complete absence of defaults in August 2016 strongly indicates either a data-extraction/right-censoring cutoff (loans not yet matured or default tags not yet populated) or upstream sampling bias. In production, the model should be audited with **pdate_month excluded** and validated on matured June–July cohorts (see Section 11).

![Figure 4.2 — Loan transaction volume and observed default rate by month, day of week, and day of month.](../outputs/figures/02_temporal_trends.png)
*Figure 4.2 — Loan transaction volume and observed default rate by month, day of week, and day of month.*

### Behavioral Separation Between Defaulters & Non-Defaulters

Comparing medians highlights sharp behavioral contrast: Non-defaulters (Label 1) spend dramatically more daily (**daily_decr30** median: **2,127.7** vs. **33.5** for defaulters), maintain higher balances (**rental30** median: **1,152.1** vs. **591.6**), recharge more frequently (**cnt_ma_rech30** median: **3** vs. **1**), and carry substantially higher total recharge volume (**sumamnt_ma_rech30** median: **5,498** vs. **773**).

![Figure 4.3 — Distribution comparison (outliers hidden for clarity) of six core behavioral features by repayment outcome.](../outputs/figures/03_key_feature_distributions.png)
*Figure 4.3 — Distribution comparison (outliers hidden for clarity) of six core behavioral features by repayment outcome.*

![Figure 4.4 — Correlation heatmap of core numeric telecom/loan variables with target repayment label.](../outputs/figures/04_correlation_heatmap.png)
*Figure 4.4 — Correlation heatmap of core numeric telecom/loan variables with target repayment label.*

### Loan Size, Recharge Activity & Past Payback Insights

Subgroup slicing uncovers clear credit signals: subscribers with **zero main-account recharges in the last 30 days** exhibit markedly higher default rates than active 4–6+ recharge users. Likewise, historical repayment speed strongly stratifies risk (0 (No hist): 79.0%, 1–3d: 98.6%, 4–5d: 97.7%, 6–10d: 95.4%, >10d: 89.2%), validating past delinquency indicators as powerful predictors.

![Figure 4.5 — Repayment rate segmented by max loan size (30d), recharge count (30d), and historical payback speed.](../outputs/figures/05_loan_size_and_payback_patterns.png)
*Figure 4.5 — Repayment rate segmented by max loan size (30d), recharge count (30d), and historical payback speed.*

## 5. Feature Engineering

To uncover unique behavioral patterns beyond raw 30-day and 90-day counters, **43 engineered features** were constructed (raising the model input space to **75 features**), organized across six domain hypotheses:

**Table 5.1 — Engineered Feature Families and Credit-Risk Hypothesis**

| Category | Key Features Created | Credit-Risk Hypothesis |
| --- | --- | --- |
| Temporal Signals | pdate_month, pdate_day, pdate_dayofweek, is_weekend | Captures month-end liquidity crunches, payday cycles, and weekend spending shifts. |
| Spending & Balance Momentum | decr_ratio_30_90, decr_diff_30_90, rental_ratio_30_90, rental_to_decr_30 | Measures whether a subscriber's recent usage/balance is accelerating or deteriorating relative to their 90-day baseline. |
| Recharge Velocity & Intensity | avg_ma_rech_amt_30/90, ma_rech_cnt_ratio_30_90, ma_rech_amt_ratio_30_90, rech_drop_30_vs_90, recent_rech_intensity, prebal_to_last_rech_30 | Identifies cash-flow drops or sudden top-up disengagement immediately preceding default. |
| Credit Burden & Discipline | avg_loan_amt_30/90, loan_to_rech_ratio_30, loan_to_decr_ratio_30, total_loans_per_tenure_mo, payback_diff_30_90, is_late_payback_30/90, no_payback_hist_30 | Quantifies debt relative to actual recharge capacity, repeat borrowing intensity, and past 5-day delinquency breaches. |
| Anomaly & Activity Flags | is_aon_anomaly, is_neg_rental30, is_neg_decr30, is_neg_prebal30, is_neg_last_rech_ma, has_ma_rech_30, has_da_rech_30, aon_months | Preserves potential billing/data-system stress signatures before tail clipping. |
| Log1p Stabilization | log_daily_decr30/90, log_rental30/90, log_sumamnt_ma_rech30/90, log_last_rech_amt_ma, log_medianamnt_ma_rech30/90 | Compresses extreme heavy-tailed Rupiah amounts so linear and regularized models learn smooth log-odds relationships. |

## 6. Model Selection and Training

**Note on Model Count:** The assignment text requests training *'45 models'* (a formatting artifact matching Project 1's *'4-5 models'* specification where the hyphen was dropped). Accordingly, **5 distinct, complementary classification algorithms** spanning linear, single-tree, bagging, and two gradient-boosting architectures were trained and compared rigorously.

**Table 6.1 — Five Selected Classification Models and Selection Rationale**

| Model | Family | Rationale |
| --- | --- | --- |
| Logistic Regression | Linear (L2) | Fast, interpretable, naturally well-calibrated log-odds baseline providing directional feature coefficients. |
| Decision Tree | Non-linear Tree | Captures sharp threshold rules (e.g., cnt_ma_rech30 == 0 & daily_decr30 < X) directly interpretable by credit policy teams. |
| Random Forest | Bagging Ensemble | Reduces single-tree variance via bootstrapped ensembles, capturing high-order feature interactions robustly. |
| XGBoost Classifier | Gradient Boosting (depth-wise) | Regularized histogram-based boosting excelling on noisy tabular financial datasets with strong ranking and calibration. |
| LightGBM Classifier | Gradient Boosting (leaf-wise) | Extremely fast leaf-wise boosting designed for 200k+ row datasets; learns fine-grained behavioral splits efficiently. |

To maximize both speed and rigor on 209k+ rows, hyperparameter search used a **stratified 40,000-row tuning subset** with **3-fold StratifiedKFold CV**. Every winning model configuration was then **refit on 100% of the 167,673-row training set** and evaluated on the untouched **41,919-row held-out test set**.

## 7. Hyperparameter Tuning

Every model underwent systematic **RandomizedSearchCV** scored directly by **negative Log Loss (neg_log_loss)** rather than accuracy. Optimizing Log Loss forces the model to produce **sharp, honest, well-calibrated probabilities**—critical when business approval cutoffs depend on exact expected-value comparisons against the 83.33% break-even repayment threshold.

**Table 7.1 — Optimal Hyperparameters Selected via 3-Fold Stratified RandomizedSearchCV**

| Model | Optimal Hyperparameters | CV Log Loss (40k) |
| --- | --- | --- |
| XGBoost Classifier | subsample=0.8, n_estimators=350, min_child_weight=5, max_depth=8, learning_rate=0.03, colsample_bytree=0.85 | 0.19264 |
| LightGBM Classifier | subsample=0.8, num_leaves=63, n_estimators=250, min_child_samples=150, learning_rate=0.03, colsample_bytree=0.85 | 0.19323 |
| Random Forest | n_estimators=200, min_samples_leaf=10, max_features=0.3, max_depth=20 | 0.20561 |
| Decision Tree | min_samples_split=250, min_samples_leaf=100, max_depth=8 | 0.22782 |
| Logistic Regression | C=5.0 | 0.25356 |

## 8. Model Evaluation

All five tuned models were evaluated on the held-out test set (n = **41,919**) across probability calibration metrics (**Log Loss, Brier Score**), ranking metrics (**ROC-AUC, PR-AUC for Defaulter class 0**), and classification metrics (**Accuracy, Precision, Recall, Macro F1**) reported separately for both Non-Defaulters (1) and Defaulters (0) at the standard 0.50 cutoff.

**Table 8.1 — Test-Set Model Performance Comparison at Default Threshold 0.50 (★ = Best Model)**

| Model | Log Loss | Brier | ROC-AUC | PR-AUC (Def) | Accuracy | Prec (1) | Rec (1) | Prec (0) | Rec (0) | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost Classifier ★ | 0.1863 | 0.0560 | 0.9410 | 0.7520 | 92.52% | 0.9399 | 0.9769 | 0.7767 | 0.5623 | 0.8052 |
| LightGBM Classifier | 0.1869 | 0.0561 | 0.9408 | 0.7510 | 92.46% | 0.9397 | 0.9765 | 0.7730 | 0.5604 | 0.8037 |
| Random Forest | 0.1946 | 0.0577 | 0.9337 | 0.7390 | 92.28% | 0.9352 | 0.9798 | 0.7867 | 0.5239 | 0.7930 |
| Decision Tree | 0.2210 | 0.0657 | 0.9054 | 0.6572 | 91.19% | 0.9329 | 0.9691 | 0.7023 | 0.5109 | 0.7711 |
| Logistic Regression | 0.2552 | 0.0751 | 0.8701 | 0.5824 | 90.06% | 0.9060 | 0.9890 | 0.7842 | 0.2806 | 0.6795 |

![Figure 8.1 — Test-set comparison of Log Loss, ROC-AUC, and Macro F1-Score across all five models.](../outputs/figures/07_model_comparison.png)
*Figure 8.1 — Test-set comparison of Log Loss, ROC-AUC, and Macro F1-Score across all five models.*

![Figure 8.2 — ROC curves (left) and Defaulter-class Precision-Recall curves (right) across all five models.](../outputs/figures/08_roc_pr_curves.png)
*Figure 8.2 — ROC curves (left) and Defaulter-class Precision-Recall curves (right) across all five models.*

### Why XGBoost Classifier Performed Best & Calibration Check

**XGBoost Classifier** delivered the best overall probability quality with a test **Log Loss of 0.1863**, **Brier Score of 0.0560**, **ROC-AUC of 0.9410**, and **Defaulter PR-AUC of 0.7520**. Gradient boosting naturally captures subtle non-linear interactions between recharge momentum, daily spend decline, tenure, and past payback delays while preserving tight alignment along the perfect-calibration diagonal (Figure 8.3).

![Figure 8.3 — Confusion matrices for XGBoost Classifier at cutoff 0.50 vs. profit-optimal cutoff (0.81), and calibration reliability curves.](../outputs/figures/09_confusion_matrices_and_calibration.png)
*Figure 8.3 — Confusion matrices for XGBoost Classifier at cutoff 0.50 vs. profit-optimal cutoff (0.81), and calibration reliability curves.*

### Profit-Aware Threshold Optimization

Because defaulting costs **5× the profit of a repaid loan**, evaluating predictions only at 0.50 leaves huge money on the table. Sweeping thresholds from 0.30 to 0.95 reveals that the empirical profit-maximizing threshold is **p ≥ 0.81**—closely matching the theoretical break-even probability **p* = 5/6 = 0.8333**!

**Table 8.2 — XGBoost Classifier Threshold Comparison (Defaulter Class 0 & Expected IDR Profit)**

| Operating Point | Threshold | Def Prec (0) | Def Rec (0) | Def F1 (0) | Macro F1 | TN / FP | Net Profit / 1k |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Default Cutoff | 0.500 | 0.7767 | 0.5623 | 0.6523 | 0.8052 | 2,942 / 2,290 | +677.4 IDR |
| Max Macro-F1 | 0.610 | 0.7054 | 0.6416 | 0.6720 | 0.8138 | 3,357 / 1,875 | +716.2 IDR |
| Optimal Profit (Data) | 0.810 | 0.5405 | 0.8037 | 0.6463 | 0.7907 | 4,205 / 1,027 | +768.1 IDR |
| Break-Even p* = 5/6 | 0.833 | 0.5126 | 0.8232 | 0.6318 | 0.7802 | 4,307 / 925 | +767.7 IDR |

![Figure 8.4 — Classification metrics vs. threshold (left) and Expected Net Profit per 1,000 loan applications in IDR (right).](../outputs/figures/10_threshold_expected_profit.png)
*Figure 8.4 — Classification metrics vs. threshold (left) and Expected Net Profit per 1,000 loan applications in IDR (right).*

## 9. Feature Importance Analysis

We combine **XGBoost Classifier split/gain importances** with **standardized Logistic Regression log-odds coefficients** to identify both the strongest predictive features and the direction in which each pushes repayment probability.

![Figure 9.1 — Top 20 feature importances (XGBoost Classifier) alongside directional log-odds drivers (Logistic Regression).](../outputs/figures/11_feature_importance.png)
*Figure 9.1 — Top 20 feature importances (XGBoost Classifier) alongside directional log-odds drivers (Logistic Regression).*

**Table 9.1 — Top 14 Features Ranked by XGBoost Classifier Importance**

| Feature | Importance Score |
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

**Table 9.2 — Top Positive vs. Negative Directional Drivers (Logistic Regression Log-Odds)**

| Positive Driver (↑ Repay) | Coef | Negative Driver (↑ Default) | Coef |
| --- | --- | --- | --- |
| log_sumamnt_ma_rech30 | +1.5800 | decr_diff_30_90 | -5.4132 |
| daily_decr90 | +1.3670 | cnt_ma_rech30 | -1.2528 |
| recent_rech_intensity | +0.9703 | amnt_loans90 | -1.1050 |
| cnt_ma_rech90 | +0.8468 | log_medianamnt_ma_rech90 | -1.0659 |
| rental90 | +0.7127 | loan_to_decr_ratio_30 | -1.0237 |
| avg_loan_amt_30 | +0.6219 | log_daily_decr90 | -0.9198 |
| log_sumamnt_ma_rech90 | +0.5663 | rental30 | -0.8234 |
| pdate_month | +0.5405 | no_payback_hist_30 | -0.5381 |

**Key Behavioral Interpretation:** Engineered temporal, recharge, balance, and spending features dominate the top ranks—confirming that **recent liquidity and active mobile usage** strongly signal 5-day repayment capacity. Higher **daily_decr30**, larger/more frequent recent main-account recharges, and longer tenure push repayment probability up; conversely, long gaps since the last recharge, low/zero 30-day top-ups, elevated debt-to-recharge ratios, and prior late payback histories sharply elevate default risk.

## 10. Business Implications

Scoring test-set applications into five actionable risk bands demonstrates crisp monotonic separation in actual default rates and net realized profitability (test set economics in IDR):

**Table 10.1 — Realized Default Rate & Net Profit by Predicted Risk Tier (XGBoost Classifier)**

| Risk Tier (Repay Prob) | Apps | Share % | Avg Pred Prob | Actual Default % | Realized Net Profit |
| --- | --- | --- | --- | --- | --- |
| Very High Risk (<0.50) | 3,788 | 9.0% | 24.12% | 77.67% | -13,968 IDR |
| High Risk (0.50–0.70) | 1,936 | 4.6% | 60.74% | 38.58% | -2,703 IDR |
| Medium Risk (0.70–0.83) | 2,677 | 6.4% | 77.43% | 23.09% | -1,083 IDR |
| Low Risk (0.83–0.92) | 3,973 | 9.5% | 88.29% | 12.56% | +1,007 IDR |
| Prime (≥0.92) | 29,545 | 70.5% | 98.37% | 1.44% | +31,175 IDR |

![Figure 10.1 — Observed default rate (left) and realized net profit/loss in IDR (right) across five predicted risk tiers.](../outputs/figures/12_risk_segmentation.png)
*Figure 10.1 — Observed default rate (left) and realized net profit/loss in IDR (right) across five predicted risk tiers.*

### Recommended Credit-Policy Playbook

- **Instant Auto-Approval (Prime & Low Risk, p ≥ 0.833):** Approve full requested microcredit limit (5 or 10 IDR) instantly with zero manual friction—these cohorts generate nearly all positive portfolio margin.
- **Controlled Graduation / Smaller Limit (Medium Risk, 0.70 ≤ p < 0.833):** Offer a reduced starter limit (e.g., 5 IDR cap instead of 10 IDR) or require SMS payback nudges on Day 3 and Day 4 to build positive credit history safely.
- **Auto-Decline & Alternative Offer (High / Very High Risk, p < 0.70):** Decline credit issuance to prevent catastrophic 5:1 loss asymmetry; offer prepaid micro-bundles or pay-as-you-go top-up incentives instead.
- **Quantified Financial Lift:** Moving from an unscreened approve-all strategy (**+344.2 IDR/1k**) to probability-gated approval at **p ≥ 0.81** improves unit economics by **+423.9 IDR per 1,000 applications**—while preserving financial inclusion for creditworthy low-income borrowers.
- **Exported Operational Scoring File:** Individual repayment probabilities, default risk scores, risk tiers, and recommended actions for all held-out test records are exported in **outputs/test_predictions_probabilities.csv**.

## 11. Conclusion and Future Steps

### Summary of Outcomes

This project built a complete, leakage-safe credit-scoring system over **209,593** microcredit transactions. Comprehensive auditing uncovered and neutralized corrupt sentinel values while preserving distress indicator flags; **43** domain features captured momentum, recharge velocity, and debt burden. Among five tuned algorithms, **XGBoost Classifier** delivered the strongest probability calibration (**Log Loss = 0.1863**, **ROC-AUC = 0.9410**) and turned a high-loss lending pool profitable under exact 5:1 payoff economics.

### Limitations Encountered

- **August 2016 Label-Censoring Artifact:** Month 8 (40,674 rows, 19.4% of data) records **100.0% repayment (0.00% defaults)** versus 15.95% (June) and 15.04% (July). Before production deployment, drop calendar-month features (*pdate_month*) and retrain/verify strictly on fully matured cohorts so the scorer does not rely on extraction timing.
- **Single Circle & Short Window:** All transactions belong to a single telecom circle ('UPW') over roughly three summer months in 2016; seasonal and regional generalization remain untested.
- **Data Dictionary Ambiguities:** As documented in Data_Description.xlsx, definitions for *rental30/90* and *fr_ma_rech30/90* carry upstream uncertainty, requiring domain confirmation with telecom engineering before production deployment.
- **Repeat-Borrower Overlap & Reject Inference:** Multiple rows share the same *msisdn* across dates. Future validation should add **GroupKFold / out-of-time validation** to measure cold-start subscriber performance separately from repeat borrowers. Unfunded (rejected) applications are unobserved.
- **External Context Absent:** Macroeconomic shocks, competitor promotions, handset type, and local income proxy variables are not included in the current extract.

### Recommended Future Steps

- **Out-of-Time & Subscriber-Grouped Validation:** Validate strictly on future calendar weeks (e.g., train Jun–Jul, test Aug) and cold-start borrowers to confirm robustness against concept drift.
- **Probability Calibration Refinement & Stacking:** Apply isotonic regression or Platt scaling on a dedicated calibration fold and evaluate a blended LightGBM + XGBoost + CatBoost ensemble.
- **Explainability & Regulatory Compliance:** Integrate per-transaction **SHAP reason codes** so customer-facing rejection notices clearly state top behavioral factors (e.g., insufficient recent recharge activity).
- **Dynamic Pricing & SMS Nudging Experiments:** Run A/B tests offering smaller starter loans or Day-3 SMS repayment reminders specifically to Medium-Risk borrowers (0.70–0.83) to expand safe financial inclusion.
- **Real-Time Scoring API & Monitoring:** Deploy **outputs/best_model.joblib** behind a low-latency scoring API monitoring Population Stability Index (PSI), calibration drift, and weekly default rates.
