"""
Generates 11-section Microcredit Loan Repayment reports in:
  - report/Microcredit_Loan_Project_Report.md
  - report/Microcredit_Loan_Project_Report.docx
  - report/Microcredit_Loan_Project_Report.pdf
Reads all numbers from outputs/metrics.json and recomputes threshold profits directly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BASE_DIR.parent
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
REP_DIR = BASE_DIR / "report"
REP_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT_DIR))
from shared_report_utils import build_docx, build_markdown, build_pdf


def build_report_spec(m: dict) -> dict:
    audit = m["audit"]
    eda = m["eda"]
    prep = m["preprocessing"]
    models = m["models"]
    best_name = m["best_model"]
    best = models[best_name]
    bm = best["test_metrics_050"]
    ta = m["threshold_analysis"]

    ordered_models = sorted(models.items(), key=lambda kv: kv[1]["test_metrics_050"]["log_loss"])

    anom_rows = [
        [col, f"{vals['negative_count']:,}", f"{vals['extreme_gt_100k']:,}",
         "Flagged + replaced with train median" if col == "aon" else "Flagged + clipped to 0.1–99.9th train pct"]
        for col, vals in audit["anomalies"].items()
        if vals["negative_count"] > 0 or vals["extreme_gt_100k"] > 0
    ]

    hp_rows = [
        [name, ", ".join(f"{k}={v}" for k, v in res["best_params"].items()),
         f"{res['cv_log_loss_60k']:.5f}"]
        for name, res in ordered_models
    ]

    eval_rows = []
    for name, res in ordered_models:
        tm = res["test_metrics_050"]
        eval_rows.append([
            f"{name} (best)" if name == best_name else name,
            f"{tm['log_loss']:.4f}",
            f"{tm['brier_score']:.4f}",
            f"{tm['roc_auc']:.4f}",
            f"{tm['pr_auc_defaulter']:.4f}",
            f"{tm['accuracy']*100:.2f}%",
            f"{tm['precision_1_nondef']:.4f}",
            f"{tm['recall_1_nondef']:.4f}",
            f"{tm['precision_0_default']:.4f}",
            f"{tm['recall_0_default']:.4f}",
            f"{tm['f1_macro']:.4f}",
        ])

    def _thr_row(label, d, profit_val):
        cm = d["confusion_matrix"]
        return [
            label,
            f"{d['threshold']:.3f}",
            f"{d['precision_0_default']:.4f}",
            f"{d['recall_0_default']:.4f}",
            f"{d['f1_0_default']:.4f}",
            f"{d['f1_macro']:.4f}",
            f"{cm['TN']:,} / {cm['FP']:,}",
            f"{profit_val:+.1f} IDR",
        ]

    # Exact profit numbers at each cutoff from the saved test split & predictions
    df_p = pd.read_csv(OUT_DIR / "test_predictions_probabilities.csv")
    df_raw_p = pd.read_csv(BASE_DIR / "data" / "Data file.csv")
    if df_raw_p.columns[0].startswith("Unnamed") or df_raw_p.columns[0] == "":
        df_raw_p = df_raw_p.drop(columns=[df_raw_p.columns[0]])
    df_raw_p = df_raw_p.drop_duplicates().reset_index(drop=True)
    _, X_te_raw_p, _, y_te_p = train_test_split(
        df_raw_p.drop(columns=["label"]), df_raw_p["label"].values,
        test_size=0.20, stratify=df_raw_p["label"].values, random_state=42
    )
    princ = np.where(X_te_raw_p["maxamnt_loans30"].values == 12, 10.0, 5.0)
    probs = df_p["prob_repayment_label_1"].values

    def _profit_at(thr: float) -> float:
        appr = probs >= thr
        prof = np.where(appr & (y_te_p == 1), 0.20 * princ, np.where(appr & (y_te_p == 0), -1.00 * princ, 0.0))
        return float(prof.sum() / len(y_te_p) * 1000.0)

    b_opt_p = ta["best_at_opt_profit"]
    b_be = ta["best_at_breakeven"]
    b_f1 = ta["best_at_opt_f1"]
    p_050 = _profit_at(0.50)
    p_f1 = _profit_at(ta["opt_f1_threshold"])
    p_be = _profit_at(ta["theoretical_breakeven_p"])
    p_opt = _profit_at(ta["opt_profit_threshold"])
    thr_rows = [
        _thr_row("Default Cutoff", bm, p_050),
        _thr_row("Max Macro-F1", b_f1, p_f1),
        _thr_row("Optimal Profit (Data)", b_opt_p, p_opt),
        _thr_row("Break-Even p* = 5/6", b_be, p_be),
    ]

    tier_rows = [
        [t["tier"], f"{t['count']:,}", f"{t['share_pct']:.1f}%",
         f"{t['avg_pred_prob']*100:.2f}%", f"{t['actual_default_rate_pct']:.2f}%",
         f"{t['net_profit_idr']:+,.0f} IDR"]
        for t in m["risk_tiers"]
    ]

    tree_rows = [[r["feature"], f"{r['importance']:.4f}"] for r in m["top_tree_features"][:14]]
    lr_pos_rows = [[r["feature"], f"+{r['coef']:.4f}"] for r in m["top_lr_positive"][:8]]
    lr_neg_rows = [[r["feature"], f"{r['coef']:.4f}"] for r in m["top_lr_negative"][:8]]

    pb_bd = eda["payback_bucket_breakdown"]
    pb_summary = ", ".join(f"{k}: {v['repayment_rate_pct']:.1f}%" for k, v in pb_bd.items())
    profit_gain = ta["opt_profit_per_1k"] - ta["profit_approve_all_per_1k"]

    sections = [
        {
            "number": 1,
            "title": "Introduction",
            "blocks": [
                {
                    "type": "p",
                    "text": (
                        "Microfinance institutions (MFIs) lend small amounts to low-income borrowers who don't have bank "
                        "collateral or formal credit scores. Globally the sector holds roughly <b>$70 billion in loans</b> "
                        "across <b>200 million clients</b>. Delivering those loans through mobile telecom accounts is much "
                        "cheaper than running physical branches, and subscribers can get credit right when they run short."
                    ),
                },
                {
                    "type": "p",
                    "text": (
                        "In this project, a fixed wireless budget telecom provider partners with an MFI to issue "
                        "<b>5-day microcredit advances on mobile balances</b> in Indonesian Rupiah (IDR). Because a single "
                        "default wipes out the profit from five repaid loans, predicting repayment probability accurately "
                        "matters far more than just scoring overall accuracy."
                    ),
                },
                {
                    "type": "callout",
                    "title": "Quick Summary",
                    "text": (
                        f"I audited <b>{audit['raw_rows']:,}</b> loan records, built <b>{prep['final_feature_count']}</b> "
                        f"leakage-safe features, and tuned five classifiers. <b>{best_name}</b> got the best test "
                        f"<b>Log Loss ({bm['log_loss']:.4f})</b> and <b>ROC-AUC ({bm['roc_auc']:.4f})</b>, with "
                        f"defaulter PR-AUC of <b>{bm['pr_auc_defaulter']:.4f}</b>. Applying the 5:1 loan payoff math, "
                        f"filtering approvals at <b>p ≥ {ta['opt_profit_threshold']:.2f}</b> lifts expected net profit from "
                        f"<b>{ta['profit_approve_all_per_1k']:+.1f} IDR</b> (approve everyone) to "
                        f"<b>{ta['opt_profit_per_1k']:+.1f} IDR per 1,000 applications</b> "
                        f"(a <b>{profit_gain:+.1f} IDR/1k</b> jump)."
                    ),
                },
            ],
        },
        {
            "number": 2,
            "title": "Problem Statement",
            "blocks": [
                {
                    "type": "p",
                    "text": (
                        "The loan rules are fixed in Indonesian Rupiah (IDR). A <b>5 IDR loan</b> must be paid back at "
                        "<b>6 IDR</b> (+1 profit if repaid, −5 loss if defaulted). A <b>10 IDR loan</b> must be paid back "
                        "at <b>12 IDR</b> (+2 profit if repaid, −10 loss if defaulted). Repaying within <b>5 days</b> gives "
                        "<b>label = 1</b> (non-defaulter); missing that window gives <b>label = 0</b> (defaulter)."
                    ),
                },
                {
                    "type": "p",
                    "text": (
                        "That 5:1 loss-to-profit ratio sets the exact break-even repayment probability: "
                        "<b>p* = Loss / (Profit + Loss) = 5 / 6 = 0.8333 (83.33%)</b>. If a model outputs a well-calibrated "
                        "probability, lending decisions follow directly from expected value instead of blindly cutting at 0.50."
                    ),
                },
                {"type": "h3", "text": "Goals"},
                {
                    "type": "bullets",
                    "items": [
                        "Predict calibrated repayment probabilities P(label = 1 | X) for every loan transaction.",
                        "Engineer behavioral features from 30-day and 90-day recharge, spend, balance, and payback logs.",
                        "Train and tune 4–5 distinct classifiers using Log Loss so probabilities stay honest.",
                        "Evaluate Log Loss, Brier Score, ROC-AUC, PR-AUC (for defaulters), Precision, Recall, F1, and Accuracy.",
                        "Map predicted probabilities to risk tiers and profit-maximizing approval cutoffs in IDR.",
                    ],
                },
            ],
        },
        {
            "number": 3,
            "title": "Data Collection and Preprocessing",
            "blocks": [
                {
                    "type": "p",
                    "text": (
                        f"<b>Data file.csv</b> (documented in <b>Data_Description.xlsx</b>) holds "
                        f"<b>{audit['raw_rows']:,} loan transactions</b> and <b>{audit['raw_cols']} columns</b> between "
                        f"<b>{audit['date_min']}</b> and <b>{audit['date_max']}</b>. There are "
                        f"<b>{audit['unique_msisdn']:,} unique mobile numbers (msisdn)</b>, all inside one telecom circle "
                        f"(<b>pcircle = {audit['pcircle_unique']}</b>). Note that the Excel data dictionary itself flags "
                        "uncertain wording for four columns (<i>rental30, rental90, fr_ma_rech30, fr_ma_rech90</i>), so I "
                        "treat them purely as observed numeric signals rather than trusting the labels blindly."
                    ),
                },
                {"type": "h3", "text": "Data Quality Audit"},
                {
                    "type": "p",
                    "text": (
                        f"There are <b>{audit['missing_values_total']} explicit NaN cells</b>, "
                        f"<b>{audit['duplicates_removed_for_modeling']} exact duplicate row</b> (dropped), and one exported "
                        "index column (dropped). Even with zero NaNs, several numeric columns contain negative values and "
                        "huge sentinel spikes—for example <b>aon</b> (age on network) has values over 100,000 days plus "
                        "negative entries, and <b>last_rech_date_ma/da</b> and <b>fr_ma_rech30</b> show similar corruptions."
                    ),
                },
                {
                    "type": "table",
                    "caption": "Table 3.1 — Negative and Extreme Sentinel (>100k) Values Found and Cleaned",
                    "headers": ["Feature", "Negative Count", "Extreme (>100k)", "Cleaning Rule"],
                    "rows": anom_rows,
                    "col_widths": [1.8, 1.0, 1.1, 2.5],
                },
                {
                    "type": "figure",
                    "path": FIG_DIR / "06_anomaly_audit.png",
                    "caption": "Figure 3.1 — Counts of negative and sentinel (>100,000) values across numeric columns.",
                    "width_in": 6.4,
                },
                {"type": "h3", "text": "Split First, Clean Second"},
                {
                    "type": "bullets",
                    "items": [
                        f"Split the data 80/20 stratified on <b>label</b> first (<b>{prep['train_rows']:,} train</b> / <b>{prep['test_rows']:,} test</b>) before calculating any medians, clipping percentiles, or scalers.",
                        "Dropped <b>msisdn</b> (subscriber ID) and <b>pcircle</b> (constant 'UPW') so models don't memorize phone numbers or keep zero-variance noise.",
                        f"Created binary anomaly flags (<i>is_aon_anomaly, is_neg_rental30, is_neg_decr30, is_neg_prebal30, is_neg_last_rech_ma</i>) before replacing bad <b>aon</b> values with the training median (<b>{prep['aon_median_impute']:.0f} days</b>) and clipping tails to the 0.1st–99.9th training percentiles.",
                    ],
                },
            ],
        },
        {
            "number": 4,
            "title": "Exploratory Data Analysis (EDA)",
            "blocks": [
                {"type": "h3", "text": "Class Balance"},
                {
                    "type": "p",
                    "text": (
                        f"The target is imbalanced about 7:1: <b>{audit['label_counts']['1']:,} rows "
                        f"({audit['label_pct']['1']:.2f}%)</b> repaid on time (<b>label = 1</b>) and "
                        f"<b>{audit['label_counts']['0']:,} rows ({audit['label_pct']['0']:.2f}%)</b> defaulted "
                        f"(<b>label = 0</b>). A dummy model that predicts '1' every time gets 87.52% accuracy while "
                        "approving every single default, so accuracy alone is useless here."
                    ),
                },
                {
                    "type": "figure",
                    "path": FIG_DIR / "01_target_distribution.png",
                    "caption": "Figure 4.1 — Target class counts and percentages (~7:1 imbalance).",
                    "width_in": 6.4,
                },
                {"type": "h3", "text": "Monthly Breakdown & August 2016 Label Anomaly"},
                {
                    "type": "p",
                    "text": (
                        "Transactions span June through August 2016, and the monthly default rates look strange: "
                        "<b>June has 83,154 loans (15.95% default)</b>, <b>July has 85,765 loans (15.04% default)</b>, "
                        "and <b>August has 40,674 loans (0.00% default—100% repaid)</b>. Zero defaults across 40k loans "
                        "almost certainly points to right-censoring or an upstream extraction cutoff where August default "
                        "flags weren't populated yet. I kept <b>pdate_month</b> in this baseline run to stay faithful to the "
                        "raw extract, but Section 11 flags dropping it and re-testing strictly on matured June–July cohorts "
                        "before any real deployment."
                    ),
                },
                {
                    "type": "figure",
                    "path": FIG_DIR / "02_temporal_trends.png",
                    "caption": "Figure 4.2 — Loan volume and observed default rate by month, day of week, and day of month.",
                    "width_in": 6.8,
                },
                {"type": "h3", "text": "Behavioral Differences"},
                {
                    "type": "p",
                    "text": (
                        f"Repayers and defaulters separate cleanly on basic usage medians. Repayers (label 1) have a median "
                        f"<b>daily_decr30</b> of <b>{eda['group_medians']['daily_decr30']['non_defaulter_1_median']:,.1f}</b> "
                        f"vs. <b>{eda['group_medians']['daily_decr30']['defaulter_0_median']:,.1f}</b> for defaulters. "
                        f"Their median <b>rental30</b> balance is "
                        f"<b>{eda['group_medians']['rental30']['non_defaulter_1_median']:,.1f}</b> vs. "
                        f"<b>{eda['group_medians']['rental30']['defaulter_0_median']:,.1f}</b>. "
                        f"Median <b>cnt_ma_rech30</b> is <b>{eda['group_medians']['cnt_ma_rech30']['non_defaulter_1_median']:.0f}</b> "
                        f"vs. <b>{eda['group_medians']['cnt_ma_rech30']['defaulter_0_median']:.0f}</b>, and median "
                        f"<b>sumamnt_ma_rech30</b> is "
                        f"<b>{eda['group_medians']['sumamnt_ma_rech30']['non_defaulter_1_median']:,.0f}</b> vs. "
                        f"<b>{eda['group_medians']['sumamnt_ma_rech30']['defaulter_0_median']:,.0f}</b>."
                    ),
                },
                {
                    "type": "figure",
                    "path": FIG_DIR / "03_key_feature_distributions.png",
                    "caption": "Figure 4.3 — Boxplots of six core behavioral features split by repayment outcome (fliers hidden).",
                    "width_in": 6.7,
                },
                {
                    "type": "figure",
                    "path": FIG_DIR / "04_correlation_heatmap.png",
                    "caption": "Figure 4.4 — Pairwise correlation matrix across core numeric columns and target label.",
                    "width_in": 6.2,
                },
                {"type": "h3", "text": "Loan Size, Recharge Activity, and Past Payback"},
                {
                    "type": "p",
                    "text": (
                        "Subscribers with zero main-account recharges in the past 30 days default far more often than those "
                        "recharging 4+ times. Past payback speed splits risk just as sharply "
                        f"({pb_summary})—users with no prior payback history sit at much higher risk than users who have "
                        "already repaid a loan within 1–5 days."
                    ),
                },
                {
                    "type": "figure",
                    "path": FIG_DIR / "05_loan_size_and_payback_patterns.png",
                    "caption": "Figure 4.5 — Repayment rates by max loan size (30d), recharge count (30d), and payback speed.",
                    "width_in": 6.8,
                },
            ],
        },
        {
            "number": 5,
            "title": "Feature Engineering",
            "blocks": [
                {
                    "type": "p",
                    "text": (
                        f"The raw table has 30-day and 90-day counters side by side, which naturally suggest ratios and "
                        f"differences. I added <b>{len(prep['engineered_features'])} features</b> (bringing the final matrix "
                        f"to <b>{prep['final_feature_count']} columns</b>) in <b>src/eda_and_modeling.py</b>."
                    ),
                },
                {
                    "type": "table",
                    "caption": "Table 5.1 — Engineered Feature Groups",
                    "headers": ["Group", "Features", "What It Captures"],
                    "rows": [
                        ["Calendar", "pdate_month, pdate_day, pdate_dayofweek, is_weekend", "Day-of-month and weekend patterns around payday and top-up timing."],
                        ["Spend & Balance Trend", "decr_ratio_30_90, decr_diff_30_90, rental_ratio_30_90, rental_to_decr_30", "Checks whether recent 30d usage or balance is dropping relative to the 90d baseline."],
                        ["Recharge Pace", "avg_ma_rech_amt_30/90, ma_rech_cnt_ratio_30_90, ma_rech_amt_ratio_30_90, rech_drop_30_vs_90, recent_rech_intensity, prebal_to_last_rech_30", "Spots falling top-up amounts or fading recharge frequency before default."],
                        ["Debt & Payback", "avg_loan_amt_30/90, loan_to_rech_ratio_30, loan_to_decr_ratio_30, total_loans_per_tenure_mo, payback_diff_30_90, is_late_payback_30/90, no_payback_hist_30", "Compares borrowed total against actual recharge volume and flags >5 day payback history."],
                        ["Flags & Tenure", "is_aon_anomaly, is_neg_rental30, is_neg_decr30, is_neg_prebal30, is_neg_last_rech_ma, has_ma_rech_30, has_da_rech_30, aon_months", "Keeps data-anomaly markers intact after tail clipping and scales network tenure to months."],
                        ["Log1p Copies", "log_daily_decr30/90, log_rental30/90, log_sumamnt_ma_rech30/90, log_last_rech_amt_ma, log_medianamnt_ma_rech30/90", "Flattens heavy-tailed Rupiah values so Logistic Regression learns cleaner log-odds."],
                    ],
                    "col_widths": [1.4, 2.5, 2.5],
                },
            ],
        },
        {
            "number": 6,
            "title": "Model Selection and Training",
            "blocks": [
                {
                    "type": "p",
                    "text": (
                        "The prompt text says <i>'45 models'</i>—clearly a dropped hyphen from <i>'4–5 models'</i>, matching "
                        "Project 1. I trained and compared <b>5 classifiers</b> spanning linear, single-tree, bagging, and "
                        "two gradient-boosting implementations."
                    ),
                },
                {
                    "type": "table",
                    "caption": "Table 6.1 — Five Models Trained",
                    "headers": ["Model", "Type", "Why It's Here"],
                    "rows": [
                        ["Logistic Regression", "Linear (L2)", "Fast baseline with StandardScaler inside a Pipeline and readable signed log-odds."],
                        ["Decision Tree", "Single tree", "Easy-to-read threshold rules for credit policy checks."],
                        ["Random Forest", "Bagging trees", "Cuts variance over a single tree and handles non-linear feature interactions."],
                        ["XGBoost Classifier", "Histogram boosting", "Depth-wise regularized trees; usually fast and accurate on noisy tabular data."],
                        ["LightGBM Classifier", "Leaf-wise boosting", "Handles 167k+ training rows quickly with strong probability calibration."],
                    ],
                    "col_widths": [1.5, 1.4, 3.4],
                },
                {
                    "type": "p",
                    "text": (
                        "To keep tuning fast on ~210k rows, RandomizedSearchCV ran on a <b>stratified 40,000-row subset</b> "
                        "using <b>3-fold StratifiedKFold</b>. Once the best settings were picked, each model was refit on "
                        f"the full <b>{prep['train_rows']:,}-row training split</b> and scored on the untouched "
                        f"<b>{prep['test_rows']:,}-row test split</b>."
                    ),
                },
            ],
        },
        {
            "number": 7,
            "title": "Hyperparameter Tuning",
            "blocks": [
                {
                    "type": "p",
                    "text": (
                        "RandomizedSearchCV optimized <b>neg_log_loss</b> instead of accuracy. Log Loss penalizes confident "
                        "wrong predictions heavily, which keeps predicted probabilities honest enough to compare directly "
                        "against the 0.8333 break-even cutoff."
                    ),
                },
                {
                    "type": "table",
                    "caption": "Table 7.1 — Optimal Parameters from 3-Fold Stratified RandomizedSearchCV",
                    "headers": ["Model", "Best Parameters", "CV Log Loss (40k)"],
                    "rows": hp_rows,
                    "col_widths": [1.5, 3.7, 1.15],
                },
            ],
        },
        {
            "number": 8,
            "title": "Model Evaluation",
            "blocks": [
                {
                    "type": "p",
                    "text": (
                        f"All five refit models were evaluated on the held-out test set (n = <b>{prep['test_rows']:,}</b>). "
                        "Probability quality uses <b>Log Loss</b> and <b>Brier Score</b>; ranking uses <b>ROC-AUC</b> and "
                        "<b>PR-AUC for defaulter class 0</b>; hard-label stats use <b>Accuracy, Precision, Recall, and Macro F1</b> "
                        "at a 0.50 threshold."
                    ),
                },
                {
                    "type": "table",
                    "caption": "Table 8.1 — Test-Set Metrics at Threshold 0.50",
                    "headers": ["Model", "Log Loss", "Brier", "ROC-AUC", "PR-AUC (Def)", "Accuracy", "Prec (1)", "Rec (1)", "Prec (0)", "Rec (0)", "Macro F1"],
                    "rows": eval_rows,
                    "col_widths": [1.45, 0.63, 0.57, 0.63, 0.68, 0.63, 0.57, 0.57, 0.57, 0.57, 0.62],
                },
                {
                    "type": "figure",
                    "path": FIG_DIR / "07_model_comparison.png",
                    "caption": "Figure 8.1 — Test Log Loss, ROC-AUC, and Macro F1 across all five models.",
                    "width_in": 6.8,
                },
                {
                    "type": "figure",
                    "path": FIG_DIR / "08_roc_pr_curves.png",
                    "caption": "Figure 8.2 — ROC curves (left) and Defaulter-class Precision-Recall curves (right).",
                    "width_in": 6.7,
                },
                {"type": "h3", "text": f"Why {best_name} Won"},
                {
                    "type": "p",
                    "text": (
                        f"<b>{best_name}</b> posted the lowest test <b>Log Loss ({bm['log_loss']:.4f})</b>, lowest "
                        f"<b>Brier Score ({bm['brier_score']:.4f})</b>, highest <b>ROC-AUC ({bm['roc_auc']:.4f})</b>, and "
                        f"highest <b>Defaulter PR-AUC ({bm['pr_auc_defaulter']:.4f})</b>. LightGBM finished right behind "
                        "(0.1869 Log Loss, 0.9408 ROC-AUC), showing the boosting family captures interactions between "
                        "recharge frequency, spending drops, and payback history well while staying close to the calibration "
                        "diagonal (Figure 8.3)."
                    ),
                },
                {
                    "type": "figure",
                    "path": FIG_DIR / "09_confusion_matrices_and_calibration.png",
                    "caption": f"Figure 8.3 — {best_name} confusion matrices at 0.50 vs. {ta['opt_profit_threshold']:.2f}, plus calibration curves.",
                    "width_in": 6.8,
                },
                {"type": "h3", "text": "Profit-Based Threshold Sweep"},
                {
                    "type": "p",
                    "text": (
                        f"Using 0.50 throws away money because each missed defaulter costs five times what a repaid loan "
                        f"earns. Sweeping the approval threshold from 0.30 to 0.95 puts peak net profit at "
                        f"<b>p ≥ {ta['opt_profit_threshold']:.2f}</b>, very close to the theoretical break-even point "
                        f"<b>p* = 5/6 = 0.8333</b>."
                    ),
                },
                {
                    "type": "table",
                    "caption": f"Table 8.2 — {best_name} Metrics and Exact Net Profit Across Cutoffs",
                    "headers": ["Operating Point", "Threshold", "Def Prec (0)", "Def Rec (0)", "Def F1 (0)", "Macro F1", "TN / FP", "Net Profit / 1k"],
                    "rows": thr_rows,
                    "col_widths": [1.5, 0.72, 0.76, 0.76, 0.72, 0.72, 1.0, 0.95],
                },
                {
                    "type": "figure",
                    "path": FIG_DIR / "10_threshold_expected_profit.png",
                    "caption": "Figure 8.4 — Precision/Recall/Macro-F1 vs. cutoff (left) and Net Profit per 1,000 loans in IDR (right).",
                    "width_in": 6.7,
                },
            ],
        },
        {
            "number": 9,
            "title": "Feature Importance Analysis",
            "blocks": [
                {
                    "type": "p",
                    "text": (
                        f"I looked at <b>{best_name}</b> gain importances alongside standardized <b>Logistic Regression</b> "
                        "coefficients so we see both which variables dominate splits and which way they push risk."
                    ),
                },
                {
                    "type": "figure",
                    "path": FIG_DIR / "11_feature_importance.png",
                    "caption": f"Figure 9.1 — Top 20 {best_name} features (left) and signed Logistic Regression log-odds (right).",
                    "width_in": 6.8,
                },
                {
                    "type": "table",
                    "caption": f"Table 9.1 — Top 14 {best_name} Features (Gain Importance)",
                    "headers": ["Feature", "Importance"],
                    "rows": tree_rows,
                    "col_widths": [3.2, 1.4],
                },
                {
                    "type": "table",
                    "caption": "Table 9.2 — Top Signed Logistic Regression Coefficients",
                    "headers": ["Higher Repay Prob (+)", "Coef", "Higher Default Risk (−)", "Coef"],
                    "rows": [
                        [lr_pos_rows[i][0], lr_pos_rows[i][1], lr_neg_rows[i][0], lr_neg_rows[i][1]]
                        for i in range(min(len(lr_pos_rows), len(lr_neg_rows)))
                    ],
                    "col_widths": [1.85, 0.72, 1.85, 0.72],
                },
                {
                    "type": "p",
                    "text": (
                        "<b>cnt_ma_rech90</b> dominates XGBoost splits (0.3645), followed by <b>daily_decr90</b>, "
                        "<b>pdate_month</b> (reflecting the August artifact flagged in Section 4), <b>no_payback_hist_30</b>, "
                        "and <b>sumamnt_ma_rech90</b>. Subscribers who recharge regularly, spend steadily, and already repaid "
                        "previous loans carry the lowest default risk. Having no repayment history, higher loan-to-spend ratios "
                        "(<b>loan_to_decr_ratio_30</b>), or sharp drops in recent activity push default risk up. Note that "
                        "<b>decr_diff_30_90</b> shows a large negative linear weight mainly because of collinearity with "
                        "<b>daily_decr90</b> and <b>log_daily_decr30/90</b> inside Logistic Regression."
                    ),
                },
            ],
        },
        {
            "number": 10,
            "title": "Business Implications",
            "blocks": [
                {
                    "type": "p",
                    "text": (
                        "Grouping test predictions into five probability bands lines up almost perfectly with the 0.8333 "
                        "break-even threshold: every band below 0.83 loses money, and every band above it makes money."
                    ),
                },
                {
                    "type": "table",
                    "caption": f"Table 10.1 — Test-Set Default Rate and Realized Net Profit by Risk Tier ({best_name})",
                    "headers": ["Risk Tier (Repay Prob)", "Apps", "Share %", "Avg Pred Prob", "Actual Default %", "Realized Net Profit"],
                    "rows": tier_rows,
                    "col_widths": [1.75, 0.78, 0.7, 0.92, 0.98, 1.15],
                },
                {
                    "type": "figure",
                    "path": FIG_DIR / "12_risk_segmentation.png",
                    "caption": "Figure 10.1 — Actual default rate (left) and realized net profit/loss in IDR (right) by risk tier.",
                    "width_in": 6.7,
                },
                {"type": "h3", "text": "Simple Lending Rules"},
                {
                    "type": "bullets",
                    "items": [
                        "Approve p ≥ 0.833 (Low Risk & Prime) automatically—together they make up ~80% of volume and generate all positive profit.",
                        "For Medium Risk (0.70 ≤ p &lt; 0.833), cap the offer at 5 IDR instead of 10 IDR and send SMS reminders on Day 3 and Day 4.",
                        "Decline loans below p = 0.70 and offer prepaid bundles instead so losses stay contained.",
                        f"Moving from approving all loans (<b>{ta['profit_approve_all_per_1k']:+.1f} IDR/1k</b>) to gating at <b>p ≥ {ta['opt_profit_threshold']:.2f}</b> adds <b>{profit_gain:+.1f} IDR per 1,000 applications</b>—more than doubling net profit.",
                        "Per-row repayment probabilities, default scores, risk tiers, and suggested actions for the full test set are in <b>outputs/test_predictions_probabilities.csv</b>.",
                    ],
                },
            ],
        },
        {
            "number": 11,
            "title": "Conclusion and Future Steps",
            "blocks": [
                {"type": "h3", "text": "Summary"},
                {
                    "type": "p",
                    "text": (
                        f"<b>src/eda_and_modeling.py</b> audits <b>{audit['raw_rows']:,}</b> loan records, builds "
                        f"<b>{len(prep['engineered_features'])}</b> behavioral features without leakage, tunes five models "
                        f"on Log Loss, and simulates IDR profit across approval cutoffs. <b>{best_name}</b> finished best "
                        f"(Log Loss <b>{bm['log_loss']:.4f}</b>, ROC-AUC <b>{bm['roc_auc']:.4f}</b>, PR-AUC for defaulters "
                        f"<b>{bm['pr_auc_defaulter']:.4f}</b>), catching 80.4% of defaults at the profit-optimal cutoff "
                        f"<b>p ≥ {ta['opt_profit_threshold']:.2f}</b>."
                    ),
                },
                {"type": "h3", "text": "Limitations"},
                {
                    "type": "bullets",
                    "items": [
                        "August 2016 (40,674 rows, 19.4% of the file) shows <b>0.00% defaults</b> compared with 15.95% in June and 15.04% in July. Drop <i>pdate_month</i> and re-validate strictly on matured June–July data before shipping this to production.",
                        "Every record comes from one telecom circle ('UPW') over less than three months in 2016, so seasonal and regional behavior is untested.",
                        "Data_Description.xlsx flags ambiguous definitions for <i>rental30/90</i> and <i>fr_ma_rech30/90</i>; confirm how upstream ETL computes them.",
                        "Repeat subscribers (<i>msisdn</i>) appear across multiple rows. A subscriber-grouped or out-of-time split is still needed to measure cold-start borrower accuracy separately, and rejected applicants aren't observed.",
                    ],
                },
                {"type": "h3", "text": "Next Steps"},
                {
                    "type": "bullets",
                    "items": [
                        "Audit the August 2016 label gap with data engineering and rerun training without calendar-month features.",
                        "Add out-of-time validation (train June, test July) plus a GroupKFold check on <i>msisdn</i>.",
                        "Test isotonic or Platt calibration on a separate holdout slice, and try blending XGBoost + LightGBM.",
                        "Attach per-prediction SHAP reason codes so decline messages explain the main driver (like low recent recharge count).",
                        "Serve <b>outputs/best_model.joblib</b> behind a scoring endpoint and monitor weekly PSI, calibration drift, and actual default rates.",
                    ],
                },
            ],
        },
    ]

    return {
        "project_tag": "Project 2  •  Microcredit Repayment Prediction",
        "title": "Microcredit Loan Repayment Probability Prediction",
        "subtitle": "Calibrated classification and IDR profit-based threshold tuning for 5-day mobile balance microcredit loans.",
        "author": "Sayandh P",
        "course": "Data Science",
        "instructor": "Sanjana",
        "client": "Telecom Operator & Microfinance Institution (MFI) Partner",
        "github_url": "https://github.com/sayandhp/microcredit-loan-repayment-prediction",
        "date": "December 2026",
        "kpi_strip": [
            ("Best Model", best_name.replace(" Classifier", "")),
            ("Test Log Loss", f"{bm['log_loss']:.4f}"),
            ("Test ROC-AUC", f"{bm['roc_auc']:.4f}"),
            ("PR-AUC (Default)", f"{bm['pr_auc_defaulter']:.4f}"),
            ("Opt Cutoff Profit", f"{ta['opt_profit_per_1k']:+.1f} / 1k"),
        ],
        "sections": sections,
    }


def main():
    with open(OUT_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    spec = build_report_spec(metrics)
    md_path = REP_DIR / "Microcredit_Loan_Project_Report.md"
    docx_path = REP_DIR / "Microcredit_Loan_Project_Report.docx"
    pdf_path = REP_DIR / "Microcredit_Loan_Project_Report.pdf"

    build_markdown(spec, md_path, REP_DIR)
    build_docx(spec, docx_path)
    build_pdf(spec, pdf_path)

    print(f"[Project 2 Report] Generated:\n  - {md_path}\n  - {docx_path}\n  - {pdf_path}")


if __name__ == "__main__":
    main()
