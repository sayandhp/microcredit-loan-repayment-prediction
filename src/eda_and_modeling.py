"""
Project 2: Microcredit Loan Repayment Probability Prediction
Client: Fixed Wireless Telecom Provider partnering with a Microfinance Institution (MFI)
Economics:
  - 5-day microcredit payback window
  - Loan 5 IDR -> Payback 6 IDR (+1 profit on repayment, -5 loss on default)
  - Loan 10 IDR -> Payback 12 IDR (+2 profit on repayment, -10 loss on default)
  - Break-even repayment probability p* = 5 / 6 = 0.8333
Target:
  - label = 1: Non-defaulter (paid within 5 days)
  - label = 0: Defaulter (did not pay within 5 days)

Outputs:
  - outputs/figures/*.png
  - outputs/metrics.json
  - outputs/model_comparison.csv
  - outputs/test_predictions_probabilities.csv
  - outputs/best_model.joblib
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration & Styling
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", palette="deep", font_scale=1.05)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

PALETTE = {
    "primary": "#1D4ED8",
    "secondary": "#0F766E",
    "accent": "#D97706",
    "danger": "#DC2626",
    "purple": "#7C3AED",
    "muted": "#64748B",
}


# ---------------------------------------------------------------------------
# Data Audit, Cleaning & Feature Engineering
# ---------------------------------------------------------------------------
def load_and_audit(csv_path: Path):
    df = pd.read_csv(csv_path)
    # Drop exported row index column if present
    dropped_index = False
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.drop(columns=[df.columns[0]])
        dropped_index = True

    audit = {
        "raw_rows": int(df.shape[0]),
        "raw_cols": int(df.shape[1]),
        "dropped_index_col": dropped_index,
        "missing_values_total": int(df.isnull().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "unique_msisdn": int(df["msisdn"].nunique()) if "msisdn" in df.columns else 0,
        "pcircle_unique": df["pcircle"].unique().tolist() if "pcircle" in df.columns else [],
        "date_min": str(df["pdate"].min()) if "pdate" in df.columns else "",
        "date_max": str(df["pdate"].max()) if "pdate" in df.columns else "",
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "label_pct": {str(k): round(float(v) * 100, 2) for k, v in df["label"].value_counts(normalize=True).sort_index().items()},
    }

    # Check domain anomalies in numeric columns
    anomaly_checks = {}
    num_cols = [
        "aon", "daily_decr30", "daily_decr90", "rental30", "rental90",
        "last_rech_date_ma", "last_rech_date_da", "last_rech_amt_ma",
        "fr_ma_rech30", "fr_ma_rech90", "medianmarechprebal30", "medianmarechprebal90",
        "payback30", "payback90",
    ]
    for col in num_cols:
        if col in df.columns:
            neg_cnt = int((df[col] < 0).sum())
            gt_9999_cnt = int((df[col] > 100000).sum()) if col in ("aon", "last_rech_date_ma", "last_rech_date_da", "fr_ma_rech30", "fr_ma_rech90") else 0
            anomaly_checks[col] = {"negative_count": neg_cnt, "extreme_gt_100k": gt_9999_cnt}
    audit["anomalies"] = anomaly_checks
    return df, audit


def engineer_features(df_in: pd.DataFrame, fit_stats: dict | None = None):
    """
    Create domain-driven features cleanly. If fit_stats is None, compute robust bounds
    from this dataframe (used strictly on the TRAINING split to prevent data leakage).
    """
    df = df_in.copy()

    # Drop identifier & constant column
    for col in ["msisdn", "pcircle"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Parse date into temporal signals
    pdate = pd.to_datetime(df["pdate"], errors="coerce")
    df["pdate_month"] = pdate.dt.month.fillna(0).astype(int)
    df["pdate_day"] = pdate.dt.day.fillna(0).astype(int)
    df["pdate_dayofweek"] = pdate.dt.dayofweek.fillna(0).astype(int)
    df["is_weekend"] = (df["pdate_dayofweek"] >= 5).astype(int)
    df = df.drop(columns=["pdate"])

    # Anomaly indicator flags BEFORE capping/cleaning
    df["is_aon_anomaly"] = ((df["aon"] < 0) | (df["aon"] > 10000)).astype(int)
    df["is_neg_rental30"] = (df["rental30"] < 0).astype(int)
    df["is_neg_decr30"] = (df["daily_decr30"] < 0).astype(int)
    df["is_neg_prebal30"] = (df["medianmarechprebal30"] < 0).astype(int)
    df["is_neg_last_rech_ma"] = (df["last_rech_date_ma"] < 0).astype(int)

    # Compute/apply leakage-safe clipping bounds & median for sentinel `aon` values
    if fit_stats is None:
        valid_aon = df.loc[(df["aon"] >= 0) & (df["aon"] <= 10000), "aon"]
        aon_median = float(valid_aon.median())
        clip_cols = [
            "daily_decr30", "daily_decr90", "rental30", "rental90",
            "last_rech_date_ma", "last_rech_date_da", "fr_ma_rech30", "fr_ma_rech90",
            "sumamnt_ma_rech30", "sumamnt_ma_rech90", "medianamnt_ma_rech30", "medianamnt_ma_rech90",
            "medianmarechprebal30", "medianmarechprebal90", "payback30", "payback90",
        ]
        bounds = {}
        for col in clip_cols:
            lo = float(df[col].quantile(0.001))
            hi = float(df[col].quantile(0.999))
            bounds[col] = (max(lo, 0.0) if col not in ("rental30", "rental90", "daily_decr30", "daily_decr90", "medianmarechprebal30", "medianmarechprebal90") else lo, hi)
        fit_stats = {"aon_median": aon_median, "bounds": bounds}

    # Replace sentinel/negative aon with training median
    df.loc[(df["aon"] < 0) | (df["aon"] > 10000), "aon"] = fit_stats["aon_median"]
    df["aon_months"] = df["aon"] / 30.0

    # Clip extreme corrupt sentinel tails
    for col, (lo, hi) in fit_stats["bounds"].items():
        df[col] = df[col].clip(lower=lo, upper=hi)

    # Domain-driven behavioral features
    eps = 1.0
    # 1. Spending & Rental Trends (30d vs 90d normalized monthly pace)
    df["decr_ratio_30_90"] = df["daily_decr30"] / (df["daily_decr90"].clip(lower=0) + eps)
    df["decr_diff_30_90"] = df["daily_decr30"] - df["daily_decr90"]
    df["rental_ratio_30_90"] = df["rental30"] / (df["rental90"].clip(lower=0) + eps)
    df["rental_to_decr_30"] = df["rental30"] / (df["daily_decr30"].clip(lower=0) + eps)

    # 2. Recharge Velocity & Intensity
    df["avg_ma_rech_amt_30"] = df["sumamnt_ma_rech30"] / (df["cnt_ma_rech30"] + eps)
    df["avg_ma_rech_amt_90"] = df["sumamnt_ma_rech90"] / (df["cnt_ma_rech90"] + eps)
    df["ma_rech_cnt_ratio_30_90"] = df["cnt_ma_rech30"] / (df["cnt_ma_rech90"] + eps)
    df["ma_rech_amt_ratio_30_90"] = df["sumamnt_ma_rech30"] / (df["sumamnt_ma_rech90"] + eps)
    df["has_ma_rech_30"] = (df["cnt_ma_rech30"] > 0).astype(int)
    df["has_da_rech_30"] = (df["cnt_da_rech30"] > 0).astype(int)
    df["prebal_to_last_rech_30"] = df["medianmarechprebal30"] / (df["last_rech_amt_ma"] + eps)
    df["rech_drop_30_vs_90"] = df["avg_ma_rech_amt_30"] - df["avg_ma_rech_amt_90"]

    # 3. Credit Burden & Repayment Discipline
    df["avg_loan_amt_30"] = df["amnt_loans30"] / (df["cnt_loans30"] + eps)
    df["avg_loan_amt_90"] = df["amnt_loans90"] / (df["cnt_loans90"] + eps)
    df["loan_cnt_ratio_30_90"] = df["cnt_loans30"] / (df["cnt_loans90"] + eps)
    df["loan_amt_ratio_30_90"] = df["amnt_loans30"] / (df["amnt_loans90"] + eps)
    df["loan_to_rech_ratio_30"] = df["amnt_loans30"] / (df["sumamnt_ma_rech30"] + eps)
    df["loan_to_decr_ratio_30"] = df["amnt_loans30"] / (df["daily_decr30"].clip(lower=0) + eps)
    df["payback_diff_30_90"] = df["payback30"] - df["payback90"]
    df["is_late_payback_30"] = (df["payback30"] > 5).astype(int)
    df["is_late_payback_90"] = (df["payback90"] > 5).astype(int)
    df["no_payback_hist_30"] = (df["payback30"] == 0).astype(int)
    df["total_loans_per_tenure_mo"] = df["cnt_loans90"] / (df["aon_months"] + eps)
    df["recent_rech_intensity"] = df["cnt_ma_rech30"] / (df["last_rech_date_ma"].clip(lower=0) + 1.0)

    # 4. Log1p stabilization for heavy-tailed monetary features
    for col in [
        "daily_decr30", "daily_decr90", "rental30", "rental90",
        "sumamnt_ma_rech30", "sumamnt_ma_rech90", "last_rech_amt_ma",
        "medianamnt_ma_rech30", "medianamnt_ma_rech90",
    ]:
        df[f"log_{col}"] = np.log1p(df[col].clip(lower=0))

    # Safety: replace any inf/nan
    df = df.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    engineered_names = [
        "pdate_month", "pdate_day", "pdate_dayofweek", "is_weekend",
        "is_aon_anomaly", "is_neg_rental30", "is_neg_decr30",
        "is_neg_prebal30", "is_neg_last_rech_ma", "aon_months",
        "decr_ratio_30_90", "decr_diff_30_90", "rental_ratio_30_90", "rental_to_decr_30",
        "avg_ma_rech_amt_30", "avg_ma_rech_amt_90", "ma_rech_cnt_ratio_30_90", "ma_rech_amt_ratio_30_90",
        "has_ma_rech_30", "has_da_rech_30", "prebal_to_last_rech_30", "rech_drop_30_vs_90",
        "avg_loan_amt_30", "avg_loan_amt_90", "loan_cnt_ratio_30_90", "loan_amt_ratio_30_90",
        "loan_to_rech_ratio_30", "loan_to_decr_ratio_30", "payback_diff_30_90",
        "is_late_payback_30", "is_late_payback_90", "no_payback_hist_30",
        "total_loans_per_tenure_mo", "recent_rech_intensity",
    ] + [f"log_{c}" for c in [
        "daily_decr30", "daily_decr90", "rental30", "rental90",
        "sumamnt_ma_rech30", "sumamnt_ma_rech90", "last_rech_amt_ma",
        "medianamnt_ma_rech30", "medianamnt_ma_rech90",
    ]]

    return df, fit_stats, engineered_names


# ---------------------------------------------------------------------------
# Visualization Generators (EDA)
# ---------------------------------------------------------------------------
def generate_eda_plots(df_raw: pd.DataFrame, audit: dict) -> dict:
    eda_stats = {}

    # 1. Target class imbalance
    vc = df_raw["label"].value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    labels = ["Defaulter (0)", "Non-Defaulter (1)"]
    bar_colors = [PALETTE["danger"], PALETTE["secondary"]]
    bars = axes[0].bar(labels, vc.values, color=bar_colors, alpha=0.9, width=0.55)
    for b, pct in zip(bars, vc.values / vc.sum() * 100):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 3000,
                     f"{int(b.get_height()):,}\n({pct:.2f}%)", ha="center", fontweight="bold", fontsize=10)
    axes[0].set_ylim(0, vc.max() * 1.18)
    axes[0].set_title("Loan Repayment Class Distribution")
    axes[0].set_ylabel("Number of Loan Transactions")

    axes[1].pie(vc.values, labels=labels, colors=bar_colors, autopct="%1.2f%%",
                startangle=140, explode=(0.06, 0), textprops={"fontsize": 11, "fontweight": "bold"})
    axes[1].set_title("Target Class Proportions (Imbalanced ~7:1)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_target_distribution.png")
    plt.close()

    # 2. Temporal trends
    dt = pd.to_datetime(df_raw["pdate"], errors="coerce")
    tmp = pd.DataFrame({
        "month": dt.dt.month,
        "dow": dt.dt.dayofweek,
        "dom": dt.dt.day,
        "label": df_raw["label"],
    })
    monthly = tmp.groupby("month")["label"].agg(["count", "mean"])
    monthly["default_rate"] = (1 - monthly["mean"]) * 100
    eda_stats["monthly_trends"] = [
        {"month": int(m), "count": int(r["count"]), "repayment_rate_pct": round(float(r["mean"] * 100), 2),
         "default_rate_pct": round(float(r["default_rate"]), 2)}
        for m, r in monthly.iterrows()
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    ax0 = axes[0]
    ax0.bar(monthly.index, monthly["count"] / 1000, color=PALETTE["primary"], alpha=0.8)
    ax0.set_title("Volume & Default Rate by Month")
    ax0.set_xlabel("Month (2016)")
    ax0.set_ylabel("Transactions (thousands)")
    ax0_t = ax0.twinx()
    ax0_t.plot(monthly.index, monthly["default_rate"], "o-", color=PALETTE["danger"], lw=2.2, label="Default Rate (%)")
    ax0_t.set_ylabel("Default Rate (%)", color=PALETTE["danger"])
    ax0_t.grid(False)

    dow_stats = tmp.groupby("dow")["label"].agg(["count", "mean"])
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    axes[1].bar(dow_names, (1 - dow_stats["mean"]) * 100, color=PALETTE["accent"], alpha=0.88)
    axes[1].set_title("Default Rate by Day of Week")
    axes[1].set_ylabel("Default Rate (%)")
    axes[1].set_ylim(0, max((1 - dow_stats["mean"]) * 100) * 1.25)

    dom_stats = tmp.groupby("dom")["label"].mean()
    axes[2].plot(dom_stats.index, (1 - dom_stats.values) * 100, "o-", color=PALETTE["purple"], lw=1.8, markersize=4)
    axes[2].set_title("Default Rate by Day of Month")
    axes[2].set_xlabel("Day of Month")
    axes[2].set_ylabel("Default Rate (%)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_temporal_trends.png")
    plt.close()

    # 3. Key feature distributions by label (clipped at 99th pct for readability)
    plot_cols = [
        ("aon", "Age on Network (days)"),
        ("daily_decr30", "Daily Decrement 30d"),
        ("rental30", "Average Balance / Rental 30d"),
        ("cnt_ma_rech30", "Main Account Recharge Count 30d"),
        ("sumamnt_ma_rech30", "Total Recharge Amount 30d"),
        ("payback30", "Avg Payback Time 30d (days)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (col, title) in zip(axes.flat, plot_cols):
        lo = 0 if col != "rental30" else df_raw[col].quantile(0.01)
        hi = df_raw[col].quantile(0.97)
        if col == "aon":
            hi = 2500
        sub = df_raw.loc[(df_raw[col] >= lo) & (df_raw[col] <= hi), [col, "label"]].copy()
        sub["Class"] = sub["label"].map({0: "Defaulter (0)", 1: "Non-Defaulter (1)"})
        sns.boxplot(x="Class", y=col, data=sub, palette=[PALETTE["danger"], PALETTE["secondary"]],
                    ax=ax, showfliers=False)
        ax.set_title(title)
        ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_key_feature_distributions.png")
    plt.close()

    # Save group medians for report
    group_medians = {}
    for col, _ in plot_cols + [("cnt_loans30", ""), ("amnt_loans30", ""), ("last_rech_amt_ma", ""), ("last_rech_date_ma", "")]:
        g = df_raw.groupby("label")[col].median()
        group_medians[col] = {"defaulter_0_median": round(float(g[0]), 2), "non_defaulter_1_median": round(float(g[1]), 2)}
    eda_stats["group_medians"] = group_medians

    # 4. Correlation heatmap
    corr_cols = [
        "label", "aon", "daily_decr30", "daily_decr90", "rental30", "rental90",
        "last_rech_amt_ma", "cnt_ma_rech30", "sumamnt_ma_rech30", "cnt_ma_rech90",
        "cnt_loans30", "amnt_loans30", "maxamnt_loans30", "payback30", "payback90",
    ]
    cmat = df_raw[corr_cols].corr()
    label_corrs = cmat["label"].drop("label").sort_values(ascending=False)
    eda_stats["label_correlations"] = [
        {"feature": k, "corr": round(float(v), 4)} for k, v in label_corrs.items()
    ]

    fig, ax = plt.subplots(figsize=(11.5, 9))
    mask = np.triu(np.ones_like(cmat, dtype=bool))
    sns.heatmap(cmat, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                vmin=-0.5, vmax=1.0, square=True, linewidths=0.4, annot_kws={"size": 7.8}, ax=ax)
    ax.set_title("Correlation Matrix: Key Behavioral Features vs. Repayment Label")
    plt.savefig(FIG_DIR / "04_correlation_heatmap.png")
    plt.close()

    # 5. Loan size, recharge frequency & payback speed patterns
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5))

    # Loan amount bucket (maxamnt_loans30: 6 vs 12 vs other)
    loan_bucket = df_raw["maxamnt_loans30"].apply(
        lambda x: "6 IDR (5+1)" if x == 6 else ("12 IDR (10+2)" if x == 12 else ("0 (None)" if x == 0 else "Other"))
    )
    lb = df_raw.groupby(loan_bucket)["label"].agg(["count", "mean"])
    order_lb = [x for x in ["0 (None)", "6 IDR (5+1)", "12 IDR (10+2)", "Other"] if x in lb.index]
    lb = lb.loc[order_lb]
    axes[0].bar(lb.index, lb["mean"] * 100, color=PALETTE["primary"], alpha=0.88)
    for i, (m, c) in enumerate(zip(lb["mean"] * 100, lb["count"])):
        axes[0].text(i, m + 1.5, f"{m:.1f}%\n(n={c:,})", ha="center", fontsize=8.5)
    axes[0].set_ylim(0, 108)
    axes[0].set_title("Repayment Rate by Max Loan Size (30d)")
    axes[0].set_ylabel("Non-Defaulter Rate (%)")

    # Recharge count 30d bucket
    rech_b = pd.cut(df_raw["cnt_ma_rech30"], bins=[-1, 0, 1, 3, 6, 1000], labels=["0", "1", "2–3", "4–6", "7+"])
    rb = df_raw.groupby(rech_b, observed=False)["label"].agg(["count", "mean"])
    axes[1].bar(rb.index.astype(str), rb["mean"] * 100, color=PALETTE["secondary"], alpha=0.88)
    for i, (m, c) in enumerate(zip(rb["mean"] * 100, rb["count"])):
        axes[1].text(i, m + 1.5, f"{m:.1f}%\n(n={c//1000}k)", ha="center", fontsize=8.5)
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Repayment Rate by Recharge Count (30d)")
    axes[1].set_xlabel("Main Account Recharges in 30 Days")
    axes[1].set_ylabel("Non-Defaulter Rate (%)")

    # Payback30 bucket
    pb_b = pd.cut(df_raw["payback30"], bins=[-1, 0, 3, 5, 10, 1000], labels=["0 (No hist)", "1–3d", "4–5d", "6–10d", ">10d"])
    pb = df_raw.groupby(pb_b, observed=False)["label"].agg(["count", "mean"])
    axes[2].bar(pb.index.astype(str), pb["mean"] * 100, color=PALETTE["accent"], alpha=0.88)
    for i, (m, c) in enumerate(zip(pb["mean"] * 100, pb["count"])):
        axes[2].text(i, m + 1.5, f"{m:.1f}%\n(n={c//1000}k)", ha="center", fontsize=8.5)
    axes[2].set_ylim(0, 108)
    axes[2].set_title("Repayment Rate by Past Payback Speed (30d)")
    axes[2].set_xlabel("Historical Avg Payback (Days)")
    axes[2].set_ylabel("Non-Defaulter Rate (%)")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_loan_size_and_payback_patterns.png")
    plt.close()

    eda_stats["loan_size_breakdown"] = {
        idx: {"count": int(r["count"]), "repayment_rate_pct": round(float(r["mean"] * 100), 2)}
        for idx, r in lb.iterrows()
    }
    eda_stats["recharge_bucket_breakdown"] = {
        str(idx): {"count": int(r["count"]), "repayment_rate_pct": round(float(r["mean"] * 100), 2)}
        for idx, r in rb.iterrows()
    }
    eda_stats["payback_bucket_breakdown"] = {
        str(idx): {"count": int(r["count"]), "repayment_rate_pct": round(float(r["mean"] * 100), 2)}
        for idx, r in pb.iterrows()
    }

    # 6. Anomaly Audit Visual
    anom_rows = []
    for col, vals in audit["anomalies"].items():
        if vals["negative_count"] > 0 or vals["extreme_gt_100k"] > 0:
            anom_rows.append({
                "Feature": col,
                "Negative Values": vals["negative_count"],
                "Sentinel (>100k)": vals["extreme_gt_100k"],
            })
    anom_df = pd.DataFrame(anom_rows).set_index("Feature")
    if not anom_df.empty:
        fig, ax = plt.subplots(figsize=(10.5, 5.5))
        anom_df.plot(kind="barh", stacked=True, ax=ax,
                     color=[PALETTE["danger"], PALETTE["accent"]], alpha=0.9)
        ax.set_title("Data Quality Audit: Anomalous Negative & Sentinel Values Detected")
        ax.set_xlabel("Number of Affected Records")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "06_anomaly_audit.png")
        plt.close()

    return eda_stats


# ---------------------------------------------------------------------------
# Evaluation Helper
# ---------------------------------------------------------------------------
def evaluate_classifier(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    return {
        "threshold": round(float(threshold), 4),
        "log_loss": round(float(log_loss(y_true, y_proba)), 5),
        "brier_score": round(float(brier_score_loss(y_true, y_proba)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 5),
        "pr_auc_non_default": round(float(average_precision_score(y_true, y_proba)), 5),
        "pr_auc_defaulter": round(float(average_precision_score(1 - y_true, 1 - y_proba)), 5),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "precision_1_nondef": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 5),
        "recall_1_nondef": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 5),
        "f1_1_nondef": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 5),
        "precision_0_default": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 5),
        "recall_0_default": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 5),
        "f1_0_default": round(float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)), 5),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }


def expected_profit_per_1k(y_true: np.ndarray, y_proba: np.ndarray, loan_amt: np.ndarray, threshold: float) -> float:
    """
    Exact problem economics:
      - Approved & Repaid (y=1): +0.20 * principal profit (5 -> +1, 10 -> +2)
      - Approved & Default (y=0): -1.00 * principal loss (5 -> -5, 10 -> -10)
      - Rejected: 0
    Returns net profit per 1,000 loan applications (in IDR).
    """
    approved = y_proba >= threshold
    profit = np.where(approved & (y_true == 1), 0.20 * loan_amt,
                      np.where(approved & (y_true == 0), -1.00 * loan_amt, 0.0))
    return float(profit.sum() / len(y_true) * 1000.0)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main():
    print("[Project 2] Loading & auditing dataset...")
    df_raw, audit = load_and_audit(DATA_DIR / "Data file.csv")
    print(f"  Shape: {df_raw.shape}, Label 1: {audit['label_pct']['1']}%, Label 0: {audit['label_pct']['0']}%")

    # Drop exact duplicate rows (keep first) for clean modeling
    df_nodup = df_raw.drop_duplicates().reset_index(drop=True)
    n_dups_removed = int(len(df_raw) - len(df_nodup))
    audit["duplicates_removed_for_modeling"] = n_dups_removed
    print(f"  Removed {n_dups_removed} exact duplicate rows -> {len(df_nodup)} rows")

    print("[Project 2] Generating EDA plots...")
    eda_stats = generate_eda_plots(df_raw, audit)

    # Strictly stratified train/test split BEFORE fitting any stats or scalers!
    X_raw = df_nodup.drop(columns=["label"])
    y = df_nodup["label"].values
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X_raw, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Principal loan amount for exact expected-profit simulation on test set
    # (maxamnt_loans30: 6 -> principal 5, 12 -> principal 10; fallback 5)
    test_loan_principal = np.where(X_te_raw["maxamnt_loans30"].values == 12, 10.0, 5.0)

    print("[Project 2] Engineering domain features (leakage-safe)...")
    X_tr, fit_stats, engineered_names = engineer_features(X_tr_raw, fit_stats=None)
    X_te, _, _ = engineer_features(X_te_raw, fit_stats=fit_stats)
    print(f"  Train shape: {X_tr.shape}, Test shape: {X_te.shape}, Engineered: {len(engineered_names)}")

    # Stratified subsample ONLY for fast hyperparameter search; final fit uses FULL 167k training set!
    X_tune, _, y_tune, _ = train_test_split(
        X_tr, y_tr, train_size=40000, stratify=y_tr, random_state=RANDOM_STATE
    )
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # -----------------------------------------------------------------------
    # Define 5 Classification Models + Tuning Grids
    # -----------------------------------------------------------------------
    model_specs = {
        "Logistic Regression": (
            Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]),
            {"model__C": [0.01, 0.1, 1.0, 5.0]},
            4,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "max_depth": [6, 8, 10, 12],
                "min_samples_leaf": [50, 100, 200],
                "min_samples_split": [100, 250],
            },
            8,
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "n_estimators": [120, 200],
                "max_depth": [12, 16, 20],
                "min_samples_leaf": [10, 25, 50],
                "max_features": ["sqrt", 0.3],
            },
            6,
        ),
        "XGBoost Classifier": (
            XGBClassifier(
                random_state=RANDOM_STATE,
                n_jobs=-1,
                eval_metric="logloss",
                tree_method="hist",
                verbosity=0,
            ),
            {
                "n_estimators": [200, 350, 500],
                "learning_rate": [0.03, 0.05, 0.08],
                "max_depth": [4, 6, 8],
                "subsample": [0.8],
                "colsample_bytree": [0.7, 0.85],
                "min_child_weight": [5, 15],
            },
            10,
        ),
        "LightGBM Classifier": (
            LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
            {
                "n_estimators": [250, 450, 650],
                "learning_rate": [0.03, 0.05, 0.08],
                "num_leaves": [31, 63, 127],
                "min_child_samples": [30, 80, 150],
                "subsample": [0.8],
                "colsample_bytree": [0.7, 0.85],
            },
            10,
        ),
    }

    # Check for leftover python multiprocessing workers note
    print("[Project 2] Tuning (40k stratified CV) & refitting all 5 models on full training set...")
    results = {}
    test_probas = {}
    fitted_models = {}

    for name, (est, param_dist, n_iter) in model_specs.items():
        print(f"  -> {name}...")
        rs = RandomizedSearchCV(
            estimator=est,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="neg_log_loss",
            cv=skf,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=False,
        )
        rs.fit(X_tune, y_tune)
        best_params = rs.best_params_

        # Refit with best hyperparameters on FULL training set
        est.set_params(**best_params)
        est.fit(X_tr, y_tr)
        fitted_models[name] = est

        proba = np.clip(est.predict_proba(X_te)[:, 1], 1e-6, 1 - 1e-6)
        test_probas[name] = proba
        metrics = evaluate_classifier(y_te, proba, threshold=0.50)

        results[name] = {
            "best_params": {k.replace("model__", ""): v for k, v in best_params.items()},
            "cv_log_loss_60k": round(float(-rs.best_score_), 5),
            "test_metrics_050": metrics,
            "profit_per_1k_at_050": round(expected_profit_per_1k(y_te, proba, test_loan_principal, 0.50), 2),
        }
        print(
            f"     LogLoss: {metrics['log_loss']:.5f} | ROC-AUC: {metrics['roc_auc']:.5f} | "
            f"PR-AUC(Def): {metrics['pr_auc_defaulter']:.5f} | "
            f"Def Recall@0.5: {metrics['recall_0_default']:.4f} | Def Prec@0.5: {metrics['precision_0_default']:.4f}"
        )

    # Best model selected by lowest Test Log Loss (primary calibration metric for probabilities)
    best_model_name = min(results, key=lambda k: results[k]["test_metrics_050"]["log_loss"])
    best_proba = test_probas[best_model_name]
    best_est = fitted_models[best_model_name]
    print(f"[Project 2] Best Model: {best_model_name}")

    # Save model comparison table
    comp_rows = []
    for name, res in results.items():
        m = res["test_metrics_050"]
        comp_rows.append({
            "Model": name,
            "Log_Loss": m["log_loss"],
            "Brier_Score": m["brier_score"],
            "ROC_AUC": m["roc_auc"],
            "PR_AUC_Defaulter": m["pr_auc_defaulter"],
            "Accuracy": m["accuracy"],
            "Precision_1": m["precision_1_nondef"],
            "Recall_1": m["recall_1_nondef"],
            "F1_1": m["f1_1_nondef"],
            "Precision_0_Def": m["precision_0_default"],
            "Recall_0_Def": m["recall_0_default"],
            "F1_0_Def": m["f1_0_default"],
            "F1_Macro": m["f1_macro"],
            "Profit_per_1k_at_0.5": res["profit_per_1k_at_050"],
        })
    comp_df = pd.DataFrame(comp_rows).sort_values("Log_Loss").reset_index(drop=True)
    comp_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    # -----------------------------------------------------------------------
    # Threshold Optimization & Economic Profit Analysis (Best Model)
    # -----------------------------------------------------------------------
    thresholds = np.linspace(0.30, 0.95, 66)
    profits = [expected_profit_per_1k(y_te, best_proba, test_loan_principal, t) for t in thresholds]
    rec0 = [recall_score(y_te, (best_proba >= t).astype(int), pos_label=0, zero_division=0) for t in thresholds]
    prec0 = [precision_score(y_te, (best_proba >= t).astype(int), pos_label=0, zero_division=0) for t in thresholds]
    f1m = [f1_score(y_te, (best_proba >= t).astype(int), average="macro", zero_division=0) for t in thresholds]

    opt_profit_idx = int(np.argmax(profits))
    opt_profit_thr = float(thresholds[opt_profit_idx])
    opt_profit_val = float(profits[opt_profit_idx])
    opt_f1_idx = int(np.argmax(f1m))
    opt_f1_thr = float(thresholds[opt_f1_idx])
    breakeven_thr = 5.0 / 6.0  # exact theoretical cutoff given 5:1 loss-to-profit ratio

    best_at_opt_profit = evaluate_classifier(y_te, best_proba, threshold=opt_profit_thr)
    best_at_opt_f1 = evaluate_classifier(y_te, best_proba, threshold=opt_f1_thr)
    best_at_breakeven = evaluate_classifier(y_te, best_proba, threshold=breakeven_thr)
    profit_approve_all = expected_profit_per_1k(y_te, best_proba, test_loan_principal, 0.0)

    # -----------------------------------------------------------------------
    # Modeling & Evaluation Plots
    # -----------------------------------------------------------------------
    # 7. Model comparison bars
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    names = comp_df["Model"]
    colors = [PALETTE["secondary"] if n == best_model_name else PALETTE["primary"] for n in names]

    axes[0].barh(names[::-1], comp_df["Log_Loss"][::-1], color=colors[::-1])
    axes[0].set_title("Test Log Loss (Lower is Better)")
    for i, v in enumerate(comp_df["Log_Loss"][::-1]):
        axes[0].text(v + 0.005, i, f"{v:.4f}", va="center", fontsize=9)
    axes[0].set_xlim(0, comp_df["Log_Loss"].max() * 1.25)

    axes[1].barh(names[::-1], comp_df["ROC_AUC"][::-1], color=colors[::-1])
    axes[1].set_title("Test ROC-AUC (Higher is Better)")
    for i, v in enumerate(comp_df["ROC_AUC"][::-1]):
        axes[1].text(v + 0.005, i, f"{v:.4f}", va="center", fontsize=9)
    axes[1].set_xlim(0.70, 1.02)

    axes[2].barh(names[::-1], comp_df["F1_Macro"][::-1], color=colors[::-1])
    axes[2].set_title("Macro F1-Score @ 0.50 (Higher is Better)")
    for i, v in enumerate(comp_df["F1_Macro"][::-1]):
        axes[2].text(v + 0.005, i, f"{v:.4f}", va="center", fontsize=9)
    axes[2].set_xlim(0.50, 0.96)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_model_comparison.png")
    plt.close()

    # 8. ROC Curves & Precision-Recall Curves (Defaulter Class 0!)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    line_colors = [PALETTE["muted"], PALETTE["accent"], PALETTE["purple"], PALETTE["primary"], PALETTE["secondary"]]
    for (name, proba), c in zip(test_probas.items(), line_colors):
        fpr, tpr, _ = roc_curve(y_te, proba)
        auc = roc_auc_score(y_te, proba)
        axes[0].plot(fpr, tpr, lw=2.1 if name == best_model_name else 1.5, color=c, label=f"{name} (AUC={auc:.4f})")

        prec, rec, _ = precision_recall_curve(1 - y_te, 1 - proba)
        ap = average_precision_score(1 - y_te, 1 - proba)
        axes[1].plot(rec, prec, lw=2.1 if name == best_model_name else 1.5, color=c, label=f"{name} (AP={ap:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set_title("ROC Curves — All 5 Models")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].axhline((1 - y_te).mean(), color="k", ls="--", lw=1, alpha=0.5, label="Baseline (Defaulter %)")
    axes[1].set_title("Precision-Recall Curves — Defaulter Class (0)")
    axes[1].set_xlabel("Defaulter Recall (Caught Defaulters)")
    axes[1].set_ylabel("Defaulter Precision")
    axes[1].legend(fontsize=8.5, loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_roc_pr_curves.png")
    plt.close()

    # 9. Confusion matrices (0.50 vs Profit-Optimal) & Calibration Curve
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))
    cm_050 = confusion_matrix(y_te, (best_proba >= 0.50).astype(int))
    sns.heatmap(cm_050, annot=True, fmt=",", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["Pred 0 (Def)", "Pred 1 (Paid)"], yticklabels=["Act 0 (Def)", "Act 1 (Paid)"])
    axes[0].set_title(f"{best_model_name}\nConfusion Matrix @ Thr = 0.50")

    cm_opt = confusion_matrix(y_te, (best_proba >= opt_profit_thr).astype(int))
    sns.heatmap(cm_opt, annot=True, fmt=",", cmap="Greens", cbar=False, ax=axes[1],
                xticklabels=["Pred 0 (Def)", "Pred 1 (Paid)"], yticklabels=["Act 0 (Def)", "Act 1 (Paid)"])
    axes[1].set_title(f"{best_model_name}\nConfusion Matrix @ Profit-Opt = {opt_profit_thr:.2f}")

    for (name, proba), c in zip(test_probas.items(), line_colors):
        prob_true, prob_pred = calibration_curve(y_te, proba, n_bins=10, strategy="uniform")
        axes[2].plot(prob_pred, prob_true, "o-", lw=1.6, markersize=4, color=c, label=name)
    axes[2].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Perfectly Calibrated")
    axes[2].set_title("Probability Calibration (Reliability) Curve")
    axes[2].set_xlabel("Mean Predicted Repayment Probability")
    axes[2].set_ylabel("Observed Repayment Rate")
    axes[2].legend(fontsize=7.5, loc="upper left")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "09_confusion_matrices_and_calibration.png")
    plt.close()

    # 10. Threshold Optimization & Expected Profit Curve
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    axes[0].plot(thresholds, rec0, lw=2, color=PALETTE["danger"], label="Defaulter Recall (Class 0)")
    axes[0].plot(thresholds, prec0, lw=2, color=PALETTE["primary"], label="Defaulter Precision (Class 0)")
    axes[0].plot(thresholds, f1m, lw=2, color=PALETTE["secondary"], label="Macro F1-Score")
    axes[0].axvline(opt_f1_thr, color=PALETTE["secondary"], ls="--", alpha=0.8, label=f"Best Macro F1 Thr ({opt_f1_thr:.2f})")
    axes[0].axvline(breakeven_thr, color=PALETTE["accent"], ls=":", lw=2, label=f"Break-even p* = 0.833")
    axes[0].set_title(f"{best_model_name}: Metrics vs. Approval Threshold")
    axes[0].set_xlabel("Minimum Predicted Repayment Probability to Approve")
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=8.3)

    axes[1].plot(thresholds, profits, lw=2.4, color=PALETTE["secondary"], label="Expected Net Profit / 1k Apps")
    axes[1].axhline(0, color="k", ls="-", lw=0.8, alpha=0.5)
    axes[1].axhline(profit_approve_all, color=PALETTE["danger"], ls="--", alpha=0.8,
                    label=f"Approve-All Baseline ({profit_approve_all:+.1f} IDR/1k)")
    axes[1].axvline(opt_profit_thr, color=PALETTE["primary"], ls="--",
                    label=f"Profit-Opt Thr = {opt_profit_thr:.2f} ({opt_profit_val:+.1f} IDR/1k)")
    axes[1].scatter([opt_profit_thr], [opt_profit_val], color=PALETTE["primary"], s=80, zorder=5)
    axes[1].set_title("Business Economics: Expected Net Profit per 1,000 Loans")
    axes[1].set_xlabel("Minimum Predicted Repayment Probability to Approve")
    axes[1].set_ylabel("Net Profit per 1,000 Applications (IDR)")
    axes[1].legend(fontsize=8.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "10_threshold_expected_profit.png")
    plt.close()

    # 11. Feature Importance (Best Tree Model + Logistic Regression signed)
    feat_names = X_tr.columns.tolist()
    imp_source = best_est if hasattr(best_est, "feature_importances_") else fitted_models["LightGBM Classifier"]
    tree_imp = pd.Series(imp_source.feature_importances_, index=feat_names).sort_values(ascending=False).head(20)

    lr_model = fitted_models["Logistic Regression"].named_steps["model"]
    lr_coefs = pd.Series(lr_model.coef_[0], index=feat_names)
    lr_pos = lr_coefs.sort_values(ascending=False).head(10)
    lr_neg = lr_coefs.sort_values(ascending=True).head(10)
    lr_signed = pd.concat([lr_neg.sort_values(ascending=True), lr_pos.sort_values(ascending=True)])

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.5))
    axes[0].barh(tree_imp.index[::-1], tree_imp.values[::-1], color=PALETTE["primary"], alpha=0.88)
    axes[0].set_title(f"Top 20 Feature Importances ({best_model_name})")
    axes[0].set_xlabel("Split / Gain Importance")

    c_lr = [PALETTE["danger"] if v < 0 else PALETTE["secondary"] for v in lr_signed.values]
    axes[1].barh(lr_signed.index, lr_signed.values, color=c_lr, alpha=0.88)
    axes[1].axvline(0, color="#0F172A", lw=0.9)
    axes[1].set_title("Directional Drivers (Standardized Logistic Regression)")
    axes[1].set_xlabel("Log-Odds Impact (+ Repayment / − Default)")
    from matplotlib.patches import Patch
    axes[1].legend(handles=[
        Patch(color=PALETTE["secondary"], label="Increases Repayment Prob"),
        Patch(color=PALETTE["danger"], label="Increases Default Risk"),
    ], loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "11_feature_importance.png")
    plt.close()

    # 12. Risk Tier Segmentation on Test Set
    seg_df = pd.DataFrame({
        "prob_repay": best_proba,
        "actual": y_te,
        "principal": test_loan_principal,
    })
    seg_df["risk_tier"] = pd.cut(
        seg_df["prob_repay"],
        bins=[0.0, 0.50, 0.70, 0.8333, 0.92, 1.01],
        labels=["Very High Risk\n(<0.50)", "High Risk\n(0.50–0.70)", "Medium Risk\n(0.70–0.83)", "Low Risk\n(0.83–0.92)", "Prime\n(≥0.92)"],
    )
    tier_tbl = seg_df.groupby("risk_tier", observed=False).agg(
        count=("actual", "count"),
        actual_repay_rate=("actual", "mean"),
        avg_pred_prob=("prob_repay", "mean"),
    )
    tier_tbl["actual_default_rate_pct"] = (1 - tier_tbl["actual_repay_rate"]) * 100
    tier_tbl["share_pct"] = tier_tbl["count"] / len(seg_df) * 100
    tier_profits = []
    for t_name in tier_tbl.index:
        sub = seg_df[seg_df["risk_tier"] == t_name]
        p = np.where(sub["actual"] == 1, 0.20 * sub["principal"], -1.00 * sub["principal"]).sum()
        tier_profits.append(float(p))
    tier_tbl["net_profit_idr"] = tier_profits

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    tier_colors = [PALETTE["danger"], "#EA580C", PALETTE["accent"], PALETTE["primary"], PALETTE["secondary"]]
    axes[0].bar(tier_tbl.index.astype(str), tier_tbl["actual_default_rate_pct"], color=tier_colors, alpha=0.9)
    for i, (dr, cnt) in enumerate(zip(tier_tbl["actual_default_rate_pct"], tier_tbl["count"])):
        axes[0].text(i, dr + 1.5, f"{dr:.1f}%\n(n={cnt:,})", ha="center", fontsize=8.5)
    axes[0].set_ylim(0, max(tier_tbl["actual_default_rate_pct"]) * 1.25)
    axes[0].set_title("Observed Default Rate by Predicted Risk Tier")
    axes[0].set_ylabel("Actual Default Rate (%)")

    p_colors = [PALETTE["danger"] if v < 0 else PALETTE["secondary"] for v in tier_tbl["net_profit_idr"]]
    axes[1].bar(tier_tbl.index.astype(str), tier_tbl["net_profit_idr"] / 1000, color=p_colors, alpha=0.9)
    axes[1].axhline(0, color="k", lw=0.9)
    for i, v in enumerate(tier_tbl["net_profit_idr"] / 1000):
        offset = 0.8 if v >= 0 else -1.8
        axes[1].text(i, v + offset, f"{v:+.1f}k", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_title("Total Realized Net Profit / Loss by Risk Tier (Test Set)")
    axes[1].set_ylabel("Net Profit / Loss (Thousands IDR)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "12_risk_segmentation.png")
    plt.close()

    # Save best model & test probability predictions
    joblib.dump(best_est, OUT_DIR / "best_model.joblib")
    out_preds = pd.DataFrame({
        "msisdn": X_te_raw["msisdn"].values,
        "pdate": X_te_raw["pdate"].values,
        "actual_label": y_te,
        "prob_repayment_label_1": np.round(best_proba, 5),
        "prob_default_label_0": np.round(1 - best_proba, 5),
        "pred_label_050": (best_proba >= 0.50).astype(int),
        "pred_label_profit_opt": (best_proba >= opt_profit_thr).astype(int),
        "risk_tier": seg_df["risk_tier"].astype(str).str.replace("\n", " "),
        "recommended_action": np.where(best_proba >= opt_profit_thr, "Approve", np.where(best_proba >= 0.70, "Manual Review / Small Limit", "Reject")),
    })
    out_preds.to_csv(OUT_DIR / "test_predictions_probabilities.csv", index=False)

    summary = {
        "project": "Microcredit Loan Repayment Probability Prediction",
        "audit": audit,
        "eda": eda_stats,
        "preprocessing": {
            "train_rows": int(len(X_tr)),
            "test_rows": int(len(X_te)),
            "final_feature_count": int(X_tr.shape[1]),
            "engineered_features": engineered_names,
            "aon_median_impute": round(fit_stats["aon_median"], 2),
        },
        "models": results,
        "best_model": best_model_name,
        "threshold_analysis": {
            "profit_approve_all_per_1k": round(profit_approve_all, 2),
            "theoretical_breakeven_p": round(breakeven_thr, 4),
            "opt_profit_threshold": round(opt_profit_thr, 4),
            "opt_profit_per_1k": round(opt_profit_val, 2),
            "opt_f1_threshold": round(opt_f1_thr, 4),
            "best_at_breakeven": best_at_breakeven,
            "best_at_opt_profit": best_at_opt_profit,
            "best_at_opt_f1": best_at_opt_f1,
        },
        "risk_tiers": [
            {
                "tier": str(idx).replace("\n", " "),
                "count": int(r["count"]),
                "share_pct": round(float(r["share_pct"]), 2),
                "avg_pred_prob": round(float(r["avg_pred_prob"]), 4),
                "actual_default_rate_pct": round(float(r["actual_default_rate_pct"]), 2),
                "net_profit_idr": round(float(r["net_profit_idr"]), 2),
            }
            for idx, r in tier_tbl.iterrows()
        ],
        "top_tree_features": [
            {"feature": k, "importance": float(v)} for k, v in tree_imp.items()
        ],
        "top_lr_positive": [
            {"feature": k, "coef": round(float(v), 5)} for k, v in lr_pos.items()
        ],
        "top_lr_negative": [
            {"feature": k, "coef": round(float(v), 5)} for k, v in lr_neg.items()
        ],
    }

    with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[Project 2] DONE! Saved metrics.json, model_comparison.csv, test_predictions_probabilities.csv, and 12 figures.")


if __name__ == "__main__":
    main()
