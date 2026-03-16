"""Module 2: Target and censoring distribution.

Answers: How many defaults? How is censoring distributed? Survival shape?
Outputs: target summary, default-by-year, survival CDF, time-to-default.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .utils import TBL_DIR, load_data, ensure_dirs, plot_style, save_fig


def run():
    ensure_dirs()
    df = load_data()

    # Default rate overall and by LoanStatus
    default_rate = df["event_default"].mean()
    by_status = df.groupby("LoanStatus", dropna=False).agg(
        n=("event_default", "count"),
        default_rate=("event_default", "mean"),
        defaults=("event_default", "sum"),
    ).reset_index()

    summary = [
        ("overall_default_rate", default_rate),
        ("n_total", len(df)),
        ("n_defaults", df["event_default"].sum()),
    ]
    pd.DataFrame(summary, columns=["metric", "value"]).to_csv(
        TBL_DIR / "eda_02_target_summary.csv", index=False
    )
    by_status.to_csv(TBL_DIR / "eda_02_default_by_status.csv", index=False)

    # Censoring mix and vintage default rate by ApprovalYear
    yr_stats = df.groupby("ApprovalYear").agg(
        n=("event_default", "count"),
        defaults=("event_default", "sum"),
        pct_exempt=("LoanStatus", lambda s: (s == "EXEMPT").mean() * 100),
        pct_pif=("LoanStatus", lambda s: (s == "PIF").mean() * 100),
        pct_chgoff=("LoanStatus", lambda s: (s == "CHGOFF").mean() * 100),
    ).reset_index()
    yr_stats["default_rate"] = yr_stats["defaults"] / yr_stats["n"]
    yr_stats.to_csv(TBL_DIR / "eda_02_default_by_year.csv", index=False)

    # Survival CDF (empirical) - all loans
    surv = df["survival_time_months"].dropna()
    surv = surv[surv > 0]
    surv_sorted = np.sort(surv)
    cdf = np.arange(1, len(surv_sorted) + 1) / len(surv_sorted)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(surv_sorted, cdf)
    plot_style(ax, "Empirical CDF of Survival Time (months)")
    ax.set_xlabel("Survival time (months)")
    ax.set_ylabel("CDF")
    save_fig(fig, "fig_02_survival_cdf.png")

    # Default timing for CHGOFF only
    defs = df[df["event_default"] == 1]
    if len(defs) > 0:
        med_ttd = defs["survival_time_months"].median()
        mean_ttd = defs["survival_time_months"].mean()
        pd.DataFrame([
            ("median_time_to_default_months", med_ttd),
            ("mean_time_to_default_months", mean_ttd),
        ], columns=["metric", "value"]).to_csv(
            TBL_DIR / "eda_02_time_to_default.csv", index=False
        )

    # Vintage default curve
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(yr_stats["ApprovalYear"], yr_stats["default_rate"] * 100, alpha=0.8)
    ax.set_xlabel("Approval Year")
    ax.set_ylabel("Default Rate (%)")
    plot_style(ax, "Default Rate by Approval Year (Vintage)")
    save_fig(fig, "fig_02_default_by_year.png")

    return df
