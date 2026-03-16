"""Module 6: Loan characteristics vs default.

Answers: How do loan size, term, jobs, collateral relate to default?
Outputs: distributions, default rates by category.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .utils import TBL_DIR, MIN_N_FOR_RATE, load_data, ensure_dirs, plot_style, save_fig


def run():
    ensure_dirs()
    df = load_data()

    # GrossApproval distribution
    ga = df["GrossApproval"].dropna()
    ga = ga[ga > 0]
    pct = ga.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    pd.DataFrame({"percentile": pct.index, "GrossApproval": pct.values}).to_csv(
        TBL_DIR / "eda_06_gross_approval_pct.csv", index=False
    )

    # TermInMonths distribution
    term_dist = df["TermInMonths"].value_counts().sort_index()
    term_dist.to_csv(TBL_DIR / "eda_06_term_distribution.csv", header=["n"])

    # JobsSupported_bucket vs default
    jobs_t = None
    if "JobsSupported_bucket" in df.columns:
        jobs_t = df.groupby("JobsSupported_bucket").agg(
            n=("event_default", "count"), defaults=("event_default", "sum")
        ).reset_index()
        jobs_t = jobs_t[jobs_t["n"] >= MIN_N_FOR_RATE]
        jobs_t["default_rate"] = jobs_t["defaults"] / jobs_t["n"]
        jobs_t.to_csv(TBL_DIR / "eda_06_jobs_vs_default.csv", index=False)

    # ThirdPartyDollars: correlation with GrossApproval
    if "ThirdPartyDollars" in df.columns:
        tpd = pd.to_numeric(df["ThirdPartyDollars"], errors="coerce")
        valid = tpd.notna() & (tpd >= 0) & df["GrossApproval"].notna() & (df["GrossApproval"] > 0)
        corr = df.loc[valid, "GrossApproval"].corr(tpd[valid])
        pd.DataFrame([("ThirdParty_vs_GrossApproval_corr", corr)], columns=["metric", "value"]).to_csv(
            TBL_DIR / "eda_06_thirdparty_corr.csv", index=False
        )

    # CollateralInd vs default
    coll_t = None
    if "CollateralInd" in df.columns:
        coll_t = df.groupby("CollateralInd", dropna=False).agg(
            n=("event_default", "count"), defaults=("event_default", "sum")
        ).reset_index()
        coll_t["default_rate"] = coll_t["defaults"] / coll_t["n"]
        coll_t.to_csv(TBL_DIR / "eda_06_collateral_vs_default.csv", index=False)

    # BusinessType, BusinessAge vs default
    for col in ["BusinessType", "BusinessAge"]:
        if col not in df.columns:
            continue
        tbl = df.groupby(col, dropna=False).agg(
            n=("event_default", "count"), defaults=("event_default", "sum")
        ).reset_index()
        tbl = tbl[tbl["n"] >= MIN_N_FOR_RATE]
        tbl["default_rate"] = tbl["defaults"] / tbl["n"]
        tbl.to_csv(TBL_DIR / f"eda_06_{col.lower()}_vs_default.csv", index=False)

    # Figure: 2x2 panel
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    ax = axes[0, 0]
    ax.hist(np.log10(ga.clip(1)), bins=50, alpha=0.7, edgecolor="black")
    ax.set_xlabel("log10(GrossApproval)")
    ax.set_ylabel("Count")
    plot_style(ax, "GrossApproval Distribution (log scale)")

    ax = axes[0, 1]
    term_counts = df["TermInMonths"].value_counts().sort_index()
    ax.bar(term_counts.index.astype(str), term_counts.values, alpha=0.8)
    ax.set_xlabel("TermInMonths")
    ax.set_ylabel("Count")
    plot_style(ax, "Term Distribution")

    ax = axes[1, 0]
    if jobs_t is not None:
        ax.bar(jobs_t["JobsSupported_bucket"], jobs_t["default_rate"] * 100, alpha=0.8)
        ax.set_xlabel("JobsSupported_bucket")
        ax.set_ylabel("Default Rate (%)")
        plot_style(ax, "Default Rate by Jobs Supported")
    else:
        ax.text(0.5, 0.5, "N/A", ha="center", va="center")
        ax.set_title("Default Rate by Jobs Supported")

    ax = axes[1, 1]
    if coll_t is not None:
        ax.bar(coll_t["CollateralInd"].astype(str), coll_t["default_rate"] * 100, alpha=0.8)
        ax.set_xlabel("CollateralInd")
        ax.set_ylabel("Default Rate (%)")
        plot_style(ax, "Default Rate by Collateral")
    else:
        ax.text(0.5, 0.5, "N/A", ha="center", va="center")
        ax.set_title("Default Rate by Collateral")

    save_fig(fig, "fig_06_loan_distributions.png")
    return df
