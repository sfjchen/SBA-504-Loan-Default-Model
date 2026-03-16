"""Module 8: LGD (Loss Given Default) analysis.

Answers: For defaults, how severe is the loss? Does collateral reduce LGD?
Outputs: LGD distribution, LGD by collateral and unemployment.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .utils import TBL_DIR, MIN_N_FOR_RATE, load_data, ensure_dirs, plot_style, save_fig


def run():
    ensure_dirs()
    df = load_data()
    defs = df[df["event_default"] == 1].copy()

    if len(defs) == 0:
        return df

    raw_lgd = defs["GrossChargeOffAmount"] / defs["GrossApproval"].replace(0, np.nan)
    defs["lgd"] = raw_lgd.clip(0, 1)

    # LGD distribution
    lgd = defs["lgd"].dropna()
    n_over_1 = (raw_lgd > 1).sum()
    n_under_0 = (raw_lgd < 0).sum()
    lgd_summary = pd.DataFrame([
        ("mean", lgd.mean()),
        ("median", lgd.median()),
        ("std", lgd.std()),
        ("p01", lgd.quantile(0.01)),
        ("p99", lgd.quantile(0.99)),
        ("n_zeros", (lgd == 0).sum()),
        ("pct_zeros", (lgd == 0).mean() * 100),
        ("n_over_1", n_over_1),
        ("n_under_0", n_under_0),
    ], columns=["metric", "value"])
    lgd_summary.to_csv(TBL_DIR / "eda_08_lgd_summary.csv", index=False)

    # LGD by CollateralInd (include MISSING for consistency with Table 9)
    if "CollateralInd" in defs.columns:
        defs = defs.copy()
        defs["CollateralInd"] = defs["CollateralInd"].fillna("MISSING").replace("", "MISSING")
        coll_lgd = defs.groupby("CollateralInd")["lgd"].agg(
            n="count", mean="mean", median="median"
        ).reset_index()
        coll_lgd = coll_lgd[coll_lgd["n"] >= MIN_N_FOR_RATE]
        coll_lgd.to_csv(TBL_DIR / "eda_08_lgd_by_collateral.csv", index=False)

    # LGD by unemployment quintile
    if "Unemployment_Rate_at_approval" in defs.columns:
        u = pd.to_numeric(defs["Unemployment_Rate_at_approval"], errors="coerce")
        defs["unemp_q"] = pd.qcut(u, q=5, duplicates="drop", labels=False)
        uq_lgd = defs.groupby("unemp_q")["lgd"].agg(n="count", mean="mean").reset_index()
        uq_lgd.to_csv(TBL_DIR / "eda_08_lgd_by_unemployment.csv", index=False)

    # Figure: LGD histogram
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(lgd, bins=50, alpha=0.7, edgecolor="black")
    ax.set_xlabel("LGD (GrossChargeOffAmount / GrossApproval)")
    ax.set_ylabel("Count")
    plot_style(ax, "LGD Distribution (Defaults Only)")
    save_fig(fig, "fig_08_lgd_distribution.png")

    return df
