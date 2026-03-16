"""Module 3: Default by time (vintage and calendar).

Answers: When are defaults concentrated? Lag structure?
Outputs: default-by-year, chargeoff-by-year, vintage heatmap.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .utils import TBL_DIR, load_data, ensure_dirs, plot_style, save_fig


def run():
    ensure_dirs()
    df = load_data()

    # Default rate by ApprovalYear
    yr_rate = df.groupby("ApprovalYear").agg(
        n=("event_default", "count"),
        defaults=("event_default", "sum"),
    ).reset_index()
    yr_rate["default_rate"] = yr_rate["defaults"] / yr_rate["n"]
    yr_rate.to_csv(TBL_DIR / "eda_03_default_by_year.csv", index=False)

    # Default count by ChargeOffDate (year)
    defs = df[df["event_default"] == 1].copy()
    if "ChargeOffDate" in defs.columns and defs["ChargeOffDate"].notna().any():
        defs["ChargeOffYear"] = defs["ChargeOffDate"].dt.year
        chgoff_by_yr = defs.groupby("ChargeOffYear").size().reset_index(name="n_defaults")
        chgoff_by_yr.to_csv(TBL_DIR / "eda_03_defaults_by_chargeoff_year.csv", index=False)

    # Vintage heatmap: ApprovalYear x years_since_approval
    defs = df[df["event_default"] == 1].copy()
    if len(defs) > 0:
        defs["years_since_approval"] = defs["survival_time_months"] / 12
        defs["years_bin"] = np.floor(defs["years_since_approval"]).clip(0, 20).astype(int)
        heat = defs.pivot_table(
            index="ApprovalYear", columns="years_bin", values="event_default", aggfunc="sum"
        ).fillna(0).sort_index()
        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(heat.T, aspect="auto", cmap="YlOrRd", origin="lower")
        ax.set_xlabel("Approval Year")
        ax.set_ylabel("Years since approval")
        ax.set_xticks(range(len(heat.index)))
        ax.set_xticklabels(heat.index.astype(int), rotation=45)
        ax.set_yticks(range(heat.shape[1]))
        ax.set_yticklabels(heat.columns)
        plt.colorbar(im, ax=ax, label="Number of defaults")
        ax.set_title("Default count by vintage and years since approval")
        save_fig(fig, "fig_03_vintage_heatmap.png")

    # Default rate by ApprovalYear (bar chart)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(yr_rate["ApprovalYear"], yr_rate["default_rate"] * 100, alpha=0.8)
    ax.set_xlabel("Approval Year")
    ax.set_ylabel("Default Rate (%)")
    plot_style(ax, "Default Rate by Approval Year")
    save_fig(fig, "fig_03_default_by_approval_year.png")

    return df
