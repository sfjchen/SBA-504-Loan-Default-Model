"""Module 9: Train/val/test split sanity checks.

Answers: Are splits balanced? Sufficient defaults in val/test?
Outputs: split summary, covariate balance.
"""
import pandas as pd
import matplotlib.pyplot as plt

from .utils import TBL_DIR, load_data, ensure_dirs, get_split_mask, plot_style, save_fig


def run():
    ensure_dirs()
    df = load_data()
    train, val, test = get_split_mask(df)

    # Split sizes and default rates
    splits = [
        ("train", train, "1991-2012"),
        ("val", val, "2013-2014"),
        ("test", test, "2015-2017"),
    ]
    rows = []
    for name, mask, yr_range in splits:
        sub = df[mask]
        rows.append({
            "split": name,
            "year_range": yr_range,
            "n": len(sub),
            "n_defaults": sub["event_default"].sum(),
            "default_rate": sub["event_default"].mean(),
        })
    split_df = pd.DataFrame(rows)
    split_df.to_csv(TBL_DIR / "eda_09_split_summary.csv", index=False)

    # Covariate balance: mean of key vars by split
    key_vars = [
        "GrossApproval", "TermInMonths", "FEDFUNDS_at_approval",
        "Unemployment_Rate_at_approval", "hh_median_income_filled",
    ]
    key_vars = [v for v in key_vars if v in df.columns]
    balance_rows = []
    for v in key_vars:
        x = pd.to_numeric(df[v], errors="coerce")
        for name, mask, _ in splits:
            xm = x[mask]
            balance_rows.append({
                "variable": v,
                "split": name,
                "mean": xm.mean(),
                "std": xm.std(),
            })
    if balance_rows:
        pd.DataFrame(balance_rows).to_csv(TBL_DIR / "eda_09_covariate_balance.csv", index=False)

    # Figure: default rate and N by split
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.bar(split_df["split"], split_df["n"], alpha=0.8)
    ax.set_ylabel("N loans")
    plot_style(ax, "Split Sizes")

    ax = axes[1]
    ax.bar(split_df["split"], split_df["default_rate"] * 100, alpha=0.8)
    ax.set_ylabel("Default Rate (%)")
    plot_style(ax, "Default Rate by Split")
    save_fig(fig, "fig_09_split_balance.png")

    return df
