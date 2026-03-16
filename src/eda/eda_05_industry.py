"""Module 5: Default by industry (NAICS3).

Answers: Which industries default more? Cyclical industries?
Outputs: default by NAICS3, concentration, industry x vintage.
"""
import pandas as pd
import matplotlib.pyplot as plt

from .utils import TBL_DIR, MIN_N_FOR_RATE, load_data, ensure_dirs, plot_style, rate_table, save_fig


def run():
    ensure_dirs()
    df = load_data()

    # Use NAICS3 if available, else derive from NaicsCode
    if "NAICS3" not in df.columns and "NaicsCode" in df.columns:
        df = df.copy()
        nc = pd.to_numeric(df["NaicsCode"], errors="coerce")
        df["NAICS3"] = nc.apply(lambda x: int(x) // 1000 if pd.notna(x) else pd.NA)

    if "NAICS3" not in df.columns:
        return df

    # Default rate by NAICS3 (top 15 by volume)
    naics_t = rate_table(df, "NAICS3").sort_values("n", ascending=False).head(15)
    naics_t.to_csv(TBL_DIR / "eda_05_default_by_industry.csv", index=False)

    # NAICS3 concentration: % of loans in top 5
    top5 = naics_t.head(5)["NAICS3"].tolist()
    pct_top5 = df["NAICS3"].isin(top5).mean() * 100
    pd.DataFrame([("pct_loans_top5_naics3", pct_top5)], columns=["metric", "value"]).to_csv(
        TBL_DIR / "eda_05_naics_concentration.csv", index=False
    )

    # Industry x vintage: default rate by NAICS3 and ApprovalYear (top 5 industries)
    top5_naics = naics_t.head(5)["NAICS3"].tolist()
    df_top5 = df[df["NAICS3"].isin(top5_naics)]
    ind_vint = df_top5.groupby(["NAICS3", "ApprovalYear"]).agg(
        n=("event_default", "count"), defaults=("event_default", "sum")
    ).reset_index()
    ind_vint = ind_vint[ind_vint["n"] >= MIN_N_FOR_RATE]
    ind_vint["default_rate"] = ind_vint["defaults"] / ind_vint["n"]
    ind_vint.to_csv(TBL_DIR / "eda_05_industry_by_vintage.csv", index=False)

    # Bar chart: default rate by NAICS3 (top 15)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(naics_t["NAICS3"].astype(str), naics_t["default_rate"] * 100, alpha=0.8)
    ax.set_xlabel("Default Rate (%)")
    ax.set_ylabel("NAICS3")
    plot_style(ax, "Default Rate by NAICS3 (top 15 by volume)")
    ax.invert_yaxis()
    save_fig(fig, "fig_05_default_by_naics3.png")

    return df
