"""Module 4: Default by geography.

Answers: Where do defaults cluster? Geographic risk?
Outputs: default by state, ZIP3, county; unemployment by state; consolidated geo summary.
"""
import pandas as pd
import matplotlib.pyplot as plt

from .utils import TBL_DIR, MIN_N_FOR_RATE, load_data, ensure_dirs, plot_style, rate_table, save_fig


def run():
    ensure_dirs()
    df = load_data()

    # Default rate by ProjectState (top 15 by volume)
    state_t = rate_table(df, "ProjectState").sort_values("n", ascending=False).head(15)
    state_t.to_csv(TBL_DIR / "eda_04_default_by_state.csv", index=False)

    # Default rate by BorrZip3 (derive from BorrZip5 if needed)
    zip_col = "BorrZip3"
    if zip_col not in df.columns and "BorrZip5" in df.columns:
        df = df.copy()
        df["zip3"] = df["BorrZip5"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5).str[:3]
        zip_col = "zip3"
    if zip_col in df.columns:
        zip_t = rate_table(df, zip_col).sort_values("default_rate", ascending=False)
        top_bot = pd.concat([
            zip_t.head(10).assign(rank="top10"),
            zip_t.tail(10).assign(rank="bottom10"),
        ])
        top_bot.to_csv(TBL_DIR / "eda_04_default_by_zip3.csv", index=False)

    # Default rate by ProjectCounty (top 20)
    county_t = None
    if "ProjectCounty" in df.columns:
        county_t = rate_table(df, "ProjectCounty").sort_values("n", ascending=False).head(20)
        county_t.to_csv(TBL_DIR / "eda_04_default_by_county.csv", index=False)

    # Consolidated geo: state + county for easy comparison
    state_out = state_t.rename(columns={"ProjectState": "geo_id"}).assign(geo_level="state")
    geo_parts = [state_out]
    if county_t is not None:
        county_out = county_t.rename(columns={"ProjectCounty": "geo_id"}).assign(geo_level="county")
        geo_parts.append(county_out)
    pd.concat(geo_parts, ignore_index=True).to_csv(TBL_DIR / "eda_04_default_by_geo.csv", index=False)

    # Bar chart: default rate by state (top 15)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(state_t["ProjectState"].astype(str), state_t["default_rate"] * 100, alpha=0.8)
    ax.set_xlabel("Default Rate (%)")
    ax.set_ylabel("State")
    plot_style(ax, "Default Rate by State (top 15 by volume)")
    ax.invert_yaxis()
    save_fig(fig, "fig_04_default_by_state.png")

    # Geo vs macro: Unemployment by state
    if "Unemployment_Rate_at_approval" in df.columns:
        unemp_t = df.groupby("ProjectState")["Unemployment_Rate_at_approval"].agg(
            mean="mean", median="median", n="count"
        ).reset_index()
        unemp_t = unemp_t[unemp_t["n"] >= MIN_N_FOR_RATE]
        unemp_t.to_csv(TBL_DIR / "eda_04_unemployment_by_state.csv", index=False)

    return df
