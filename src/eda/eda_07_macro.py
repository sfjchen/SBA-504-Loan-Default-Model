"""Module 7: Macro/geo covariates vs default.

Answers: Correlation of macro/geo with default? Direction of effects?
Outputs: point-biserial correlations, quintile analysis, missingness, correlation matrix.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .utils import TBL_DIR, load_data, ensure_dirs, plot_style, save_fig


def point_biserial(x: pd.Series, y: pd.Series) -> float:
    """Point-biserial correlation (numeric x vs binary y)."""
    valid = x.notna() & y.notna()
    xv, yv = x[valid], y[valid]
    if xv.std() == 0 or len(xv) < 10:
        return np.nan
    return xv.corr(yv)


def run():
    ensure_dirs()
    df = load_data()

    macro_cols = [
        "FEDFUNDS_at_approval", "AAA_at_approval", "JTSJOL_at_approval",
        "UMCSENT_at_approval", "T5YIFRM_at_approval", "PSAVERT_at_approval",
        "hh_median_income_filled", "median_home_value_at_approval",
        "Unemployment_Rate_at_approval",
    ]
    macro_cols = [c for c in macro_cols if c in df.columns]
    y = df["event_default"]

    # Univariate point-biserial correlation
    corrs = []
    for c in macro_cols:
        x = pd.to_numeric(df[c], errors="coerce")
        r = point_biserial(x, y)
        corrs.append({"variable": c, "correlation": r})
    corr_df = pd.DataFrame(corrs)
    corr_df.to_csv(TBL_DIR / "eda_07_correlations.csv", index=False)

    # Default rate by quintiles for key vars
    quint_vars = ["FEDFUNDS_at_approval", "Unemployment_Rate_at_approval", "hh_median_income_filled"]
    quint_vars = [v for v in quint_vars if v in df.columns]
    quint_data = []
    for v in quint_vars:
        x = pd.to_numeric(df[v], errors="coerce")
        df_q = df.copy()
        df_q["_q"] = pd.qcut(x, q=5, duplicates="drop", labels=False)
        for q in df_q["_q"].dropna().unique():
            sub = df_q[df_q["_q"] == q]
            quint_data.append({
                "variable": v, "quintile": int(q),
                "n": len(sub), "default_rate": sub["event_default"].mean()
            })
    if quint_data:
        pd.DataFrame(quint_data).to_csv(TBL_DIR / "eda_07_default_by_quintile.csv", index=False)

    # Missingness dummies: default rate when missing vs not
    miss_data = []
    for mcol in ["Unemployment_Rate_at_approval_missing", "median_home_value_at_approval_missing"]:
        if mcol not in df.columns:
            continue
        for val in [0, 1]:
            sub = df[df[mcol] == val]
            miss_data.append({
                "dummy": mcol, "value": val, "n": len(sub),
                "default_rate": sub["event_default"].mean()
            })
    if miss_data:
        pd.DataFrame(miss_data).to_csv(TBL_DIR / "eda_07_missingness_vs_default.csv", index=False)

    # Correlation matrix of numeric predictors
    num_cols = [c for c in macro_cols if df[c].dtype in ["float64", "int64"] or pd.api.types.is_numeric_dtype(df[c])]
    if num_cols:
        mat = df[num_cols].apply(pd.to_numeric, errors="coerce").corr()
        mat.to_csv(TBL_DIR / "eda_07_correlation_matrix.csv")

    # Figure: default rate by quintiles (bar charts for top 3 vars)
    n_vars = min(3, len(quint_vars))
    if n_vars > 0 and quint_data:
        fig, axes = plt.subplots(1, n_vars, figsize=(4 * n_vars, 4))
        if n_vars == 1:
            axes = [axes]
        short_names = {"FEDFUNDS_at_approval": "Fed Funds", "Unemployment_Rate_at_approval": "Unemployment", "hh_median_income_filled": "Income"}
        for i, v in enumerate(quint_vars[:n_vars]):
            qd = [x for x in quint_data if x["variable"] == v]
            if not qd:
                continue
            qd = pd.DataFrame(qd)
            ax = axes[i]
            ax.bar(qd["quintile"].astype(str), qd["default_rate"] * 100, alpha=0.8)
            ax.set_xlabel("Quintile")
            ax.set_ylabel("Default Rate (%)")
            title = short_names.get(v, v.replace("_at_approval", ""))
            plot_style(ax, f"Default Rate by {title} quintile")
        save_fig(fig, "fig_07_macro_vs_default.png")

    return df
