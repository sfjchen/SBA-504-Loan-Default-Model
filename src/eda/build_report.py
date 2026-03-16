"""Build presentation-ready HTML report from EDA outputs."""
import base64
import pandas as pd
from pathlib import Path

from .utils import FIG_DIR, TBL_DIR, OUT_DIR

FIG_REL = "figures"  # relative path from report to figures/


def _img_src(fig: str, embed: bool) -> str:
    """Return img src: relative path or base64 data URI."""
    path = FIG_DIR / fig
    if not path.exists():
        return ""
    if embed:
        data = path.read_bytes()
        return f"data:image/png;base64,{base64.b64encode(data).decode()}"
    return f"{FIG_REL}/{fig}"


def _fmt_num(x, commas=False):
    """Format number for readability. commas=True for 182,776."""
    if pd.isna(x) or not isinstance(x, (int, float)):
        return x
    if isinstance(x, float) and x == int(x):
        x = int(x)
    if commas and abs(x) >= 1000:
        return f"{int(x):,}"
    return x


def _fmt_cell(x):
    """Format numeric cell: commas for >=1000, strip trailing zeros."""
    if pd.isna(x) or not isinstance(x, (int, float)):
        return x
    r = round(float(x), 2)
    s = f"{r:,.2f}".rstrip("0").rstrip(".")
    return s


def _round_df(df: pd.DataFrame) -> pd.DataFrame:
    """Round for readability: 1 dec % for rates, 2 dec for correlations, int for counts."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype not in ("float64", "float32"):
            continue
        if c == "value":
            def _fmt_val(x):
                if pd.isna(x) or not isinstance(x, (int, float)):
                    return x
                if 0 < x < 1:
                    p = round(x * 100, 1)
                    return f"{int(p)}%" if p == int(p) else f"{p}%"
                if abs(x) >= 1000:
                    return f"{int(round(x, 0)):,}"
                if abs(x) >= 10:
                    return int(round(x, 0))
                return round(x, 1)
            out[c] = out[c].apply(_fmt_val)
            continue
        def _r(x):
            if pd.isna(x) or abs(x) >= 1e10:
                return x
            if "n_" in c or c in ("n", "defaults"):
                return int(round(x, 0))
            if abs(x) >= 1000:
                return int(round(x, 0))
            if "correlation" in c:
                return round(x, 2)
            if abs(x) >= 1:
                return round(x, 1)
            return round(x, 2)
        out[c] = out[c].apply(_r)
        if "default_rate" in c:
            def _pct(x):
                if pd.isna(x) or not isinstance(x, (int, float)):
                    return x
                p = round(x * 100, 1)
                return f"{int(p)}%" if p == int(p) else f"{p}%"
            out[c] = out[c].apply(_pct)
        elif "mean" in c or "median" in c or "std" in c:
            out[c] = out[c].apply(lambda x: _fmt_cell(x) if pd.notna(x) and isinstance(x, (int, float)) else x)
        elif "GrossApproval" in c or "$" in str(c):
            out[c] = out[c].apply(lambda x: f"{int(round(x, 0)):,}" if pd.notna(x) and isinstance(x, (int, float)) else x)
    # Add commas to large counts (n, defaults)
    for c in ("n", "defaults"):
        if c in out.columns:
            out[c] = out[c].apply(lambda x: _fmt_num(x, commas=True))
    return out


def _table_html(csv_path: Path, max_rows: int = 15, caption: str = None, col_labels: dict = None) -> str:
    """Render CSV as HTML table with optional caption and column labels."""
    if not csv_path.exists():
        return "<p>Table not found.</p>"
    df = pd.read_csv(csv_path).head(max_rows)
    df = _round_df(df)
    if col_labels:
        df = df.rename(columns=col_labels)
    html = df.to_html(index=False, classes="data-table", border=0)
    if caption:
        html = f'<p class="table-caption"><strong>{caption}</strong></p>{html}'
    return html


# Table configs: (file, caption, col_labels)
TABLE_CONFIGS = {
    "eda_01_data_quality.csv": ("Data quality checks. Pass = OK; Warn = review; Fail = fix before modeling.", {"test": "Check", "status": "Result", "detail": "Detail"}),
    "eda_02_target_summary.csv": ("Key target metrics: overall default rate, total loans, total defaults.", {"metric": "Metric", "value": "Value"}),
    "eda_02_default_by_status.csv": ("Default rate by loan status. CHGOFF = charged off (default); PIF = paid in full; EXEMPT = right-censored.", {"LoanStatus": "Status", "n": "N", "default_rate": "Default %", "defaults": "Defaults"}),
    "eda_02_time_to_default.csv": ("For charged-off loans: median and mean months until default.", {"metric": "Metric", "value": "Months"}),
    "eda_03_default_by_year.csv": ("Default rate by approval year (vintage). Recession vintages (2007–2009) spike.", {"ApprovalYear": "Year", "n": "N", "defaults": "Defaults", "default_rate": "Default %"}),
    "eda_04_default_by_state.csv": ("Default rate by state (top 15 by loan volume).", {"ProjectState": "State", "n": "N", "defaults": "Defaults", "default_rate": "Default %"}),
    "eda_04_default_by_geo.csv": ("Consolidated: state and county default rates.", {"geo_id": "Geo", "geo_level": "Level", "n": "N", "defaults": "Defaults", "default_rate": "Default %"}),
    "eda_05_default_by_industry.csv": ("Default rate by NAICS3 industry (top 15 by volume).", {"NAICS3": "NAICS3", "n": "N", "defaults": "Defaults", "default_rate": "Default %"}),
    "eda_05_naics_concentration.csv": ("% of loans in top 5 NAICS3 industries.", {"metric": "Metric", "value": "%"}),
    "eda_06_gross_approval_pct.csv": ("GrossApproval percentiles ($). Right-skewed; consider log transform.", {"percentile": "Percentile", "GrossApproval": "$"}),
    "eda_06_jobs_vs_default.csv": ("Default rate by jobs-supported bucket.", {"JobsSupported_bucket": "Jobs", "n": "N", "defaults": "Defaults", "default_rate": "Default %"}),
    "eda_06_collateral_vs_default.csv": ("Default rate by collateral indicator (Y/N).", {"CollateralInd": "Collateral", "n": "N", "defaults": "Defaults", "default_rate": "Default %"}),
    "eda_07_correlations.csv": ("Point-biserial correlation with default. |r| &gt; 0.1 = notable.", {"variable": "Variable", "correlation": "Correlation"}),
    "eda_07_default_by_quintile.csv": ("Default rate by quintile of macro/geo variable.", {"variable": "Variable", "quintile": "Quintile", "n": "N", "default_rate": "Default %"}),
    "eda_08_lgd_summary.csv": ("LGD = GrossChargeOffAmount / GrossApproval. Summary for defaults only.", {"metric": "Metric", "value": "Value"}),
    "eda_08_lgd_by_collateral.csv": ("Mean LGD by collateral. Collateral typically reduces loss severity.", {"CollateralInd": "Collateral", "n": "N", "mean": "Mean LGD", "median": "Median LGD"}),
    "eda_09_split_summary.csv": ("Train/val/test sizes and default rates. Time-based split prevents leakage.", {"split": "Split", "year_range": "Years", "n": "N", "n_defaults": "Defaults", "default_rate": "Default %"}),
    "eda_09_covariate_balance.csv": ("Mean of key covariates by split. Check for large shifts.", {"variable": "Variable", "split": "Split", "mean": "Mean", "std": "Std"}),
}


def build_report(embed_images: bool = True):
    """Generate eda_report.html with narrative flow.
    embed_images: if True, embed figures as base64 (ensures images render; larger file).
    """
    # Skip Data Quality section if all checks pass
    dq_path = TBL_DIR / "eda_01_data_quality.csv"
    show_dq = True
    if dq_path.exists():
        dq_df = pd.read_csv(dq_path)
        if "status" in dq_df.columns and (dq_df["status"] == "pass").all():
            show_dq = False

    def _story_with_key_spacing(s):
        """Add newline before Key/Heatmap in story text."""
        return s.replace(". <strong>Key:", ".<br><br><strong>Key:").replace(". <strong>Heatmap:", ".<br><br><strong>Heatmap:")

    sections = [
        {
            "title": "1. Target & Censoring",
            "story": _story_with_key_spacing("Overall default rate is ~6.6%. Defaults take ~5–6 years median to materialize. <strong>Key:</strong> EXEMPT = right-censored (term extends past data); PIF = paid in full (informatively censored); CHGOFF = charged off (default). Survival CDF and vintage curve inform horizon choice (5yr vs 10yr)."),
            "figs": ["fig_02_survival_cdf.png", "fig_02_default_by_year.png"],
            "tables": ["eda_02_target_summary.csv", "eda_02_default_by_status.csv", "eda_02_time_to_default.csv"],
        },
        {
            "title": "2. Data Quality",
            "story": _story_with_key_spacing("Before modeling, we validate the pipeline: row/col counts, duplicate keys, date validity, term bounds, survival time, LGD bounds, and macro/geo ranges. <strong>Key:</strong> Pass = OK; Warn = review; Fail = fix."),
            "figs": [],
            "tables": ["eda_01_data_quality.csv"],
            "condition": show_dq,
        },
        {
            "title": "3. Default by Time",
            "story": _story_with_key_spacing("Default rate spikes in 2007–2009 vintages (recession). Recent vintages (2018+) show low rates due to censoring—loans haven't had time to default. <strong>Heatmap:</strong> rows = years since approval; color = # defaults."),
            "figs": ["fig_03_default_by_approval_year.png", "fig_03_vintage_heatmap.png"],
            "tables": ["eda_03_default_by_year.csv"],
        },
        {
            "title": "4. Default by Geography",
            "story": "Geographic risk varies by state and county. Top states by volume may differ from highest default rates. Unemployment by state validates macro–geo alignment.",
            "figs": ["fig_04_default_by_state.png"],
            "tables": ["eda_04_default_by_state.csv", "eda_04_default_by_geo.csv"],
        },
        {
            "title": "5. Default by Industry",
            "story": "NAICS3 sectors show different default profiles. Industry × vintage reveals cyclical risk. Concentration in top 5 industries informs diversification.",
            "figs": ["fig_05_default_by_naics3.png"],
            "tables": ["eda_05_default_by_industry.csv", "eda_05_naics_concentration.csv"],
        },
        {
            "title": "6. Loan Characteristics",
            "story": "GrossApproval is right-skewed (log transform for modeling). Term (120, 240, 300 months) and JobsSupported_bucket relate to default. Collateral and business type matter.",
            "figs": ["fig_06_loan_distributions.png"],
            "tables": ["eda_06_gross_approval_pct.csv", "eda_06_jobs_vs_default.csv", "eda_06_collateral_vs_default.csv"],
        },
        {
            "title": "7. Macro/Geo vs Default",
            "story": _story_with_key_spacing("Assignment: correlation of macro/geo with default before fitting. PSAVERT and JTSJOL show strongest point-biserial correlations. Quintile analysis confirms direction of effects. <strong>Key:</strong> positive correlation = higher variable → higher default risk."),
            "figs": ["fig_07_macro_vs_default.png"],
            "tables": ["eda_07_correlations.csv", "eda_07_default_by_quintile.csv"],
        },
        {
            "title": "8. Loss Given Default (LGD)",
            "story": "For defaults, LGD = GrossChargeOffAmount / GrossApproval (loss as % of exposure). Distribution informs Tobit specification. Collateral and unemployment predict LGD severity.",
            "figs": ["fig_08_lgd_distribution.png"],
            "tables": ["eda_08_lgd_summary.csv", "eda_08_lgd_by_collateral.csv"],
        },
        {
            "title": "9. Train/Val/Test Split",
            "story": "Time-based split (train 1991–2012, val 2013–2014, test 2015–2017) ensures no leakage. Default rate declines in val/test due to shorter observation window. <strong>Worrisome shifts:</strong> FEDFUNDS_at_approval drops from ~3 (train) to 0.1–0.5 (val/test)—model extrapolates outside train range; GrossApproval increases ~55% train→test—use log transform and standardize on train.",
            "figs": ["fig_09_split_balance.png"],
            "tables": ["eda_09_split_summary.csv", "eda_09_covariate_balance.csv"],
        },
    ]

    html_parts = []
    for s in sections:
        if s.get("condition") is False:
            continue
        html_parts.append(f'<section class="slide"><h2>{s["title"]}</h2>')
        html_parts.append(f'<p class="story">{s["story"]}</p>')
        figs = [f for f in s.get("figs", []) if (FIG_DIR / f).exists()]
        if figs:
            html_parts.append('<div class="fig-grid">')
            for fig in figs:
                src = _img_src(fig, embed_images)
                cap = fig.replace(".png", "").replace("fig_", "").replace("_", " ").title()
                html_parts.append(f'<figure><img src="{src}" alt="{cap}"/><figcaption>{cap}</figcaption></figure>')
            html_parts.append("</div>")
        for tbl in s["tables"]:
            cfg = TABLE_CONFIGS.get(tbl, (None, None))
            caption, col_labels = cfg[0], cfg[1] or {}
            html_parts.append(_table_html(TBL_DIR / tbl, caption=caption, col_labels=col_labels))
        html_parts.append("</section>")

    body = "\n".join(html_parts)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>SBA 504 Loan Default — EDA Report</title>
<style>
* {{ box-sizing: border-box; }}
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; padding: 2rem; background: #f8f9fa; color: #212529; line-height: 1.5; }}
.hero {{ text-align: center; margin-bottom: 3rem; padding: 2rem; background: linear-gradient(135deg,#1a365d 0%,#2c5282 100%); color: white; border-radius: 8px; }}
.hero h1 {{ margin: 0 0 0.5rem; font-size: 1.75rem; }}
.hero p {{ margin: 0; opacity: 0.9; font-size: 1rem; }}
.slide {{ background: white; padding: 2rem; margin-bottom: 2rem; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.slide h2 {{ margin: 0 0 1rem; font-size: 1.25rem; color: #1a365d; border-bottom: 2px solid #e2e8f0; padding-bottom: 0.5rem; }}
.story {{ margin-bottom: 1.5rem; color: #475569; }}
.fig-grid {{ display: flex; flex-wrap: wrap; gap: 1rem; margin: 1rem 0; justify-content: center; }}
figure {{ margin: 0; text-align: center; flex: 1 1 300px; }}
figure img {{ max-width: 100%; height: auto; border-radius: 4px; }}
figcaption {{ font-size: 0.75rem; color: #64748b; margin-top: 0.25rem; }}
.data-table {{ width: 100%; border-collapse: collapse; font-size: 0.875rem; margin-top: 1rem; }}
.data-table th, .data-table td {{ padding: 0.5rem 0.75rem; text-align: left; border-bottom: 1px solid #e2e8f0; }}
.data-table th {{ background: #f1f5f9; font-weight: 600; }}
.table-caption {{ margin: 1rem 0 0.5rem; font-size: 0.9rem; color: #475569; }}
.key-box {{ background: #f1f5f9; padding: 0.75rem 1rem; border-radius: 4px; margin: 0.5rem 0; font-size: 0.875rem; }}
.footer {{ text-align: center; margin-top: 3rem; padding: 1rem; color: #64748b; font-size: 0.875rem; }}
</style>
</head>
<body>
<div class="hero">
<h1>SBA 504 Loan Default — Exploratory Data Analysis</h1>
<p>MS&E 246 Financial Risk Analytics • EDA for Cox PH, LGD, and portfolio simulation</p>
</div>
{body}
<div class="footer">Generated from eda_output. Run: python3 -m eda.run_eda</div>
</body>
</html>"""

    out_path = OUT_DIR / "eda_report.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"  Report: {out_path}")
    return out_path
