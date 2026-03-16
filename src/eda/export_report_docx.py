"""Export EDA report to editable DOCX. Preserves sections, tables, figures.
Upload the .docx to Google Drive and open with Google Docs for online editing."""
from pathlib import Path

import pandas as pd

try:
    from docx import Document
    from docx.shared import Inches, Pt
except ImportError:
    print("Install python-docx: pip install python-docx")
    raise

from .utils import FIG_DIR, TBL_DIR, OUT_DIR
from .build_report import TABLE_CONFIGS, _round_df


def _add_table(doc, csv_path: Path, caption: str = None, max_rows: int = 15):
    """Add CSV as Word table with optional caption."""
    if not csv_path.exists():
        doc.add_paragraph(f"[Table not found: {csv_path.name}]")
        return
    cfg = TABLE_CONFIGS.get(csv_path.name, (None, None))
    cap, col_labels = cfg[0] or caption, cfg[1] or {}
    df = pd.read_csv(csv_path).head(max_rows)
    df = _round_df(df)
    if col_labels:
        df = df.rename(columns=col_labels)
    if cap:
        p = doc.add_paragraph()
        p.add_run(cap).bold = True
        p.paragraph_format.space_after = Pt(6)
    tbl = doc.add_table(rows=len(df) + 1, cols=len(df.columns))
    tbl.style = "Table Grid"
    for j, c in enumerate(df.columns):
        tbl.rows[0].cells[j].text = str(c)
        tbl.rows[0].cells[j].paragraphs[0].runs[0].bold = True
    for i, row in df.iterrows():
        for j, v in enumerate(row):
            tbl.rows[i + 1].cells[j].text = str(v) if pd.notna(v) else ""
    doc.add_paragraph()


def export_docx(embed_figures: bool = True):
    """Export EDA report to DOCX."""
    dq_path = TBL_DIR / "eda_01_data_quality.csv"
    show_dq = True
    if dq_path.exists():
        dq_df = pd.read_csv(dq_path)
        if "status" in dq_df.columns and (dq_df["status"] == "pass").all():
            show_dq = False

    def _story(s):
        return s.replace(". <strong>Key:", ".\n\nKey:").replace(". <strong>Heatmap:", ".\n\nHeatmap:")

    sections = [
        {"title": "1. Target & Censoring", "story": _story("Overall default rate is ~6.6%. Defaults take ~5–6 years median to materialize. Key: EXEMPT = right-censored (term extends past data); PIF = paid in full (informatively censored); CHGOFF = charged off (default). Survival CDF and vintage curve inform horizon choice (5yr vs 10yr)."), "figs": ["fig_02_survival_cdf.png", "fig_02_default_by_year.png"], "tables": ["eda_02_target_summary.csv", "eda_02_default_by_status.csv", "eda_02_time_to_default.csv"]},
        {"title": "2. Data Quality", "story": _story("Before modeling, we validate the pipeline: row/col counts, duplicate keys, date validity, term bounds, survival time, LGD bounds, and macro/geo ranges. Key: Pass = OK; Warn = review; Fail = fix."), "figs": [], "tables": ["eda_01_data_quality.csv"], "condition": show_dq},
        {"title": "3. Default by Time", "story": _story("Default rate spikes in 2007–2009 vintages (recession). Recent vintages (2018+) show low rates due to censoring—loans haven't had time to default. Heatmap: rows = years since approval; color = # defaults."), "figs": ["fig_03_default_by_approval_year.png", "fig_03_vintage_heatmap.png"], "tables": ["eda_03_default_by_year.csv"]},
        {"title": "4. Default by Geography", "story": "Geographic risk varies by state and county. Top states by volume may differ from highest default rates. Unemployment by state validates macro–geo alignment.", "figs": ["fig_04_default_by_state.png"], "tables": ["eda_04_default_by_state.csv", "eda_04_default_by_geo.csv"]},
        {"title": "5. Default by Industry", "story": "NAICS3 sectors show different default profiles. Industry × vintage reveals cyclical risk. Concentration in top 5 industries informs diversification.", "figs": ["fig_05_default_by_naics3.png"], "tables": ["eda_05_default_by_industry.csv", "eda_05_naics_concentration.csv"]},
        {"title": "6. Loan Characteristics", "story": "GrossApproval is right-skewed (log transform for modeling). Term (120, 240, 300 months) and JobsSupported_bucket relate to default. Collateral and business type matter.", "figs": ["fig_06_loan_distributions.png"], "tables": ["eda_06_gross_approval_pct.csv", "eda_06_jobs_vs_default.csv", "eda_06_collateral_vs_default.csv"]},
        {"title": "7. Macro/Geo vs Default", "story": _story("Assignment: correlation of macro/geo with default before fitting. PSAVERT and JTSJOL show strongest point-biserial correlations. Quintile analysis confirms direction of effects. Key: positive correlation = higher variable → higher default risk."), "figs": ["fig_07_macro_vs_default.png"], "tables": ["eda_07_correlations.csv", "eda_07_default_by_quintile.csv"]},
        {"title": "8. Loss Given Default (LGD)", "story": "For defaults, LGD = GrossChargeOffAmount / GrossApproval (loss as % of exposure). Distribution informs Tobit specification. Collateral and unemployment predict LGD severity.", "figs": ["fig_08_lgd_distribution.png"], "tables": ["eda_08_lgd_summary.csv", "eda_08_lgd_by_collateral.csv"]},
        {"title": "9. Train/Val/Test Split", "story": "Time-based split (train 1991–2012, val 2013–2014, test 2015–2017) ensures no leakage. Default rate declines in val/test due to shorter observation window. Covariate balance across splits.", "figs": ["fig_09_split_balance.png"], "tables": ["eda_09_split_summary.csv", "eda_09_covariate_balance.csv"]},
    ]

    doc = Document()
    doc.add_heading("SBA 504 Loan Default — Exploratory Data Analysis", 0)
    doc.add_paragraph("MS&E 246 Financial Risk Analytics • EDA for Cox PH, LGD, and portfolio simulation")
    doc.add_paragraph()

    for s in sections:
        if s.get("condition") is False:
            continue
        doc.add_heading(s["title"], level=1)
        doc.add_paragraph(s["story"])
        doc.add_paragraph()
        for fig in s.get("figs", []):
            fp = FIG_DIR / fig
            if fp.exists():
                try:
                    doc.add_picture(str(fp), width=Inches(5.5))
                    doc.add_paragraph(fig.replace("fig_", "").replace(".png", "").replace("_", " ").title(), style="Caption")
                except Exception as e:
                    doc.add_paragraph(f"[Figure: {fig}] ({e})")
            doc.add_paragraph()
        for tbl in s.get("tables", []):
            _add_table(doc, TBL_DIR / tbl)
        doc.add_paragraph()

    out_path = OUT_DIR / "eda_report.docx"
    doc.save(str(out_path))
    print(f"  Exported: {out_path}")
    return out_path


if __name__ == "__main__":
    export_docx()
