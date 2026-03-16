# EDA Suite — SBA 504 Loan Default Project

Exploratory data analysis tailored to actionable insights for Cox PH, LGD, and portfolio simulation.

## Run

```bash
cd Project && uv run python -m eda.run_eda
```

Single module: `uv run python -m eda.run_eda -m 01_quality`  
List modules: `uv run python -m eda.run_eda -l`  
Report only: `uv run python -m eda.run_eda --report-only`  
Skip report: `uv run python -m eda.run_eda --no-report`

## Modules

| Module | Purpose |
|--------|---------|
| 01_quality | Data quality: row/col, duplicates, dates, term, survival, LGD bounds, macro ranges |
| 02_target | Default rate, censoring mix, survival CDF, time-to-default, vintage curve |
| 03_time | Default by approval year, chargeoff year, vintage heatmap |
| 04_geography | Default by state, ZIP3, county; unemployment by state |
| 05_industry | Default by NAICS3, concentration, industry × vintage |
| 06_loans | GrossApproval, term, jobs, collateral, business type/age vs default |
| 07_macro | Point-biserial correlations, quintiles, missingness, correlation matrix |
| 08_lgd | LGD distribution, by collateral and unemployment |
| 09_split | Train/val/test sizes, default rates, covariate balance |

## Outputs

- **eda_output/figures/** — PNG figures
- **eda_output/tables/** — CSV tables
- **eda_output/eda_report.html** — Presentation-ready HTML report (standalone, embeds figures)

## Report

The HTML report weaves tables and figures into a narrative:

1. **Data Quality** — Validate pipeline before modeling
2. **Target & Censoring** — Default rate, survival CDF, vintage curve
3. **Default by Time** — Recession spike, vintage heatmap
4. **Geography** — State/county risk
5. **Industry** — NAICS3, concentration
6. **Loan Characteristics** — Size, term, jobs, collateral
7. **Macro/Geo vs Default** — Correlations, quintiles
8. **LGD** — Loss severity for defaults
9. **Split Sanity** — Train/val/test balance

Open `eda_output/eda_report.html` in a browser. Figures are embedded by default. Use `--no-embed-images` for smaller file (open from eda_output/ folder so images load).

## Dependencies

pandas, numpy, matplotlib
