# SBA 504 Loan Default — Replication

Code for MS&E 246 project: Cox PH default timing, Tobit LGD, Monte Carlo VaR/ES, tranche loss.

## Layout

- `data/` — Input: `504_merged.csv` (place in `data/`; from xlsx run `python -c "from src.preprocess import main; main()"`). Output: `504_merged_encoded.csv`
- `src/` — Pipeline: `encode`, `eda`, `phase_c` (Cox=long with TV, Logistic/RF/XGB=approval-only), `phase_d` (LGD), `phase_e` (VaR/ES), `phase_f` (tranche)
- `output/` — Tables, figures

## Run

```bash
pip install -r requirements.txt
python run.py
```

Stepwise: `encode` → `eda` → `phase_c` → `phase_d` → `phase_f` (runs E internally).

## Phase C options

- **Default:** Cox TV (long format) + Logistic/RF/XGB (approval-time covariates only)
- `--approval-only` / `-a`: All models use approval-time covariates (Cox frozen)
- `--discrete-long` / `-d`: Logistic/RF/XGB use interval-level data (sensitivity)
