# SBA 504 Loan Default — Replication

Code for MS&E 246 project: Cox PH default timing, Tobit LGD, Monte Carlo VaR/ES, tranche loss.

## Layout

- `data/` — Input: `504_merged.csv` (run `python -c "from src.preprocess import main; main()"` from xlsx, or add via Git LFS). Output: `504_merged_encoded.csv`
- `src/` — Pipeline: `encode`, `eda`, `phase_c` (Cox=long, Logistic/RF/XGB=approval-only), `phase_d` (LGD), `phase_e` (VaR/ES), `phase_f` (tranche)
- `output/` — Tables, figures

## Run

```bash
pip install -r requirements.txt
python run.py
```

Stepwise: `encode` → `eda` → `phase_c` → `phase_d` → `phase_f` (runs E internally).
