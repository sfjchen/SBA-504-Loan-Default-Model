"""Project paths. Run from repo root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # replication/
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
FIGURES_DIR = ROOT / "figures"

# Data files (CSV preferred)
MERGED_CSV = DATA_DIR / "504_merged.csv"
ENCODED_CSV = DATA_DIR / "504_merged_encoded.csv"

# Output dirs
PHASE_C_OUT = OUTPUT_DIR / "phase_c_output"
PHASE_D_OUT = OUTPUT_DIR / "phase_d_output"
PHASE_E_OUT = OUTPUT_DIR / "phase_e_output"
PHASE_F_OUT = OUTPUT_DIR / "phase_f_output"
EDA_OUT = OUTPUT_DIR / "eda_output"
