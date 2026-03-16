#!/usr/bin/env python3
"""Run full pipeline. Execute from repo root: python run.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.encode import main as encode
from src.config import DATA_DIR, MERGED_CSV, ENCODED_CSV, OUTPUT_DIR


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MERGED_CSV.exists():
        print("504_merged.csv required in data/. Run preprocess from xlsx first, or obtain the file.")
        return 1
    if not ENCODED_CSV.exists():
        encode()

    print("Running EDA...")
    from src.eda.run_eda import main as run_eda
    run_eda()

    print("Running Phase C (default timing)...")
    from src.phase_c.run import run_pipeline as run_c
    run_c()

    print("Running Phase D (LGD)...")
    from src.phase_d.run import run_pipeline as run_d
    run_d()

    print("Running Phase F (tranche; invokes Phase E)...")
    from src.phase_f.run import run_pipeline as run_f
    run_f()

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
