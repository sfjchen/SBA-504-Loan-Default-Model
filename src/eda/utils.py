"""Shared utilities for EDA: load data, split logic, plot style."""
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import ROOT, DATA_DIR, MERGED_CSV, ENCODED_CSV, EDA_OUT

BASE = ROOT
DATA_PATH = MERGED_CSV
DATA_PATH_ENCODED = ENCODED_CSV
OUT_DIR = EDA_OUT
FIG_DIR = OUT_DIR / "figures"
TBL_DIR = OUT_DIR / "tables"

MIN_N_FOR_RATE = 50
TRAIN_YEARS = (1991, 2012)
VAL_YEARS = (2013, 2014)
TEST_YEARS = (2015, 2017)


def load_data() -> pd.DataFrame:
    """Load 504_cleaned_merged.csv with date parsing. Fallback to encoded if merged missing."""
    path = DATA_PATH if DATA_PATH.exists() else DATA_PATH_ENCODED
    df = pd.read_csv(path, low_memory=False)
    for c in ["ApprovalDate", "FirstDisbursementDate", "PaidInFullDate", "ChargeOffDate", "end_date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def get_split_mask(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Return boolean masks for train/val/test by ApprovalYear."""
    yr = df["ApprovalYear"]
    train = (yr >= TRAIN_YEARS[0]) & (yr <= TRAIN_YEARS[1])
    val = (yr >= VAL_YEARS[0]) & (yr <= VAL_YEARS[1])
    test = (yr >= TEST_YEARS[0]) & (yr <= TEST_YEARS[1])
    return train, val, test


def ensure_dirs():
    """Create output directories if needed."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TBL_DIR.mkdir(parents=True, exist_ok=True)


def plot_style(ax, title: str = None):
    """Apply consistent plot style."""
    ax.grid(True, alpha=0.3)
    if title:
        ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)


def rate_table(df: pd.DataFrame, gb_col: str, min_n: int = MIN_N_FOR_RATE) -> pd.DataFrame:
    """Default rate by group; filter groups with n < min_n."""
    tbl = df.groupby(gb_col).agg(n=("event_default", "count"), defaults=("event_default", "sum"))
    tbl = tbl[tbl["n"] >= min_n]
    tbl["default_rate"] = tbl["defaults"] / tbl["n"]
    return tbl.reset_index()


def save_fig(fig: plt.Figure, name: str, dpi: int = 150):
    """Save figure and close."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=dpi, bbox_inches="tight")
    plt.close()
