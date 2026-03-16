"""Preprocess 504_merged.xlsx -> data/504_merged.csv. Adds survival, event, derived cols."""
import numpy as np
import pandas as pd
from pathlib import Path

from .config import ROOT, DATA_DIR, MERGED_CSV


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Add end_date, survival_time_months, event_default, ApprovalYear, BorrZip5, BorrZip3, NAICS3, JobsSupported_bucket, missingness dummies, placeholder macro."""
    df = df.copy()
    for c in ["ApprovalDate", "FirstDisbursementDate", "PaidInFullDate", "ChargeOffDate", "AsOfDate"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    # BorrZip5 from BorrZip
    if "BorrZip" in df.columns and "BorrZip5" not in df.columns:
        df["BorrZip5"] = df["BorrZip"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    if "BorrZip5" in df.columns:
        df["BorrZip3"] = df["BorrZip5"].str[:3]

    # NAICS3
    if "NaicsCode" in df.columns:
        df["NaicsCode_std"] = df["NaicsCode"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
        df["NAICS3"] = df["NaicsCode_std"].str[:3]

    # JobsSupported_bucket
    if "JobsSupported" in df.columns:
        js = pd.to_numeric(df["JobsSupported"], errors="coerce").fillna(0).astype(int)
        df["JobsSupported_bucket"] = pd.cut(js, bins=[-1, 0, 5, 10, 25, 50, 9999], labels=["0", "1-5", "6-10", "11-25", "26-50", "50+"])
        df["JobsSupported_bucket"] = df["JobsSupported_bucket"].astype(str).replace("nan", "OTHER")

    # end_date, survival, event (assignment: CHGOFF $0 = default)
    asof = df["AsOfDate"] if "AsOfDate" in df.columns else pd.NaT
    end = df["ChargeOffDate"].combine_first(df["PaidInFullDate"]).combine_first(asof)
    df["end_date"] = end
    start = df["FirstDisbursementDate"]
    df["survival_time_months"] = ((df["end_date"] - start).dt.days / 30.44).clip(lower=0.01)
    df["survival_time_months"] = df["survival_time_months"].fillna(0.01).clip(upper=240)
    df["event_default"] = (df["LoanStatus"].astype(str).str.strip().str.upper() == "CHGOFF").astype(int)

    # ApprovalYear
    df["ApprovalYear"] = df["ApprovalDate"].dt.year

    # Missingness dummies
    for col, dummy in [("ThirdPartyDollars", "Missing_ThirdParty"), ("CDC_Name", "Missing_CDC"), ("NaicsCode", "Missing_Naics"), ("FranchiseCode", "Missing_Franchise"), ("BusinessAge", "Missing_BusinessAge")]:
        if col in df.columns:
            df[dummy] = df[col].isna().astype(int)

    # Placeholder macro (no raw_data)
    for c in ["FEDFUNDS", "AAA", "JTSJOL", "UMCSENT", "T5YIFRM", "PSAVERT"]:
        df[f"{c}_at_approval"] = 0.0
    df["hh_median_income_filled"] = np.nan
    df["median_home_value_at_approval"] = 0.0
    df["median_home_value_at_approval_missing"] = 1
    df["Unemployment_Rate_at_approval"] = 0.0
    df["Unemployment_Rate_at_approval_missing"] = 1

    return df


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    xlsx = DATA_DIR / "504_merged.xlsx"
    if not xlsx.exists():
        xlsx = ROOT / "504_merged.xlsx"
    if not xlsx.exists():
        print("Place 504_merged.xlsx in data/ or repo root.")
        return
    print(f"Loading {xlsx}...")
    df = pd.read_excel(xlsx, engine="openpyxl")
    key_cols = [c for c in ["BorrName", "ApprovalDate", "GrossApproval", "BorrZip5"] if c in df.columns]
    if not key_cols and "BorrZip" in df.columns:
        key_cols = [c for c in ["BorrName", "ApprovalDate", "GrossApproval", "BorrZip"] if c in df.columns]
    if key_cols:
        df = df.drop_duplicates(subset=key_cols, keep="first")
    df = preprocess(df)
    df.to_csv(MERGED_CSV, index=False, date_format="%Y-%m-%d")
    print(f"Saved {MERGED_CSV} ({len(df)} rows)")


if __name__ == "__main__":
    main()
