"""Encode 504_merged.csv -> 504_merged_encoded.csv. One-hot + frequency encoding."""
import pandas as pd
from .config import DATA_DIR, MERGED_CSV, ENCODED_CSV

ONE_HOT = ["BusinessType", "BusinessAge", "CollateralInd", "JobsSupported_bucket"]
FREQ = ["NAICS3", "BorrZip3", "BorrCity", "ProjectCounty", "CongressionalDistrict", "SBADistrictOffice", "ProcessingMethod", "Subprogram", "FranchiseCode", "LocationID", "BorrState", "ProjectState"]


def _fill_na(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = df[c].astype(str).replace("nan", "MISSING").replace("", "MISSING")
    return df


def main():
    if not MERGED_CSV.exists():
        print("Run preprocess.py first.")
        return
    df = pd.read_csv(MERGED_CSV, low_memory=False)
    for c in ["ApprovalDate", "FirstDisbursementDate", "PaidInFullDate", "ChargeOffDate", "end_date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    if "hh_median_income_filled" in df.columns:
        df = df[(df["hh_median_income_filled"].isna()) | (df["hh_median_income_filled"] >= 10_000)]
    key = [c for c in ["BorrName", "ApprovalDate", "GrossApproval", "BorrZip5"] if c in df.columns]
    if key:
        df = df.drop_duplicates(subset=key, keep="first")
    df = _fill_na(df, ONE_HOT + [c for c in FREQ if c in df.columns])
    for c in ONE_HOT:
        if c in df.columns:
            d = pd.get_dummies(df[c], prefix=c, dtype=float)
            df = pd.concat([df.drop(columns=[c]), d], axis=1)
    for c in FREQ:
        if c in df.columns:
            freq = df[c].value_counts().to_dict()
            df[f"{c}_freq"] = df[c].map(lambda x: freq.get(x, 0))
            df = df.drop(columns=[c])
    df.to_csv(ENCODED_CSV, index=False, date_format="%Y-%m-%d")
    print(f"Saved {ENCODED_CSV} ({len(df)} rows, {len(df.columns)} cols)")


if __name__ == "__main__":
    main()
