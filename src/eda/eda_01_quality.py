"""Module 1: Data quality and sanity checks.

Validates: row/col counts, duplicate keys, dates, term, survival, LGD bounds, macro ranges.
Outputs: eda_01_data_quality.csv (pass/fail summary).
"""
import pandas as pd

from .utils import TBL_DIR, load_data, ensure_dirs


def run():
    ensure_dirs()
    df = load_data()
    results = []

    # Row/col counts
    exp_rows, exp_cols = 182_000, 64  # approximate
    n_rows, n_cols = df.shape
    results.append(("row_count", "pass" if n_rows >= exp_rows * 0.9 else "warn", f"{n_rows} rows"))
    results.append(("col_count", "pass" if n_cols >= 60 else "warn", f"{n_cols} cols"))

    # Duplicate keys (BorrName, ApprovalDate, GrossApproval, BorrZip5)
    key_cols = ["BorrName", "ApprovalDate", "GrossApproval", "BorrZip5"]
    key_cols = [c for c in key_cols if c in df.columns]
    dupes = df.duplicated(subset=key_cols).sum()
    results.append(("duplicate_keys", "pass" if dupes == 0 else "fail", f"{dupes} duplicates"))

    # Date validity
    for col, label in [("ApprovalDate", "ApprovalDate"), ("FirstDisbursementDate", "FirstDisb"), ("end_date", "end_date")]:
        if col not in df.columns:
            continue
        bad = df[col].isna().sum()
        if col == "end_date" and "FirstDisbursementDate" in df.columns:
            bad += ((df["end_date"] < df["FirstDisbursementDate"]) & df["end_date"].notna()).sum()
        results.append((f"date_{label}", "pass" if bad == 0 else "warn", f"{bad} invalid"))

    # Term validity
    term = df["TermInMonths"]
    bad_term = ((term <= 0) | (term > 360)).sum()
    results.append(("term_valid", "pass" if bad_term == 0 else "fail", f"{bad_term} invalid"))

    # Survival time
    surv = df["survival_time_months"]
    bad_surv = (surv <= 0).sum()
    default_nan = df.loc[df["event_default"] == 1, "survival_time_months"].isna().sum()
    results.append(("survival_positive", "pass" if bad_surv == 0 else "warn", f"{bad_surv} non-positive"))
    results.append(("default_survival_not_nan", "pass" if default_nan == 0 else "fail", f"{default_nan} NaN"))

    # LGD bounds (defaults only); LGD>1 valid (interest, fees)
    defs = df[df["event_default"] == 1]
    if len(defs) > 0:
        lgd = defs["GrossChargeOffAmount"] / defs["GrossApproval"]
        out_lo = (lgd < 0).sum()
        results.append(("lgd_lower_bound", "pass" if out_lo == 0 else "warn", f"{out_lo} LGD<0"))

    # Macro/geo ranges (low hh_income rows dropped in merge pipeline)
    macro_checks = [
        ("FEDFUNDS_at_approval", 0, 25),
        ("AAA_at_approval", 0, 15),
    ]
    for col, lo, hi in macro_checks:
        if col not in df.columns:
            continue
        v = pd.to_numeric(df[col], errors="coerce")
        v = v[v.notna() & (v != 0)]
        if len(v) == 0:
            continue
        out = ((v < lo) | (v > hi)).sum()
        results.append((f"range_{col}", "pass" if out == 0 else "warn", f"{out} out of [{lo},{hi}]"))

    # Save and print
    out_df = pd.DataFrame(results, columns=["test", "status", "detail"])
    out_df.to_csv(TBL_DIR / "eda_01_data_quality.csv", index=False)
    for _, r in out_df.iterrows():
        sym = "✓" if r["status"] == "pass" else ("!" if r["status"] == "warn" else "✗")
        print(f"  {sym} {r['test']}: {r['detail']}")
    return out_df
