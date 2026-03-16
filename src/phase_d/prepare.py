"""LGD data prep: subset defaults, target, features, scaler on defaulted-train."""
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..config import ENCODED_CSV
BASE = Path(__file__).resolve().parent.parent
DATA_PATH = ENCODED_CSV

EXCLUDE_COLS = [
    "AsOfDate", "Program", "BorrName", "BorrStreet", "CDC_Name", "CDC_Street",
    "CDC_City", "CDC_State", "CDC_Zip", "ThirdPartyLender_Name",
    "ThirdPartyLender_City", "ThirdPartyLender_State", "NaicsDescription",
    "FranchiseName", "ApprovalDate", "FirstDisbursementDate", "PaidInFullDate",
    "ChargeOffDate", "GrossChargeOffAmount", "LoanStatus", "end_date",
    "NaicsCode", "NaicsCode_std", "BorrZip5", "JobsSupported",
]

TARGET_COL = "lgd"
APPROVAL_YEAR_COL = "ApprovalYear"

# Per plan D3: CollateralInd, macro, loan; drop refs and low-var
DROP_ONEHOT = [
    "BusinessType_PARTNERSHIP", "BusinessAge_STARTUP", "BusinessAge_EXISTING_>2Y",
    "BusinessAge_OTHER", "CollateralInd_Y", "JobsSupported_bucket_6-10",
    "Missing_CDC", "Missing_BusinessAge",
]


def get_lgd_feature_cols(df: pd.DataFrame) -> List[str]:
    """LGD predictors: CollateralInd, macro, loan, geo (per plan D3)."""
    exclude = set(EXCLUDE_COLS) | {TARGET_COL, "event_default", "survival_time_months",
                                    APPROVAL_YEAR_COL} | set(DROP_ONEHOT)
    cand = [c for c in df.columns if c not in exclude and df[c].dtype in (np.float64, np.int64, float, int)]
    return [c for c in cand if c in df.columns]


def prepare_lgd(
    data_path: Path = None,
    log_gross: bool = True,
) -> Tuple:
    """
    Subset to defaults, compute LGD, split, scale. Returns
    (X_train, X_val, X_test, y_train, y_val, y_test, feat_cols, scaler, df_def).
    """
    path = data_path or DATA_PATH
    df = pd.read_csv(path, low_memory=False)
    for c in ["ApprovalDate", "FirstDisbursementDate", "PaidInFullDate", "ChargeOffDate", "end_date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    # Subset to defaults only
    df = df[df["event_default"] == 1].copy()
    if "GrossApproval" in df.columns and "GrossChargeOffAmount" in df.columns:
        raw = df["GrossChargeOffAmount"] / df["GrossApproval"].replace(0, np.nan)
        df[TARGET_COL] = raw.fillna(0).clip(0, 1)
    else:
        raise ValueError("GrossApproval or GrossChargeOffAmount missing")

    if "ThirdPartyDollars" in df.columns:
        df["ThirdPartyDollars"] = df["ThirdPartyDollars"].fillna(0)
    if log_gross and "GrossApproval" in df.columns:
        df["log_GrossApproval"] = np.log1p(df["GrossApproval"].clip(lower=1))

    feat_cols = get_lgd_feature_cols(df)
    if "GrossApproval" in feat_cols:
        feat_cols = ["log_GrossApproval" if c == "GrossApproval" else c for c in feat_cols]
    elif "log_GrossApproval" not in feat_cols and "log_GrossApproval" in df.columns:
        feat_cols = ["log_GrossApproval"] + feat_cols

    yr = df[APPROVAL_YEAR_COL]
    train_mask = (yr >= 1991) & (yr <= 2012)
    val_mask = (yr >= 2013) & (yr <= 2014)
    test_mask = (yr >= 2015) & (yr <= 2017)

    X = df[feat_cols].copy()
    var_min = 0.01
    vars_ = X.var()
    low_var = []
    for c in X.columns:
        v = vars_.get(c, np.nan)
        v = float(v) if np.isscalar(v) else float(v.iloc[0]) if hasattr(v, "iloc") else np.nan
        if np.isnan(v) or v < var_min:
            low_var.append(c)
    if low_var:
        X = X.drop(columns=low_var)
        feat_cols = [c for c in feat_cols if c not in low_var]
    valid = X.notna().all(axis=1)
    df = df[valid]
    X = X[valid]
    train_mask = train_mask[valid]
    val_mask = val_mask[valid]
    test_mask = test_mask[valid]

    y = df[TARGET_COL]
    X_train, X_val, X_test = X[train_mask], X[val_mask], X[test_mask]
    y_train, y_val, y_test = y[train_mask], y[val_mask], y[test_mask]

    # Scaler on defaulted-train only
    scaler = StandardScaler()
    X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=feat_cols, index=X_train.index)
    X_val_sc = pd.DataFrame(scaler.transform(X_val), columns=feat_cols, index=X_val.index)
    X_test_sc = pd.DataFrame(scaler.transform(X_test), columns=feat_cols, index=X_test.index)

    return X_train_sc, X_val_sc, X_test_sc, y_train, y_val, y_test, feat_cols, scaler, df
