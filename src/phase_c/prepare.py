"""Data prep, feature list, split, scaling for Phase C."""
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..config import ROOT, DATA_DIR, ENCODED_CSV, MERGED_CSV

BASE = ROOT
DATA_PATH = ENCODED_CSV
MERGED_PATH = MERGED_CSV
LONG_FORMAT_PATH = None  # Build in memory only; no permanent file
INTERVAL_MONTHS = 12
MAX_SURVIVAL_MONTHS = 240

# PII / identifiers to exclude
EXCLUDE_COLS = [
    "AsOfDate", "Program", "BorrName", "BorrStreet", "CDC_Name", "CDC_Street",
    "CDC_City", "CDC_State", "CDC_Zip", "ThirdPartyLender_Name",
    "ThirdPartyLender_City", "ThirdPartyLender_State", "NaicsDescription",
    "FranchiseName", "ApprovalDate", "FirstDisbursementDate", "PaidInFullDate",
    "ChargeOffDate", "GrossChargeOffAmount", "LoanStatus", "end_date",
    "NaicsCode", "NaicsCode_std", "BorrZip5", "JobsSupported",
]

# Target and survival
TARGET_COL = "event_default"
DURATION_COL = "survival_time_months"
APPROVAL_YEAR_COL = "ApprovalYear"


# One-hot reference categories + problematic cols (avoid collinearity/separation)
DROP_ONEHOT = [
    "BusinessType_PARTNERSHIP",  # ref
    "BusinessAge_STARTUP", "BusinessAge_EXISTING_>2Y", "BusinessAge_OTHER",  # low var
    "CollateralInd_Y",  # ref
    "JobsSupported_bucket_6-10",  # ref
    "Missing_CDC", "Missing_BusinessAge",  # near-complete separation / low var
]

# Time-varying covariate names (no _at_approval suffix in long format)
TV_MACRO = ["FEDFUNDS", "AAA", "JTSJOL", "UMCSENT", "T5YIFRM", "PSAVERT"]
TV_GEO = ["median_home_value", "Unemployment_Rate"]
TV_MISSING = ["Unemployment_Rate_missing", "median_home_value_missing"]

# Interaction pairs (approval-time covariates)
INTERACTION_PAIRS_APPROVAL = [
    ("FEDFUNDS_at_approval", "CollateralInd_N"),
    ("FEDFUNDS_at_approval", "log_GrossApproval"),
    ("Unemployment_Rate_at_approval", "CollateralInd_N"),
    ("FEDFUNDS_at_approval", "TermInMonths"),
]
INTERACTION_PAIRS_LONG = [
    ("FEDFUNDS", "CollateralInd_N"),
    ("FEDFUNDS", "log_GrossApproval"),
    ("Unemployment_Rate", "CollateralInd_N"),
    ("FEDFUNDS", "TermInMonths"),
]


def _add_interaction_terms(X: pd.DataFrame, feat_cols: List[str], pairs: List[Tuple[str, str]]) -> Tuple[pd.DataFrame, List[str]]:
    """Add interaction cols (a*b) for pairs where both exist. Returns (X, extended feat_cols)."""
    ext_feat = list(feat_cols)
    to_add = [(a, b) for a, b in pairs if a in X.columns and b in X.columns and f"{a}_x_{b}" not in X.columns]
    if to_add:
        X = X.copy()
        for a, b in to_add:
            X[f"{a}_x_{b}"] = X[a] * X[b]
            ext_feat.append(f"{a}_x_{b}")
    return X, ext_feat


def get_feature_cols(df: pd.DataFrame) -> List[str]:
    """Feature columns from Phase A (exclude PII, target, duration, ref categories)."""
    exclude = set(EXCLUDE_COLS) | {TARGET_COL, DURATION_COL, APPROVAL_YEAR_COL} | set(DROP_ONEHOT)
    cand = [c for c in df.columns if c not in exclude and df[c].dtype in (np.float64, np.int64, float, int)]
    return [c for c in cand if c in df.columns]


def prepare_features(
    data_path: Path = None,
    log_gross: bool = True,
    use_interactions: bool = False,
) -> Tuple:
    """
    Load encoded data (approval-time covariates), split, scale. Returns (X_train, X_val, X_test, y_train, y_val, y_test,
    feat_cols, scaler, d_train, d_val, d_test, df_full) and optionally base_data for RF/XGB.
    Logistic/RF/XGB use approval-time covariates only. Cox uses long format (prepare_features_long).
    """
    path = data_path or DATA_PATH
    df = pd.read_csv(path, low_memory=False)
    for c in ["ApprovalDate", "FirstDisbursementDate", "PaidInFullDate", "ChargeOffDate", "end_date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    # Split by ApprovalYear (match eda/utils)
    yr = df[APPROVAL_YEAR_COL]
    train_mask = (yr >= 1991) & (yr <= 2012)
    val_mask = (yr >= 2013) & (yr <= 2014)
    test_mask = (yr >= 2015) & (yr <= 2017)

    feat_cols = get_feature_cols(df)
    # Log GrossApproval (use concat to avoid fragmentation warning)
    if log_gross and "GrossApproval" in df.columns:
        log_col = np.log1p(df["GrossApproval"].clip(lower=1))
        df = pd.concat([df, log_col.rename("log_GrossApproval")], axis=1)
        if "GrossApproval" in feat_cols:
            feat_cols = ["log_GrossApproval" if c == "GrossApproval" else c for c in feat_cols]
        elif "log_GrossApproval" not in feat_cols:
            feat_cols = ["log_GrossApproval"] + feat_cols

    # Fill NaN in ThirdPartyDollars (already has Missing_ThirdParty)
    if "ThirdPartyDollars" in df.columns:
        df["ThirdPartyDollars"] = df["ThirdPartyDollars"].fillna(0)

    X = df[feat_cols].copy()
    # Drop near-constant columns (Cox convergence)
    var_min = 0.01
    low_var = [c for c in X.columns if X[c].var() < var_min]
    if low_var:
        X = X.drop(columns=low_var)
        feat_cols = [c for c in feat_cols if c not in low_var]
    # Drop rows with NaN in features
    valid = X.notna().all(axis=1)
    df = df[valid]
    X = X[valid]
    train_mask = train_mask[valid]
    val_mask = val_mask[valid]
    test_mask = test_mask[valid]

    y = df[TARGET_COL]
    duration = df[DURATION_COL]

    # Base X for all models (RF/XGB use this when use_interactions; they learn interactions via splits)
    X_base = X.copy()
    feat_cols_base = list(feat_cols)
    if use_interactions:
        pairs = INTERACTION_PAIRS_APPROVAL
        X, feat_cols = _add_interaction_terms(X.copy(), feat_cols, pairs)

    X_train = X[train_mask]
    X_val = X[val_mask]
    X_test = X[test_mask]
    X_base_train = X_base[train_mask]
    X_base_val = X_base[val_mask]
    X_base_test = X_base[test_mask]
    y_train = y[train_mask]
    y_val = y[val_mask]
    y_test = y[test_mask]
    d_train = duration[train_mask]
    d_val = duration[val_mask]
    d_test = duration[test_mask]

    # Standardize on train only
    scaler = StandardScaler()
    X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=feat_cols, index=X_train.index)
    X_val_sc = pd.DataFrame(scaler.transform(X_val), columns=feat_cols, index=X_val.index)
    X_test_sc = pd.DataFrame(scaler.transform(X_test), columns=feat_cols, index=X_test.index)

    if use_interactions:
        scaler_base = StandardScaler()
        X_base_train_sc = pd.DataFrame(scaler_base.fit_transform(X_base_train), columns=feat_cols_base, index=X_base_train.index)
        X_base_val_sc = pd.DataFrame(scaler_base.transform(X_base_val), columns=feat_cols_base, index=X_base_val.index)
        X_base_test_sc = pd.DataFrame(scaler_base.transform(X_base_test), columns=feat_cols_base, index=X_base_test.index)
        base_data = (X_base_train_sc, X_base_val_sc, X_base_test_sc, feat_cols_base, scaler_base)
        return X_train_sc, X_val_sc, X_test_sc, y_train, y_val, y_test, feat_cols, scaler, d_train, d_val, d_test, df, base_data
    return X_train_sc, X_val_sc, X_test_sc, y_train, y_val, y_test, feat_cols, scaler, d_train, d_val, d_test, df


def get_at_risk_subset(
    X: pd.DataFrame, y: pd.Series, duration: pd.Series, horizon_months: int = 60
) -> Tuple[pd.DataFrame, pd.Series]:
    """For logistic/RF: include only loans with survival_time >= horizon or event_default=1."""
    at_risk = (duration >= horizon_months) | (y == 1)
    return X[at_risk], (y[at_risk] == 1).astype(int)


def _long_format_cache_path(max_loans: int = None) -> Path | None:
    """Returns None: no permanent long file in replication."""
    return None


def build_long_format(
    data_path: Path = None,
    merged_path: Path = None,
    log_gross: bool = True,
    max_loans: int = None,
    load_from_cache: bool = True,
    save_to_cache: bool = True,
) -> Tuple[pd.DataFrame, List[str], pd.DataFrame]:
    """
    Build long-format (counting process) data with time-varying macro/geo at each interval.
    Returns (df_long, feat_cols, df_wide_orig) where df_long has id, start, stop, event + covariates.
    If load_from_cache=True and cache file exists, loads from CSV and skips rebuild.
    """
    cache_path = _long_format_cache_path(max_loans)
    if load_from_cache and cache_path is not None and cache_path.exists():
        df_long = pd.read_csv(cache_path, low_memory=False)
        if "event_prepay" in df_long.columns:
            if "ApprovalMonth" in df_long.columns:
                df_long["ApprovalMonth"] = pd.to_datetime(df_long["ApprovalMonth"].astype(str)).dt.to_period("M")
            exclude = set(EXCLUDE_COLS) | {TARGET_COL, DURATION_COL, APPROVAL_YEAR_COL} | set(DROP_ONEHOT) | {"id", "start", "stop", "event", "event_prepay"}
            feat_cols = [c for c in df_long.columns if c not in exclude and df_long[c].dtype in (np.float64, np.int64, float, int)]
            path = data_path or DATA_PATH
            df_wide = pd.read_csv(path, low_memory=False)
            ids = df_long["id"].unique()
            df_wide = df_wide.loc[df_wide.index.isin(ids)]
            return df_long, feat_cols, df_wide

    from ..merge_covariates import load_covariate_lookups, build_county_from_project

    path = data_path or DATA_PATH
    mpath = merged_path or MERGED_PATH
    df = pd.read_csv(path, low_memory=False)
    for c in ["ApprovalDate", "FirstDisbursementDate", "PaidInFullDate", "ChargeOffDate", "end_date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    # Need geo keys from merged (encoded drops ProjectCounty, ProjectState, BorrZip3)
    merged = pd.read_csv(mpath, low_memory=False) if mpath.exists() else None
    if merged is not None:
        merged["ApprovalDate"] = pd.to_datetime(merged["ApprovalDate"], errors="coerce")
        key = [c for c in ["BorrName", "ApprovalDate", "GrossApproval", "BorrZip5"] if c in df.columns and c in merged.columns]
        geo = merged[key + ["ProjectCounty", "ProjectState", "BorrZip3"]].drop_duplicates(key)
        df = df.merge(geo, on=key, how="left")
    else:
        df["BorrZip3"] = df["BorrZip5"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5).str[:3]
        df["ProjectCounty"] = np.nan
        df["ProjectState"] = np.nan

    df["ApprovalMonth"] = df["ApprovalDate"].dt.to_period("M")
    df["CountyState"] = df.apply(
        lambda r: build_county_from_project(r.get("ProjectCounty"), r.get("ProjectState")), axis=1
    )
    if max_loans is not None:
        # Sample proportionally from train/val/test years to preserve split
        np.random.seed(42)
        train_idx = df[(df[APPROVAL_YEAR_COL] >= 1991) & (df[APPROVAL_YEAR_COL] <= 2012)].index
        val_idx = df[(df[APPROVAL_YEAR_COL] >= 2013) & (df[APPROVAL_YEAR_COL] <= 2014)].index
        test_idx = df[(df[APPROVAL_YEAR_COL] >= 2015) & (df[APPROVAL_YEAR_COL] <= 2017)].index
        n = max_loans // 3
        sel = list(np.random.choice(train_idx, min(n, len(train_idx)), replace=False)) + \
              list(np.random.choice(val_idx, min(n, len(val_idx)), replace=False)) + \
              list(np.random.choice(test_idx, min(n, len(test_idx)), replace=False))
        df = df.loc[sel]

    if log_gross and "GrossApproval" in df.columns:
        log_col = np.log1p(df["GrossApproval"].clip(lower=1))
        df = pd.concat([df, log_col.rename("log_GrossApproval")], axis=1)
    if "ThirdPartyDollars" in df.columns:
        df["ThirdPartyDollars"] = df["ThirdPartyDollars"].fillna(0)

    try:
        macro_df, home_lookup, unemp_df = load_covariate_lookups()
        macro_by_month = macro_df.set_index("month_key")
        has_lookups = True
    except Exception:
        has_lookups = False
        macro_by_month = None
        home_lookup = None
        unemp_df = None
    skip_cols = {TARGET_COL, DURATION_COL, "ApprovalMonth", "CountyState", "ProjectCounty", "ProjectState", "BorrZip3",
                 "FEDFUNDS_at_approval", "AAA_at_approval", "JTSJOL_at_approval", "UMCSENT_at_approval",
                 "T5YIFRM_at_approval", "PSAVERT_at_approval", "median_home_value_at_approval",
                 "Unemployment_Rate_at_approval", "Unemployment_Rate_at_approval_missing", "median_home_value_at_approval_missing"}

    rows = []
    has_loan_status = "LoanStatus" in df.columns
    col_names = df.columns.tolist()

    for r in df.itertuples(index=True, name=None):
        idx = r[0]
        r_attrs = dict(zip(col_names, r[1:])) if len(r) > 1 else {}
        surv = float(r_attrs.get(DURATION_COL, 0) or 0)
        evt = int(r_attrs.get(TARGET_COL, 0) or 0)
        surv = max(0.01, min(surv, MAX_SURVIVAL_MONTHS))
        app_month = r_attrs["ApprovalMonth"]
        app_yr = int(r_attrs.get(APPROVAL_YEAR_COL, 0) or 0)
        bz = r_attrs.get("BorrZip3")
        zip3 = str(bz).zfill(3) if pd.notna(bz) and str(bz) != "nan" else ""
        cty = r_attrs.get("CountyState")
        ls = r_attrs.get("LoanStatus", "")
        is_pif = has_loan_status and str(ls).strip().upper() == "PIF"

        k = 0
        while k * INTERVAL_MONTHS < surv:
            start = k * INTERVAL_MONTHS
            stop = min((k + 1) * INTERVAL_MONTHS, surv)
            is_last = stop >= surv - 0.01
            event = 1 if (evt == 1 and is_last) else 0
            event_prepay = 1 if (is_pif and is_last) else 0

            tgt_month = app_month + (k * INTERVAL_MONTHS)
            tgt_yr = app_yr + (k * INTERVAL_MONTHS) // 12

            macro_vals = {}
            if has_lookups and macro_by_month is not None:
                if tgt_month in macro_by_month.index:
                    for c in macro_df.columns:
                        if c != "month_key":
                            macro_vals[c] = float(macro_by_month.loc[tgt_month, c])
                else:
                    idx_ff = macro_by_month.index.get_indexer([tgt_month], method="ffill")[0]
                    if idx_ff >= 0:
                        for c in macro_df.columns:
                            if c != "month_key":
                                macro_vals[c] = float(macro_by_month.iloc[idx_ff][c])
                    else:
                        for c in macro_df.columns:
                            if c != "month_key":
                                macro_vals[c] = np.nan
                try:
                    hv = home_lookup.get((zip3, tgt_month), np.nan)
                except Exception:
                    hv = np.nan
                macro_vals["median_home_value"] = float(hv) if pd.notna(hv) else 0.0
                macro_vals["median_home_value_missing"] = 1 if pd.isna(hv) else 0
                try:
                    urow = unemp_df[(unemp_df["CountyState"] == cty) & (unemp_df["Year"] == tgt_yr)]
                    ur = urow["Unemployment_Rate"].iloc[0] if len(urow) > 0 else np.nan
                except Exception:
                    ur = np.nan
                macro_vals["Unemployment_Rate"] = float(ur) if pd.notna(ur) else 0.0
                macro_vals["Unemployment_Rate_missing"] = 1 if pd.isna(ur) else 0
            else:
                for c in TV_MACRO:
                    macro_vals[c] = float(r_attrs.get(f"{c}_at_approval", np.nan) or 0)
                macro_vals["median_home_value"] = float(r_attrs.get("median_home_value_at_approval") or 0)
                macro_vals["median_home_value_missing"] = int(r_attrs.get("median_home_value_at_approval_missing", 0))
                macro_vals["Unemployment_Rate"] = float(r_attrs.get("Unemployment_Rate_at_approval") or 0)
                macro_vals["Unemployment_Rate_missing"] = int(r_attrs.get("Unemployment_Rate_at_approval_missing", 0))

            static = {c: r_attrs[c] for c in df.columns if c not in skip_cols and c in r_attrs}
            rows.append({"id": idx, "start": start, "stop": stop, "event": event, "event_prepay": event_prepay, **macro_vals, **static})
            k += 1
            if is_last:
                break

    df_long = pd.DataFrame(rows)
    exclude = set(EXCLUDE_COLS) | {TARGET_COL, DURATION_COL, APPROVAL_YEAR_COL} | set(DROP_ONEHOT) | {"id", "start", "stop", "event", "event_prepay"}
    feat_cols = [c for c in df_long.columns if c not in exclude and df_long[c].dtype in (np.float64, np.int64, float, int)]
    if save_to_cache and cache_path is not None:
        out = df_long.copy()
        if "ApprovalMonth" in out.columns:
            out["ApprovalMonth"] = out["ApprovalMonth"].astype(str)
        out.to_csv(cache_path, index=False)
    return df_long, feat_cols, df


def prepare_features_long(
    data_path: Path = None,
    merged_path: Path = None,
    max_loans: int = None,
    load_from_cache: bool = True,
    save_to_cache: bool = True,
    use_interactions: bool = False,
) -> Tuple:
    """
    Build long format, split by ApprovalYear, scale. Returns
    (df_train_long, df_val_long, df_test_long, feat_cols, scaler, df_wide).
    Uses load_from_cache/save_to_cache for long-format CSV.
    """
    df_long, feat_cols, df_wide = build_long_format(
        data_path, merged_path, max_loans=max_loans,
        load_from_cache=load_from_cache, save_to_cache=save_to_cache,
    )
    if use_interactions:
        X_long = df_long[feat_cols].copy()
        X_long, feat_cols = _add_interaction_terms(X_long, feat_cols, INTERACTION_PAIRS_LONG)
        for c in feat_cols:
            if c not in df_long.columns:
                df_long[c] = X_long[c].values
    yr = df_long[APPROVAL_YEAR_COL]
    train_mask = (yr >= 1991) & (yr <= 2012)
    val_mask = (yr >= 2013) & (yr <= 2014)
    test_mask = (yr >= 2015) & (yr <= 2017)

    X = df_long[feat_cols].copy()
    var_min = 0.01
    low_var = [c for c in X.columns if X[c].var() < var_min]
    if low_var:
        X = X.drop(columns=low_var)
        feat_cols = [c for c in feat_cols if c not in low_var]
    valid = X.notna().all(axis=1)
    df_long = df_long[valid]
    X = X[valid]
    train_mask = train_mask[valid]
    val_mask = val_mask[valid]
    test_mask = test_mask[valid]

    scaler = StandardScaler()
    scaler.fit(X[train_mask])
    df_train = df_long[train_mask].copy()
    df_val = df_long[val_mask].copy()
    df_test = df_long[test_mask].copy()
    df_train[feat_cols] = scaler.transform(df_train[feat_cols])
    df_val[feat_cols] = scaler.transform(df_val[feat_cols])
    df_test[feat_cols] = scaler.transform(df_test[feat_cols])
    return df_train, df_val, df_test, feat_cols, scaler, df_wide


def prepare_discrete_long_for_baselines(
    horizon_months: int = 60,
    max_loans: int = None,
    use_interactions: bool = False,
) -> Tuple:
    """
    Prepare long-format interval-level data for discrete-time hazard models (Logistic, RF, XGB).
    Each row = one loan-interval; y = event (1 if default in this interval). No future info at each step.
    Returns (X_train, y_train, X_val, y_val, X_test, y_test, feat_cols, scaler, id_train, id_val, id_test,
            df_train_long, df_val_long, df_test_long) for fitting and prediction.
    """
    df_train, df_val, df_test, feat_cols, scaler, _ = prepare_features_long(
        max_loans=max_loans, use_interactions=use_interactions
    )
    for df in [df_train, df_val, df_test]:
        df["_in_horizon"] = df["stop"] <= horizon_months
    df_tr = df_train[df_train["_in_horizon"]].copy()
    df_v = df_val[df_val["_in_horizon"]].copy()
    df_te = df_test[df_test["_in_horizon"]].copy()
    X_train = df_tr[feat_cols]
    y_train = df_tr["event"].astype(int)
    X_val = df_v[feat_cols]
    y_val = df_v["event"].astype(int)
    X_test = df_te[feat_cols]
    y_test = df_te["event"].astype(int)
    id_train = df_tr["id"].values
    id_val = df_v["id"].values
    id_test = df_te["id"].values
    return (
        X_train, y_train, X_val, y_val, X_test, y_test,
        feat_cols, scaler,
        id_train, id_val, id_test,
        df_train, df_val, df_test,
    )


def build_long_format_for_prediction(
    df_loans: pd.DataFrame,
    feat_cols: list,
    scaler,
    current_macro_geo: dict,
    horizon_months: float,
    macro_path: list | None = None,
) -> pd.DataFrame:
    """Build long-format df for Cox TV prediction with optional interval macro path."""
    def get_val(c: str, r) -> float:
        point = path_point if path_point is not None else current_macro_geo
        if c in point:
            return float(point[c])
        c_at = f"{c}_at_approval" if c in ["FEDFUNDS", "AAA", "JTSJOL", "UMCSENT", "T5YIFRM", "PSAVERT"] else c
        if c_at == "median_home_value":
            c_at = "median_home_value_at_approval"
        if c_at == "Unemployment_Rate":
            c_at = "Unemployment_Rate_at_approval"
        if c_at in point:
            return float(point[c_at])
        if c in current_macro_geo:
            return float(current_macro_geo[c])
        if c_at in current_macro_geo:
            return float(current_macro_geo[c_at])
        if c in r.index:
            return float(r[c]) if pd.notna(r[c]) else 0
        return 0.0

    interval = INTERVAL_MONTHS
    rows = []
    for idx, r in df_loans.iterrows():
        k = 0
        while k * interval < horizon_months:
            start = k * interval
            stop = min((k + 1) * interval, horizon_months)
            path_point = macro_path[min(k, len(macro_path) - 1)] if macro_path else None
            row = {"id": idx, "start": start, "stop": stop, "event": 0}
            for c in feat_cols:
                row[c] = get_val(c, r)
            rows.append(row)
            k += 1
    df = pd.DataFrame(rows)
    df[feat_cols] = scaler.transform(df[feat_cols])
    return df
