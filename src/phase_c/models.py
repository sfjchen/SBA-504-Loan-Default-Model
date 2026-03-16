"""Cox PH, Logistic, RF, XGB model fitting and prediction."""
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines import CoxPHFitter, CoxTimeVaryingFitter
from lifelines.utils import concordance_index
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score

try:
    import xgboost as xgb  # noqa: F401
    HAS_XGB = True
except (ImportError, OSError, Exception):
    HAS_XGB = False

HORIZON_5YR = 60
HORIZON_10YR = 120


def fit_cox(
    X: pd.DataFrame,
    duration: pd.Series,
    event: pd.Series,
    penalizer: float = 0.01,
) -> CoxPHFitter:
    """Fit Cox PH model."""
    df = X.copy()
    df["duration"] = duration.values
    df["event"] = event.values
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(df, duration_col="duration", event_col="event")
    return cph


def predict_pd_at_horizon(cph: CoxPHFitter, X: pd.DataFrame, horizon: float) -> np.ndarray:
    """PD(0, horizon) = 1 - S(horizon|X)."""
    sf = cph.predict_survival_function(X, times=[horizon])
    surv = sf.iloc[0].values
    return 1 - surv


def _prepare_tv_prediction_df(
    df_long: pd.DataFrame,
    feat_cols: list,
    horizon: float,
) -> pd.DataFrame:
    """Prediction frame clipped to [0, horizon] for time-varying Cox inference."""
    cols = ["id", "start", "stop"] + [c for c in feat_cols if c in df_long.columns]
    df = df_long[[c for c in cols if c in df_long.columns]].copy()
    if df.empty:
        return df
    df = df[df["start"] < horizon].copy()
    if df.empty:
        return df
    df["start"] = df["start"].astype(float)
    df["stop"] = np.minimum(df["stop"].astype(float), float(horizon))
    df = df[df["stop"] > df["start"]].reset_index(drop=True)
    return df


def _tv_partial_hazard(ctv: CoxTimeVaryingFitter, df: pd.DataFrame) -> np.ndarray:
    """Partial hazards as a flat float array."""
    ph = ctv.predict_partial_hazard(df)
    return np.asarray(ph, dtype=float).reshape(-1)


def _cumhaz_at_times(base_cumhaz: pd.Series, times: np.ndarray) -> np.ndarray:
    """Right-continuous step evaluation of baseline cumulative hazard."""
    grid = base_cumhaz.index.to_numpy(dtype=float)
    vals = base_cumhaz.to_numpy(dtype=float)
    pos = np.searchsorted(grid, times, side="right") - 1
    out = np.zeros(len(times), dtype=float)
    ok = pos >= 0
    out[ok] = vals[pos[ok]]
    return out


def _interval_cumhaz(
    ctv: CoxTimeVaryingFitter,
    df: pd.DataFrame,
) -> np.ndarray:
    """Baseline cumulative hazard increment over each row's [start, stop] interval."""
    base_cumhaz = ctv.baseline_cumulative_hazard_.iloc[:, 0]
    start_h = _cumhaz_at_times(base_cumhaz, df["start"].to_numpy(dtype=float))
    stop_h = _cumhaz_at_times(base_cumhaz, df["stop"].to_numpy(dtype=float))
    return np.clip(stop_h - start_h, 0.0, None)


def fit_cox_tv(
    df_long: pd.DataFrame,
    feat_cols: list,
    penalizer: float = 0.01,
    event_col: str = "event",
) -> CoxTimeVaryingFitter:
    """Fit Cox time-varying model on long-format data. event_col: 'event' (default) or 'event_prepay' for competing risks."""
    req_cols = ["id", "start", "stop", event_col]
    if event_col not in df_long.columns:
        raise ValueError(f"event_col '{event_col}' not in df_long")
    cols = req_cols + [c for c in feat_cols if c in df_long.columns]
    df = df_long[cols].copy()
    ctv = CoxTimeVaryingFitter(penalizer=penalizer)
    ctv.fit(df, id_col="id", start_col="start", stop_col="stop", event_col=event_col)
    return ctv


def predict_pd_at_horizon_tv(
    ctv: CoxTimeVaryingFitter,
    df_long: pd.DataFrame,
    feat_cols: list,
    horizon: float,
) -> np.ndarray:
    """PD(0, horizon) = 1 - S(horizon|X). Frozen-X approximation used for Phase C ROC evaluation."""
    cols = ["id", "start", "stop"] + [c for c in feat_cols if c in df_long.columns]
    df = df_long[[c for c in cols if c in df_long.columns]].copy().reset_index(drop=True)
    part_haz = ctv.predict_partial_hazard(df)
    bs = ctv.baseline_survival_
    t_vals = bs.index.values.astype(float)
    s0 = float(bs.iloc[-1].iloc[0]) if horizon >= t_vals.max() else float(
        bs.loc[t_vals <= horizon].iloc[-1].iloc[0]
    )
    first_row_per_id = df.groupby("id").head(1).index.values
    ph_arr = part_haz.values[first_row_per_id] if len(part_haz.shape) > 1 else part_haz.iloc[first_row_per_id].values
    return 1 - (s0 ** ph_arr)


def predict_pd_at_horizon_tv_path(
    ctv: CoxTimeVaryingFitter,
    df_long: pd.DataFrame,
    feat_cols: list,
    horizon: float,
) -> np.ndarray:
    """PD(0, horizon) using interval-by-interval hazards along a projected covariate path."""
    df = _prepare_tv_prediction_df(df_long, feat_cols, horizon)
    if df.empty:
        return np.array([], dtype=float)
    id_order = pd.Index(df["id"].drop_duplicates())
    ph = _tv_partial_hazard(ctv, df)
    h0_inc = _interval_cumhaz(ctv, df)
    haz = ph * h0_inc
    cum_haz = (
        pd.Series(haz, index=df["id"].to_numpy())
        .groupby(level=0, sort=False)
        .sum()
        .reindex(id_order, fill_value=0.0)
        .to_numpy(dtype=float)
    )
    return 1.0 - np.exp(-cum_haz)


def _fit_cox_tv_one(df_train, feat_cols, df_val, horizon, p):
    """Fit one Cox TV penalizer; return (p, ctv, auc) or (p, None, -1)."""
    try:
        ctv = fit_cox_tv(df_train, feat_cols, penalizer=p)
        val_ids = df_val["id"].unique()
        y_val = df_val.groupby("id")["event"].max().reindex(val_ids).fillna(0).astype(int)
        pred = predict_pd_at_horizon_tv(ctv, df_val, feat_cols, horizon)
        return p, ctv, roc_auc_score(y_val, pred)
    except Exception:
        return p, None, -1


def tune_cox_tv(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    feat_cols: list,
    penalizers: list = None,
    horizon: float = HORIZON_5YR,
    n_jobs: int = -1,
) -> Tuple[CoxTimeVaryingFitter, float, float]:
    """Tune Cox TV penalizer; return best model, best penalizer, val AUC. n_jobs=-1 uses all cores."""
    penalizers = penalizers or [0.1, 0.5, 1.0, 2.0, 5.0]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_cox_tv_one)(df_train, feat_cols, df_val, horizon, p) for p in penalizers
    )
    best_auc, best_pen, best_ctv = -1, None, None
    for p, ctv, auc in results:
        if ctv is not None and auc > best_auc:
            best_auc, best_pen, best_ctv = auc, p, ctv
    if best_ctv is None:
        raise RuntimeError("Cox TV failed for all penalizers")
    return best_ctv, best_pen, best_auc


def fit_cox_tv_prepay(
    df_long: pd.DataFrame,
    feat_cols: list,
    penalizer: float = 0.01,
) -> CoxTimeVaryingFitter:
    """Fit Cox TV for prepayment (competing risks; Slides 77, 83–84). Cause-specific hazard ϖ."""
    return fit_cox_tv(df_long, feat_cols, penalizer=penalizer, event_col="event_prepay")


def predict_pp_at_horizon_tv(
    ctv_prepay: CoxTimeVaryingFitter,
    df_long: pd.DataFrame,
    feat_cols: list,
    horizon: float,
) -> np.ndarray:
    """PP(0, horizon) = 1 - S_prepay(horizon|X)."""
    return predict_pd_at_horizon_tv(ctv_prepay, df_long, feat_cols, horizon)


def predict_cif_default_tv(
    ctv_default: CoxTimeVaryingFitter,
    ctv_prepay: CoxTimeVaryingFitter,
    df_long: pd.DataFrame,
    feat_cols: list,
    horizon: float,
) -> np.ndarray:
    """Cumulative incidence of default (CIF) in competing risks (Slides 77, 83–84).
    Frozen-X approximation for Phase C / simple use."""
    pd_d = predict_pd_at_horizon_tv(ctv_default, df_long, feat_cols, horizon)
    pd_p = predict_pd_at_horizon_tv(ctv_prepay, df_long, feat_cols, horizon)
    return np.clip(pd_d * (1.0 - pd_p), 0.0, 1.0)


def predict_cif_default_tv_path(
    ctv_default: CoxTimeVaryingFitter,
    ctv_prepay: CoxTimeVaryingFitter,
    df_long: pd.DataFrame,
    feat_cols: list,
    horizon: float,
) -> np.ndarray:
    """Cumulative incidence of default (CIF) in competing risks using projected interval paths.
    CIF_D(T) = ∫_0^T S_both(u) λ_D(u|X) du; S_both = S_D*S_P under cause-specific independence."""
    df = _prepare_tv_prediction_df(df_long, feat_cols, horizon)
    if df.empty:
        return np.array([], dtype=float)
    id_order = pd.Index(df["id"].drop_duplicates())
    df = df.sort_values(["id", "start", "stop"]).reset_index(drop=True)

    h_d = _tv_partial_hazard(ctv_default, df) * _interval_cumhaz(ctv_default, df)
    h_p = _tv_partial_hazard(ctv_prepay, df) * _interval_cumhaz(ctv_prepay, df)

    cif_by_id = {}
    cur_id = None
    surv = 1.0
    cif = 0.0
    for loan_id, hd, hp in zip(df["id"].to_numpy(), h_d, h_p):
        if loan_id != cur_id:
            if cur_id is not None:
                cif_by_id[cur_id] = cif
            cur_id = loan_id
            surv = 1.0
            cif = 0.0
        h_tot = max(float(hd) + float(hp), 0.0)
        if h_tot <= 0:
            continue
        p_def = (1.0 - np.exp(-h_tot)) * (float(hd) / h_tot)
        cif += surv * p_def
        surv *= np.exp(-h_tot)
    if cur_id is not None:
        cif_by_id[cur_id] = cif
    return (
        pd.Series(cif_by_id)
        .reindex(id_order, fill_value=0.0)
        .to_numpy(dtype=float)
        .clip(0.0, 1.0)
    )


def fit_logistic(
    X: pd.DataFrame,
    y: pd.Series,
    C: float = 1.0,
) -> LogisticRegression:
    """Fit logistic regression."""
    lr = LogisticRegression(C=C, max_iter=2000, random_state=42, solver="lbfgs")
    lr.fit(X, y)
    return lr


def fit_rf(
    X: pd.DataFrame,
    y: pd.Series,
    n_estimators: int = 200,
    max_depth: int = 10,
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """Fit random forest."""
    rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state, n_jobs=n_jobs)
    rf.fit(X, y)
    return rf


def fit_xgb_model(
    X: pd.DataFrame,
    y: pd.Series,
    n_estimators: int = 200,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    random_state: int = 42,
) -> Any:
    """Fit XGBoost classifier."""
    if not HAS_XGB:
        raise ImportError("xgboost not installed")
    model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
    )
    model.fit(X, y)
    return model


def tune_cox(
    X_train: pd.DataFrame,
    d_train: pd.Series,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    d_val: pd.Series,
    y_val: pd.Series,
    penalizers: list = None,
    horizon: float = HORIZON_5YR,
) -> Tuple[CoxPHFitter, float, float]:
    """Tune Cox penalizer; return best model, best penalizer, val AUC."""
    penalizers = penalizers or [0.1, 0.5, 1.0, 2.0, 5.0]
    best_auc, best_pen, best_cph = -1, None, None
    for p in penalizers:
        try:
            cph = fit_cox(X_train, d_train, y_train, penalizer=p)
            pred = predict_pd_at_horizon(cph, X_val, horizon)
            auc = roc_auc_score(y_val, pred)
            if auc > best_auc:
                best_auc, best_pen, best_cph = auc, p, cph
        except Exception:
            continue
    if best_cph is None:
        raise RuntimeError("Cox failed for all penalizers; try dropping more features")
    return best_cph, best_pen, best_auc


def _fit_logistic_one(X_train, y_train, X_val, y_val, C):
    """Fit one logistic C; return (C, lr, auc)."""
    lr = fit_logistic(X_train, y_train, C=C)
    auc = roc_auc_score(y_val, lr.predict_proba(X_val)[:, 1])
    return C, lr, auc


def tune_logistic(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    C_values: list = None,
    n_jobs: int = -1,
) -> Tuple[LogisticRegression, float, float]:
    """Tune logistic C; return best model, best C, val AUC. n_jobs=-1 uses all cores."""
    C_values = C_values or [0.01, 0.1, 1.0, 10.0]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_logistic_one)(X_train, y_train, X_val, y_val, C) for C in C_values
    )
    best_auc, best_C, best_lr = -1, None, None
    for C, lr, auc in results:
        if auc > best_auc:
            best_auc, best_C, best_lr = auc, C, lr
    return best_lr, best_C, best_auc


def _fit_rf_one(X_train, y_train, X_val, y_val, n, d):
    """Fit one RF config; return (n, d, rf, auc)."""
    rf = fit_rf(X_train, y_train, n_estimators=n, max_depth=d)
    auc = roc_auc_score(y_val, rf.predict_proba(X_val)[:, 1])
    return n, d, rf, auc


def tune_rf(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    param_grid: dict = None,
    n_jobs: int = -1,
) -> Tuple[RandomForestClassifier, Dict, float]:
    """Tune RF; return best model, best params, val AUC. n_jobs=-1 uses all cores."""
    param_grid = param_grid or {"n_estimators": [100, 200], "max_depth": [8, 10, 12]}
    combs = [(n, d) for n in param_grid.get("n_estimators", [200]) for d in param_grid.get("max_depth", [10])]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_rf_one)(X_train, y_train, X_val, y_val, n, d) for n, d in combs
    )
    best_auc, best_params, best_rf = -1, None, None
    for n, d, rf, auc in results:
        if auc > best_auc:
            best_auc, best_params, best_rf = auc, {"n_estimators": n, "max_depth": d}, rf
    return best_rf, best_params, best_auc


def _fit_xgb_one(X_train, y_train, X_val, y_val, n, d, lr):
    """Fit one XGB config; return (n, d, lr, m, auc)."""
    m = fit_xgb_model(X_train, y_train, n_estimators=n, max_depth=d, learning_rate=lr)
    auc = roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])
    return n, d, lr, m, auc


def tune_xgb(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    param_grid: dict = None,
    n_jobs: int = -1,
) -> Tuple[Any, Dict, float]:
    """Tune XGB; return best model, best params, val AUC. n_jobs=-1 uses all cores."""
    if not HAS_XGB:
        return None, {}, -1
    param_grid = param_grid or {"n_estimators": [100, 200], "max_depth": [4, 6], "learning_rate": [0.05, 0.1]}
    combs = [(n, d, lr) for n in param_grid.get("n_estimators", [200]) for d in param_grid.get("max_depth", [6])
             for lr in param_grid.get("learning_rate", [0.1])]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_xgb_one)(X_train, y_train, X_val, y_val, n, d, lr) for n, d, lr in combs
    )
    best_auc, best_params, best_m = -1, None, None
    for n, d, lr, m, auc in results:
        if auc > best_auc:
            best_auc = auc
            best_params = {"n_estimators": n, "max_depth": d, "learning_rate": lr}
            best_m = m
    return best_m, best_params or {}, best_auc


# --- Discrete-time hazard (long format) for Logistic, RF, XGB ---


def predict_pd_from_discrete_hazard(
    model: Any,
    df_long: pd.DataFrame,
    feat_cols: list,
    horizon: float,
) -> np.ndarray:
    """
    PD(0,T) = 1 - ∏(1 - h_k) from discrete hazard model.
    Each row in df_long is one loan-interval; model predicts h_k = P(default in interval k | at risk).
    Returns array in same order as df_long["id"].unique().
    """
    df = df_long[df_long["stop"] <= horizon].copy()
    id_order = df_long["id"].unique()
    if df.empty:
        return np.zeros(len(id_order), dtype=float)
    probs = model.predict_proba(df[feat_cols])[:, 1]
    df["_h"] = probs
    surv = (1 - df["_h"]).groupby(df["id"], sort=False).prod()
    surv = surv.reindex(id_order, fill_value=1.0)
    return np.clip(1.0 - surv.to_numpy(dtype=float), 0.0, 1.0)
