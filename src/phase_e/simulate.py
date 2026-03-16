"""Monte Carlo portfolio loss simulation: Cox PD, LGD, VaR, ES."""
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binom, truncnorm
from statsmodels.tsa.ar_model import AutoReg

BASE = Path(__file__).resolve().parent.parent
HORIZON_5YR = 60
HORIZON_10YR = 120
FORECAST_INTERVAL_MONTHS = 12
FORECAST_COLS = [
    "FEDFUNDS_at_approval",
    "AAA_at_approval",
    "JTSJOL_at_approval",
    "UMCSENT_at_approval",
    "T5YIFRM_at_approval",
    "PSAVERT_at_approval",
    "median_home_value_at_approval",
    "Unemployment_Rate_at_approval",
]


def apply_scenario(current: Dict[str, float], scenario: str) -> Dict[str, float]:
    """Apply stress scenario to macro. recession: Unemployment +2 pct, FEDFUNDS −1 pct (Slide 84 option 2)."""
    out = dict(current)
    if scenario == "recession":
        for k in ["Unemployment_Rate_at_approval", "Unemployment_Rate"]:
            if k in out:
                out[k] = out[k] + 2.0
        for k in ["FEDFUNDS_at_approval", "FEDFUNDS"]:
            if k in out:
                out[k] = max(0, out[k] - 1.0)
    return out


def get_current_macro_geo(df: pd.DataFrame) -> Dict[str, float]:
    """Current macro/geo: median of latest available (ApprovalYear >= 2024). Fallback: full df if no 2024 data."""
    macro_cols = ["FEDFUNDS_at_approval", "AAA_at_approval", "JTSJOL_at_approval",
                 "UMCSENT_at_approval", "T5YIFRM_at_approval", "PSAVERT_at_approval"]
    geo_cols = ["hh_median_income_filled", "median_home_value_at_approval", "Unemployment_Rate_at_approval"]
    # Use latest available: loans with ApprovalYear >= 2024 (2025 data in merged dataset)
    yr_col = "ApprovalYear" if "ApprovalYear" in df.columns else None
    if yr_col:
        latest = df[df[yr_col] >= 2024]
        use = latest if len(latest) > 0 else df
    else:
        use = df
    out = {}
    for c in macro_cols + geo_cols:
        if c in use.columns:
            out[c] = float(use[c].median())
    return out


def _forecast_steps(horizon_months: float) -> int:
    """Number of annual forecast steps needed for the horizon."""
    return max(1, int(np.ceil(float(horizon_months) / FORECAST_INTERVAL_MONTHS)))


def get_macro_history(df: pd.DataFrame) -> pd.DataFrame:
    """Annual macro history from approval-year medians of the merged loan panel."""
    if "ApprovalYear" not in df.columns:
        raise ValueError("ApprovalYear is required to build macro history")
    cols = [c for c in FORECAST_COLS if c in df.columns]
    hist = (
        df[["ApprovalYear"] + cols]
        .dropna(subset=["ApprovalYear"])
        .groupby("ApprovalYear", as_index=True)[cols]
        .median()
        .sort_index()
    )
    if hist.empty:
        raise ValueError("macro history is empty")
    return hist


def _forecast_ar1(series: pd.Series, steps: int) -> np.ndarray:
    """Simple autoregressive forecast with a robust flat fallback."""
    s = series.dropna().astype(float).reset_index(drop=True)
    if steps <= 0:
        return np.array([], dtype=float)
    if len(s) < 8 or s.nunique() <= 1:
        last = float(s.iloc[-1]) if len(s) else 0.0
        return np.repeat(last, steps)
    try:
        fit = AutoReg(s, lags=1, trend="c", old_names=False).fit()
        pred = np.asarray(fit.forecast(steps), dtype=float).reshape(-1)
        if len(pred) == steps and np.isfinite(pred).all():
            return pred
    except Exception:
        pass
    return np.repeat(float(s.iloc[-1]), steps)


def forecast_macro_geo_path(
    df: pd.DataFrame,
    horizon_months: float,
    forecast_method: str = "ar1",
) -> List[Dict[str, float]]:
    """Forecast annual macro/geo snapshots for each simulation interval."""
    steps = _forecast_steps(horizon_months)
    current = get_current_macro_geo(df)
    if forecast_method == "freeze":
        return [dict(current) for _ in range(steps)]

    hist = get_macro_history(df)
    forecasts = {}
    for c in hist.columns:
        forecasts[c] = _forecast_ar1(hist[c], steps)

    path = []
    for k in range(steps):
        point = dict(current)
        for c, vals in forecasts.items():
            point[c] = float(vals[k])
        path.append(point)
    return path


def summarize_macro_path(path: List[Dict[str, float]], agg: str = "mean") -> Dict[str, float]:
    """Collapse an interval path to a single snapshot for static models like LGD."""
    if not path:
        return {}
    keys = sorted({k for point in path for k in point})
    out = {}
    for k in keys:
        vals = [float(point[k]) for point in path if k in point]
        if not vals:
            continue
        out[k] = float(vals[-1] if agg == "last" else np.mean(vals))
    return out


def apply_scenario_to_path(path: List[Dict[str, float]], scenario: str) -> List[Dict[str, float]]:
    """Apply a deterministic stress scenario to each point on a macro path."""
    return [apply_scenario(point, scenario) for point in path]


def _draw_lgd(lgd_pred: np.ndarray, sigma: float, n: int, rng, use_truncated: bool = True) -> np.ndarray:
    """Draw LGD: truncated normal (proper Tobit) or clipped normal (approx)."""
    if use_truncated and sigma > 1e-10:
        a = (0 - lgd_pred) / sigma
        b = (1 - lgd_pred) / sigma
        return truncnorm.rvs(a, b, loc=lgd_pred, scale=sigma, size=n, random_state=rng)
    return np.clip(lgd_pred + rng.normal(0, sigma, n), 0, 1)


def run_monte_carlo(
    X_cox: pd.DataFrame,
    X_lgd: pd.DataFrame,
    gross_approval: np.ndarray,
    cph,
    predict_pd_at_horizon,
    lgd_model,
    predict_lgd,
    horizon_months: float,
    n_trials: int = 10000,
    seed: int = 42,
    use_truncated_lgd: bool = True,
) -> np.ndarray:
    """
    Monte Carlo: for each trial, draw D_i ~ Bernoulli(PD_i), LGD_i for defaults; sum losses.
    Returns array of portfolio losses (dollars) per trial.
    use_truncated_lgd: True = proper Tobit draw (truncated normal); False = E[LGD]+N(0,σ) clipped.
    """
    rng = np.random.default_rng(seed)
    n = len(gross_approval)
    pd_arr = predict_pd_at_horizon(cph, X_cox, horizon_months)
    lgd_pred = predict_lgd(lgd_model, X_lgd)
    sigma = lgd_model.get("sigma", 0.05) if isinstance(lgd_model, dict) else 0.05

    losses = np.zeros(n_trials)
    for k in range(n_trials):
        u = rng.uniform(0, 1, n)
        D = (u <= pd_arr).astype(float)
        lgd_draw = _draw_lgd(lgd_pred, sigma, n, rng, use_truncated_lgd)
        loss_per_loan = gross_approval * D * lgd_draw
        losses[k] = loss_per_loan.sum()
    return losses


def var_es(losses: np.ndarray, alpha: float) -> Tuple[float, float]:
    """VaR_alpha = alpha-quantile of loss; ES_alpha = mean of losses >= VaR (expected shortfall)."""
    var = float(np.quantile(losses, alpha))
    tail = losses[losses >= var]
    es = float(tail.mean()) if len(tail) > 0 else var
    return var, es


def calculate_var_confidence_interval(
    losses: np.ndarray,
    confidence_level: float = 0.95,
    ci_coverage: float = 0.95,
) -> Tuple[float, float]:
    """
    VaR CI using binomial order statistics (Slide 231).
    Losses are positive (higher = worse). Returns (lower, upper) for VaR at confidence_level.
    """
    r = np.sort(losses)
    n = len(r)
    if n == 0:
        raise ValueError("losses must be non-empty")
    p = confidence_level  # quantile prob (e.g. 0.95 for 95th percentile)
    m = int(round((n + 1) * p))
    m = max(1, min(n, m))
    for w in range(n):
        l = max(1, m - w)
        u = min(n, m + w)
        cov = binom.cdf(u - 1, n, p) - binom.cdf(l - 1, n, p)
        if cov >= ci_coverage:
            return (float(r[l - 1]), float(r[u - 1]))
    return (float(r[0]), float(r[-1]))


def bootstrap_var_es(losses: np.ndarray, alpha: float, n_boot: int = 1000, seed: int = 42) -> Tuple[Tuple, Tuple]:
    """Bootstrap 95% CI for VaR and ES."""
    rng = np.random.default_rng(seed)
    n = len(losses)
    var_arr, es_arr = [], []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        v, e = var_es(losses[idx], alpha)
        var_arr.append(v)
        es_arr.append(e)
    var_lo, var_hi = np.percentile(var_arr, [2.5, 97.5])
    es_lo, es_hi = np.percentile(es_arr, [2.5, 97.5])
    return (float(var_lo), float(var_hi)), (float(es_lo), float(es_hi))
