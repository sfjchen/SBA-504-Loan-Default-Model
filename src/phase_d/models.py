"""LGD models: Tobit (two-limit), OLS benchmark, Beta regression fallback."""
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

try:
    import statsmodels.api as sm
    HAS_STATS = True
except ImportError:
    HAS_STATS = False


def _add_const(X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(X)), X])


def tobit_neg_loglik(params: np.ndarray, X: np.ndarray, y: np.ndarray,
                     left: float = 0.0, right: float = 1.0) -> float:
    """Two-limit Tobit neg log-likelihood. params = [intercept, beta..., log_sigma]."""
    n_feat = X.shape[1]
    beta = params[:n_feat]
    log_sigma = params[n_feat]
    sigma = np.exp(log_sigma)
    if sigma <= 1e-10:
        return 1e10
    xb = X @ beta
    z = (y - xb) / sigma
    z_left = (left - xb) / sigma
    z_right = (right - xb) / sigma

    ll = 0.0
    uncens = (y > left) & (y < right)
    left_cens = (y <= left)
    right_cens = (y >= right)

    if uncens.any():
        ll += np.sum(stats.norm.logpdf(y[uncens], loc=xb[uncens], scale=sigma))
    if left_cens.any():
        ll += np.sum(stats.norm.logcdf(z_left[left_cens]))
    if right_cens.any():
        ll += np.sum(stats.norm.logsf(z_right[right_cens]))
    return -ll


def fit_tobit(X: pd.DataFrame, y: pd.Series) -> dict:
    """Fit two-limit Tobit via MLE. Returns dict with beta, sigma, X_with_const."""
    X_arr = np.asarray(X, dtype=float)
    X_const = _add_const(X_arr)
    y_arr = np.asarray(y, dtype=float).ravel()
    n_feat = X_const.shape[1]
    # Init: OLS then scale residual std
    ols_b = np.linalg.lstsq(X_const, y_arr, rcond=None)[0]
    resid = y_arr - X_const @ ols_b
    resid_clip = np.clip(resid, -3, 3)
    sigma_init = max(np.std(resid_clip), 0.1)
    params_init = np.concatenate([ols_b, [np.log(sigma_init)]])

    res = minimize(
        tobit_neg_loglik,
        params_init,
        args=(X_const, y_arr),
        method="L-BFGS-B",
        options={"maxiter": 2000},
    )
    if not res.success:
        raise RuntimeError(f"Tobit MLE failed: {res.message}")
    beta = res.x[:n_feat]
    sigma = np.exp(res.x[n_feat])
    return {"beta": beta, "sigma": sigma, "X_const": X_const, "n_feat": n_feat}


def predict_tobit(model: dict, X: pd.DataFrame) -> np.ndarray:
    """E[LGD|X] for two-limit Tobit: proper conditional expectation."""
    X_arr = np.asarray(X, dtype=float)
    X_const = _add_const(X_arr)
    beta, sigma = model["beta"], model["sigma"]
    xb = X_const @ beta
    z_lo = -xb / sigma
    z_hi = (1 - xb) / sigma
    phi_lo, phi_hi = stats.norm.pdf(z_lo), stats.norm.pdf(z_hi)
    Phi_lo, Phi_hi = stats.norm.cdf(z_lo), stats.norm.cdf(z_hi)
    p_mid = Phi_hi - Phi_lo
    # E[y|0<y*<1] = xb + sigma * (phi_lo - phi_hi) / p_mid; avoid divide-by-near-zero
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_p = np.maximum(p_mid, 1e-8)
        ratio = np.where(safe_p > 1e-8, (phi_lo - phi_hi) / safe_p, 0.0)
    e_mid = np.where(p_mid > 1e-8, np.clip(xb + sigma * ratio, 0, 1), np.clip(xb, 0, 1))
    e_mid = np.where(np.isfinite(e_mid), e_mid, np.clip(xb, 0, 1))
    # E[y|X] = P(0<y*<1)*E[y|0<y*<1] + P(y*>=1)*1
    pred = np.clip(p_mid * e_mid + (1 - Phi_hi), 0, 1)
    return pred


def fit_ols(X: pd.DataFrame, y: pd.Series) -> Any:
    """OLS benchmark."""
    if HAS_STATS:
        X_sm = sm.add_constant(X, has_constant="add")
        return sm.OLS(y, X_sm).fit()
    X_const = _add_const(np.asarray(X, dtype=float))
    beta = np.linalg.lstsq(X_const, y, rcond=None)[0]
    return {"beta": beta, "X_const": X_const}


def predict_ols(model: Any, X: pd.DataFrame) -> np.ndarray:
    """OLS prediction, clipped to [0,1]."""
    if HAS_STATS:
        X_sm = sm.add_constant(X, has_constant="add")
        return np.clip(model.predict(X_sm), 0, 1)
    X_const = _add_const(np.asarray(X, dtype=float))
    return np.clip(X_const @ model["beta"], 0, 1)


