"""Phase E pipeline: sample 1000, run Monte Carlo, VaR/ES, and forecast macro paths."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .simulate import (
    HORIZON_5YR,
    HORIZON_10YR,
    apply_scenario,
    apply_scenario_to_path,
    bootstrap_var_es,
    calculate_var_confidence_interval,
    forecast_macro_geo_path,
    get_current_macro_geo,
    run_monte_carlo,
    summarize_macro_path,
    var_es,
)

from ..config import ROOT, PHASE_E_OUT, PHASE_D_OUT, ENCODED_CSV, MERGED_CSV
BASE = ROOT
OUT_DIR = PHASE_E_OUT
CACHE_DIRNAME = "cache"
META_NAME = "run_metadata.json"
PHASE_C_CACHE = "phase_c_models.pkl"
PHASE_D_CACHE = "phase_d_artifacts.pkl"
N_PORTFOLIO = 1000
N_TRIALS = 10000
SEED = 42
MAX_LOANS = None  # Full sample (~182k); align with phase_c.run
LOSS_FILES = {
    "losses_5yr": "losses_5yr.npy",
    "losses_10yr": "losses_10yr.npy",
    "losses_5yr_frozen": "losses_5yr_frozen.npy",
    "losses_10yr_frozen": "losses_10yr_frozen.npy",
    "losses_recession_5yr": "losses_recession_5yr.npy",
    "losses_recession_10yr": "losses_recession_10yr.npy",
}


def _file_meta(path: Path) -> dict:
    """Basic file fingerprint for reuse checks."""
    return {
        "path": str(path),
        "exists": path.exists(),
        "size": path.stat().st_size if path.exists() else None,
        "mtime_ns": path.stat().st_mtime_ns if path.exists() else None,
    }


def _phase_e_config(use_cox_tv: bool, max_loans: int | None, forecast_method: str) -> dict:
    """Serializable Phase E run config."""
    return {
        "use_cox_tv": bool(use_cox_tv),
        "max_loans": max_loans,
        "forecast_method": forecast_method,
        "n_portfolio": N_PORTFOLIO,
        "n_trials": N_TRIALS,
        "seed": SEED,
        "horizons": [HORIZON_5YR, HORIZON_10YR],
        "data_files": {
            "encoded": _file_meta(ENCODED_CSV),
            "merged": _file_meta(MERGED_CSV),
        },
    }


def _build_lgd_features(
    df_test: pd.DataFrame,
    feat_d: list,
    scaler_d,
    snapshot: dict,
) -> pd.DataFrame:
    """Build scaled LGD design matrix under a chosen macro snapshot."""
    df = df_test.copy()
    if "log_GrossApproval" not in df.columns and "GrossApproval" in df.columns:
        df["log_GrossApproval"] = np.log1p(df["GrossApproval"].clip(lower=1))
    if "ThirdPartyDollars" in df.columns:
        df["ThirdPartyDollars"] = df["ThirdPartyDollars"].fillna(0)
    X_lgd = df.reindex(columns=feat_d).fillna(0)
    for c, v in snapshot.items():
        if c in X_lgd.columns:
            X_lgd[c] = v
    return pd.DataFrame(scaler_d.transform(X_lgd), columns=feat_d, index=X_lgd.index)


def _set_scaled_snapshot(X: pd.DataFrame, feat_cols: list, scaler, snapshot: dict) -> pd.DataFrame:
    """Inject one static macro snapshot into an already scaled feature matrix."""
    X_out = X.copy()
    for c, v in snapshot.items():
        if c in X_out.columns and c in feat_cols:
            i = feat_cols.index(c)
            X_out[c] = (v - scaler.mean_[i]) / scaler.scale_[i]
    return X_out


def _metrics_rows(losses: np.ndarray, total_exp: float, horizon: str, label: str = "") -> list[dict]:
    """Risk metric rows for a loss sample."""
    rows = []
    loss_pct = losses / total_exp
    for alpha in [0.95, 0.99]:
        v, e = var_es(losses, alpha)
        v_pct, e_pct = var_es(loss_pct, alpha)
        v_lo, v_hi = calculate_var_confidence_interval(losses, confidence_level=alpha)
        (_, _), (e_lo, e_hi) = bootstrap_var_es(losses, alpha, seed=SEED)
        rows.append(
            {
                "method": label,
                "horizon": horizon,
                "alpha": alpha,
                "VaR": v,
                "VaR_pct": v_pct * 100,
                "ES": e,
                "ES_pct": e_pct * 100,
                "VaR_lo": v_lo,
                "VaR_hi": v_hi,
                "ES_lo": e_lo,
                "ES_hi": e_hi,
            }
        )
    return rows


def _loss_summary(losses_5: np.ndarray, losses_10: np.ndarray, label: str = "") -> pd.DataFrame:
    """Compact loss-distribution summary table."""
    rows = []
    for horizon, losses in [("5yr", losses_5), ("10yr", losses_10)]:
        rows.append(
            {
                "method": label,
                "horizon": horizon,
                "mean": losses.mean(),
                "std": losses.std(),
                "median": np.median(losses),
                "p95": np.percentile(losses, 95),
                "p99": np.percentile(losses, 99),
            }
        )
    return pd.DataFrame(rows)


def _cache_dir(out_dir: Path) -> Path:
    """Cache directory under the output folder."""
    return out_dir / CACHE_DIRNAME


def _meta_path(out_dir: Path) -> Path:
    """Path for Phase E run metadata."""
    return _cache_dir(out_dir) / META_NAME


def _load_phase_e_meta(out_dir: Path) -> dict | None:
    """Read saved Phase E metadata if available."""
    path = _meta_path(out_dir)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _loss_path(out_dir: Path, key: str) -> Path:
    """Resolve one cached losses file path."""
    return _cache_dir(out_dir) / LOSS_FILES[key]


def _has_loss_cache(out_dir: Path) -> bool:
    """Whether all reusable Phase E loss arrays exist."""
    return all(_loss_path(out_dir, k).exists() for k in LOSS_FILES)


def _save_phase_e_meta(out_dir: Path, meta: dict) -> None:
    """Persist run metadata for future reuse checks."""
    cache_dir = _cache_dir(out_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    _meta_path(out_dir).write_text(json.dumps(meta, indent=2))


def _save_loss_cache(out_dir: Path, losses: dict[str, np.ndarray]) -> None:
    """Persist loss arrays for direct reuse in later steps."""
    cache_dir = _cache_dir(out_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for key, arr in losses.items():
        np.save(_loss_path(out_dir, key), arr)


def _load_loss_cache(out_dir: Path) -> dict[str, np.ndarray]:
    """Load saved loss arrays."""
    return {key: np.load(_loss_path(out_dir, key)) for key in LOSS_FILES}


def _phase_c_cache_path(out_dir: Path) -> Path:
    """Phase C model cache path for Phase E reuse."""
    return _cache_dir(out_dir) / PHASE_C_CACHE


def _phase_d_cache_path(out_dir: Path) -> Path:
    """Phase D artifact cache path for Phase E reuse."""
    return _cache_dir(out_dir) / PHASE_D_CACHE


def _load_phase_c_artifacts(out_dir: Path, cfg: dict) -> dict | None:
    """Load cached Phase C fit/scaling/sample artifacts if metadata matches."""
    meta = _load_phase_e_meta(out_dir)
    path = _phase_c_cache_path(out_dir)
    if meta is None or meta.get("config") != cfg or not path.exists():
        return None
    try:
        with path.open("rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _save_phase_c_artifacts(out_dir: Path, artifacts: dict) -> None:
    """Persist fitted Phase C artifacts for reuse."""
    cache_dir = _cache_dir(out_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with _phase_c_cache_path(out_dir).open("wb") as f:
        pickle.dump(artifacts, f)


def _load_phase_d_artifacts(out_dir: Path, cfg: dict) -> dict | None:
    """Load cached Phase D artifacts if metadata matches."""
    meta = _load_phase_e_meta(out_dir)
    path = _phase_d_cache_path(out_dir)
    if meta is None or meta.get("config") != cfg or not path.exists():
        return None
    try:
        with path.open("rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _save_phase_d_artifacts(out_dir: Path, artifacts: dict) -> None:
    """Persist Phase D artifacts for reuse."""
    cache_dir = _cache_dir(out_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with _phase_d_cache_path(out_dir).open("wb") as f:
        pickle.dump(artifacts, f)


def _result_from_cache(out_dir: Path) -> dict:
    """Return Phase E result bundle from cached loss arrays/output tables."""
    losses = _load_loss_cache(out_dir)
    tbl = pd.read_csv(out_dir / "tables" / "var_es_results.csv")
    meta = _load_phase_e_meta(out_dir) or {}
    total_exp = float(meta.get("total_exp", 0.0))
    return {
        "cph": None,
        "lgd_model": None,
        "losses_5yr": losses["losses_5yr"],
        "losses_10yr": losses["losses_10yr"],
        "losses_5yr_frozen": losses["losses_5yr_frozen"],
        "losses_10yr_frozen": losses["losses_10yr_frozen"],
        "results": tbl,
        "total_exp": total_exp,
        "forecast_method": meta.get("config", {}).get("forecast_method", "ar1"),
        "reuse_mode": "loss_cache",
    }


def run_pipeline(
    out_dir: Path = None,
    use_cox_tv: bool = True,
    max_loans: int = None,
    forecast_method: str = "ar1",
    reuse_existing: bool = True,
) -> dict:
    """Full Phase E pipeline with forecasted macro path and frozen baseline."""
    max_loans = max_loans if max_loans is not None else MAX_LOANS
    out_dir = out_dir or OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(exist_ok=True)
    cfg = _phase_e_config(use_cox_tv, max_loans, forecast_method)

    if reuse_existing:
        meta = _load_phase_e_meta(out_dir)
        if meta is not None and meta.get("config") == cfg and _has_loss_cache(out_dir):
            print("Phase E: reusing cached loss outputs (matching config).")
            return _result_from_cache(out_dir)

    print("Phase E: preparing long format...")
    from ..phase_c.prepare import build_long_format_for_prediction, prepare_features, prepare_features_long
    from ..phase_c.models import (
        fit_cox,
        fit_cox_tv,
        fit_cox_tv_prepay,
        predict_cif_default_tv_path,
        predict_pd_at_horizon,
        predict_pd_at_horizon_tv_path,
    )
    from ..phase_d.prepare import prepare_lgd
    from ..phase_d.models import predict_tobit
    from ..phase_d.run import run_pipeline as run_d

    cached_c = _load_phase_c_artifacts(out_dir, cfg) if reuse_existing else None
    if cached_c is not None:
        print("Phase E: reusing cached Phase C artifacts.")
        cph = cached_c["cph"]
        cph_prepay = cached_c["cph_prepay"]
        feat_c = cached_c["feat_c"]
        scaler_c = cached_c["scaler_c"]
        cph_is_tv = cached_c["cph_is_tv"]
        if cph_is_tv:
            _, _, df_test_long, _, _, df_full = prepare_features_long(max_loans=max_loans)
        else:
            _, _, X_test, _, _, _, _, _, _, _, _, df_full = prepare_features()
    else:
        cph_prepay = None
        if use_cox_tv:
            df_train_long, df_val_long, df_test_long, feat_c, scaler_c, df_full = prepare_features_long(max_loans=max_loans)
            df_trainval_long = pd.concat([df_train_long, df_val_long])
            print("Phase E: fitting Cox TV default (~3-5 min)...")
            cph = fit_cox_tv(df_trainval_long, feat_c, penalizer=0.1)
            if "event_prepay" in df_trainval_long.columns:
                try:
                    print("Phase E: fitting Cox TV prepayment (competing risk)...")
                    cph_prepay = fit_cox_tv_prepay(df_trainval_long, feat_c, penalizer=0.1)
                    print("  Prepayment Cox fitted; using CIF for PD in Monte Carlo.")
                except Exception:
                    cph_prepay = None
            cph_is_tv = True
        else:
            X_train, X_val, X_test, y_train, y_val, y_test, feat_c, scaler_c, d_train, d_val, d_test, df_full = prepare_features()
            X_trainval = pd.concat([X_train, X_val])
            y_trainval = pd.concat([y_train, y_val])
            d_trainval = pd.concat([d_train, d_val])
            cph = fit_cox(X_trainval, d_trainval, y_trainval, penalizer=0.5)
            cph_is_tv = False
        _save_phase_c_artifacts(
            out_dir,
            {"cph": cph, "cph_prepay": cph_prepay, "feat_c": feat_c, "scaler_c": scaler_c, "cph_is_tv": cph_is_tv},
        )

    print("Phase E: preparing Phase D inputs...")
    _, _, _, _, _, _, feat_d, scaler_d, _ = prepare_lgd()
    cached_d = _load_phase_d_artifacts(out_dir, cfg) if reuse_existing else None
    if cached_d is not None:
        print("Phase E: reusing cached Phase D artifacts.")
        lgd_model = cached_d["lgd_model"]
        feat_d = cached_d["feat_d"]
        scaler_d = cached_d["scaler_d"]
    else:
        print("Phase E: running Phase D (LGD)...")
        d_out = run_d(out_dir=PHASE_D_OUT, reuse_existing=reuse_existing)
        lgd_model = d_out["tobit"]
        feat_d = d_out["feat_cols"]
        scaler_d = d_out["scaler"]
        _save_phase_d_artifacts(out_dir, {"lgd_model": lgd_model, "feat_d": feat_d, "scaler_d": scaler_d})

    rng = np.random.default_rng(SEED)
    if cph_is_tv:
        if cached_c is not None:
            test_ids_all = df_test_long["id"].unique()
        else:
            test_ids_all = df_test_long["id"].unique()
        n_sample = min(N_PORTFOLIO, len(test_ids_all))
        meta = _load_phase_e_meta(out_dir) if reuse_existing else None
        if meta is not None and meta.get("config") == cfg and "sample_ids" in meta:
            idx_sample = np.asarray(meta["sample_ids"])
        else:
            idx_sample = rng.choice(test_ids_all, size=n_sample, replace=False)
        df_test = df_full.loc[idx_sample].copy()
    else:
        X_train, X_val, X_test, _, _, _, feat_c, scaler_c, _, _, _, df_full = prepare_features()
        n_sample = min(N_PORTFOLIO, len(X_test))
        meta = _load_phase_e_meta(out_dir) if reuse_existing else None
        if meta is not None and meta.get("config") == cfg and "sample_ids" in meta:
            idx_sample = np.asarray(meta["sample_ids"])
        else:
            idx_sample = rng.choice(X_test.index, size=n_sample, replace=False)
        X_cox_frozen = X_test.loc[idx_sample].copy()
        df_test = df_full.loc[idx_sample].copy()

    current = get_current_macro_geo(df_full)
    forecast_path_5 = forecast_macro_geo_path(df_full, HORIZON_5YR, forecast_method=forecast_method)
    forecast_path_10 = forecast_macro_geo_path(df_full, HORIZON_10YR, forecast_method=forecast_method)
    forecast_snap_5 = summarize_macro_path(forecast_path_5, agg="mean")
    forecast_snap_10 = summarize_macro_path(forecast_path_10, agg="mean")
    frozen_snap = dict(current)

    if cph_is_tv:
        if cph_prepay is not None:
            predict_fn = lambda m, X, h: predict_cif_default_tv_path(cph, cph_prepay, X, feat_c, h)
        else:
            predict_fn = lambda m, X, h: predict_pd_at_horizon_tv_path(m, X, feat_c, h)
    else:
        X_cox_frozen = _set_scaled_snapshot(X_cox_frozen, feat_c, scaler_c, frozen_snap)
        predict_fn = predict_pd_at_horizon

    gross_approval = df_test["GrossApproval"].to_numpy(dtype=float)
    total_exp = float(gross_approval.sum())

    def build_cox_input(months: float, path: list[dict] | None, snapshot: dict) -> pd.DataFrame:
        if cph_is_tv:
            return build_long_format_for_prediction(df_test, feat_c, scaler_c, current, months, macro_path=path)
        return _set_scaled_snapshot(X_cox_frozen, feat_c, scaler_c, snapshot)

    print("Phase E: Monte Carlo VaR/ES with AR(1) macro path...")
    X_lgd_5 = _build_lgd_features(df_test, feat_d, scaler_d, forecast_snap_5)
    X_lgd_10 = _build_lgd_features(df_test, feat_d, scaler_d, forecast_snap_10)
    X_cox_5 = build_cox_input(HORIZON_5YR, forecast_path_5, forecast_snap_5)
    X_cox_10 = build_cox_input(HORIZON_10YR, forecast_path_10, forecast_snap_10)
    losses_5 = run_monte_carlo(X_cox_5, X_lgd_5, gross_approval, cph, predict_fn, lgd_model, predict_tobit, HORIZON_5YR, N_TRIALS, SEED)
    losses_10 = run_monte_carlo(X_cox_10, X_lgd_10, gross_approval, cph, predict_fn, lgd_model, predict_tobit, HORIZON_10YR, N_TRIALS, SEED)
    tbl = pd.DataFrame(_metrics_rows(losses_5, total_exp, "5yr", forecast_method) + _metrics_rows(losses_10, total_exp, "10yr", forecast_method))
    tbl.drop(columns=["method"]).to_csv(out_dir / "tables" / "var_es_results.csv", index=False)
    _loss_summary(losses_5, losses_10, forecast_method).drop(columns=["method"]).to_csv(
        out_dir / "tables" / "loss_distribution_summary.csv",
        index=False,
    )

    print("Phase E: frozen-X baseline for comparison...")
    X_lgd_frozen = _build_lgd_features(df_test, feat_d, scaler_d, frozen_snap)
    X_cox_frozen_5 = build_cox_input(HORIZON_5YR, None, frozen_snap)
    X_cox_frozen_10 = build_cox_input(HORIZON_10YR, None, frozen_snap)
    losses_frozen_5 = run_monte_carlo(X_cox_frozen_5, X_lgd_frozen, gross_approval, cph, predict_fn, lgd_model, predict_tobit, HORIZON_5YR, N_TRIALS, SEED)
    losses_frozen_10 = run_monte_carlo(X_cox_frozen_10, X_lgd_frozen, gross_approval, cph, predict_fn, lgd_model, predict_tobit, HORIZON_10YR, N_TRIALS, SEED)
    pd.DataFrame(
        _metrics_rows(losses_frozen_5, total_exp, "5yr", "freeze")
        + _metrics_rows(losses_frozen_10, total_exp, "10yr", "freeze")
    ).to_csv(out_dir / "tables" / "var_es_frozen_baseline.csv", index=False)
    _loss_summary(losses_frozen_5, losses_frozen_10, "freeze").to_csv(
        out_dir / "tables" / "loss_distribution_frozen_baseline.csv",
        index=False,
    )

    print("Phase E: recession scenario on forecast path...")
    recession_path_5 = apply_scenario_to_path(forecast_path_5, "recession")
    recession_path_10 = apply_scenario_to_path(forecast_path_10, "recession")
    recession_snap_5 = summarize_macro_path(recession_path_5, agg="mean")
    recession_snap_10 = summarize_macro_path(recession_path_10, agg="mean")
    X_lgd_recess_5 = _build_lgd_features(df_test, feat_d, scaler_d, recession_snap_5)
    X_lgd_recess_10 = _build_lgd_features(df_test, feat_d, scaler_d, recession_snap_10)
    X_cox_recess_5 = build_cox_input(HORIZON_5YR, recession_path_5 if cph_is_tv else None, recession_snap_5 if not cph_is_tv else apply_scenario(current, "recession"))
    X_cox_recess_10 = build_cox_input(HORIZON_10YR, recession_path_10 if cph_is_tv else None, recession_snap_10 if not cph_is_tv else apply_scenario(current, "recession"))
    losses_recess_5 = run_monte_carlo(X_cox_recess_5, X_lgd_recess_5, gross_approval, cph, predict_fn, lgd_model, predict_tobit, HORIZON_5YR, N_TRIALS, SEED)
    losses_recess_10 = run_monte_carlo(X_cox_recess_10, X_lgd_recess_10, gross_approval, cph, predict_fn, lgd_model, predict_tobit, HORIZON_10YR, N_TRIALS, SEED)
    scenario_rows = []
    for horizon, losses in [("5yr", losses_recess_5), ("10yr", losses_recess_10)]:
        for alpha in [0.95, 0.99]:
            v, e = var_es(losses, alpha)
            scenario_rows.append(
                {
                    "scenario": "recession",
                    "horizon": horizon,
                    "alpha": alpha,
                    "VaR": v,
                    "VaR_pct": 100 * v / total_exp,
                    "ES": e,
                    "ES_pct": 100 * e / total_exp,
                }
            )
    pd.DataFrame(scenario_rows).to_csv(out_dir / "tables" / "scenario_recession_var_es.csv", index=False)

    loss_cache = {
        "losses_5yr": losses_5,
        "losses_10yr": losses_10,
        "losses_5yr_frozen": losses_frozen_5,
        "losses_10yr_frozen": losses_frozen_10,
        "losses_recession_5yr": losses_recess_5,
        "losses_recession_10yr": losses_recess_10,
    }
    _save_loss_cache(out_dir, loss_cache)
    _save_phase_e_meta(
        out_dir,
        {
            "config": cfg,
            "sample_ids": [int(x) for x in np.asarray(idx_sample).tolist()],
            "total_exp": total_exp,
            "mode": {
                "forecast_method": forecast_method,
                "use_cox_tv": cph_is_tv,
                "baseline_saved": True,
                "recession_saved": True,
                "reuse_existing": bool(reuse_existing),
            },
        },
    )

    print("Phase E done.")
    return {
        "cph": cph,
        "lgd_model": lgd_model,
        "losses_5yr": losses_5,
        "losses_10yr": losses_10,
        "losses_5yr_frozen": losses_frozen_5,
        "losses_10yr_frozen": losses_frozen_10,
        "results": tbl,
        "total_exp": total_exp,
        "forecast_method": forecast_method,
        "reuse_mode": "fresh_compute",
    }


if __name__ == "__main__":
    run_pipeline()
