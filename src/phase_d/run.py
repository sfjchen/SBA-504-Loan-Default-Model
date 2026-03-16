"""Phase D pipeline: prepare, fit Tobit+OLS, evaluate."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .prepare import prepare_lgd
from .models import fit_tobit, predict_tobit, fit_ols, predict_ols
from .evaluate import evaluate_lgd, mae, r2

from ..config import ROOT, PHASE_D_OUT, MERGED_CSV, ENCODED_CSV
BASE = ROOT
OUT_DIR = PHASE_D_OUT
CACHE_DIRNAME = "cache"
META_NAME = "run_metadata.json"
TOBIT_NAME = "tobit.pkl"
OLS_NAME = "ols.pkl"
SCALER_NAME = "scaler.pkl"
FEAT_NAME = "feat_cols.json"


def _file_meta(path: Path) -> dict:
    """Basic fingerprint for reuse checks."""
    return {
        "path": str(path),
        "exists": path.exists(),
        "size": path.stat().st_size if path.exists() else None,
        "mtime_ns": path.stat().st_mtime_ns if path.exists() else None,
    }


def _config(pool_trainval: bool) -> dict:
    """Serializable Phase D run configuration."""
    return {
        "pool_trainval": bool(pool_trainval),
        "data_files": {
            "encoded": _file_meta(ENCODED_CSV),
            "merged": _file_meta(MERGED_CSV),
        },
    }


def _load_cached(out_dir: Path, cfg: dict) -> dict | None:
    """Load cached Phase D artifacts when metadata matches."""
    cache_dir = out_dir / CACHE_DIRNAME
    meta_path = cache_dir / META_NAME
    need = [cache_dir / TOBIT_NAME, cache_dir / OLS_NAME, cache_dir / SCALER_NAME, cache_dir / FEAT_NAME]
    if not meta_path.exists() or not all(p.exists() for p in need):
        return None
    try:
        meta = json.loads(meta_path.read_text())
        if meta.get("config") != cfg:
            return None
        with (cache_dir / TOBIT_NAME).open("rb") as f:
            tobit = pickle.load(f)
        with (cache_dir / OLS_NAME).open("rb") as f:
            ols = pickle.load(f)
        with (cache_dir / SCALER_NAME).open("rb") as f:
            scaler = pickle.load(f)
        feat_cols = json.loads((cache_dir / FEAT_NAME).read_text())
        return {"tobit": tobit, "ols": ols, "scaler": scaler, "feat_cols": feat_cols}
    except Exception:
        return None


def _save_cached(out_dir: Path, cfg: dict, tobit, ols, scaler, feat_cols: list) -> None:
    """Persist Phase D artifacts plus metadata for reuse."""
    cache_dir = out_dir / CACHE_DIRNAME
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / TOBIT_NAME).open("wb") as f:
        pickle.dump(tobit, f)
    with (cache_dir / OLS_NAME).open("wb") as f:
        pickle.dump(ols, f)
    with (cache_dir / SCALER_NAME).open("wb") as f:
        pickle.dump(scaler, f)
    (cache_dir / FEAT_NAME).write_text(json.dumps(list(feat_cols), indent=2))
    (cache_dir / META_NAME).write_text(json.dumps({"config": cfg}, indent=2))


def run_pipeline(out_dir: Path = None, pool_trainval: bool = False, reuse_existing: bool = True) -> dict:
    """Full Phase D pipeline."""
    out_dir = out_dir or OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(exist_ok=True)
    cfg = _config(pool_trainval)

    X_train, X_val, X_test, y_train, y_val, y_test, feat_cols, scaler, df_def = prepare_lgd()

    cached = _load_cached(out_dir, cfg) if reuse_existing else None
    if cached is not None:
        tobit = cached["tobit"]
        ols = cached["ols"]
    else:
        # Fit Tobit and OLS
        tobit = fit_tobit(X_train, y_train)
        ols = fit_ols(X_train, y_train)

        # Optional: pool train+val for final fit (plan suggests for small val)
        if pool_trainval:
            X_tv = pd.concat([X_train, X_val])
            y_tv = pd.concat([y_train, y_val])
            tobit = fit_tobit(X_tv, y_tv)
            ols = fit_ols(X_tv, y_tv)
        _save_cached(out_dir, cfg, tobit, ols, scaler, feat_cols)

    pred_train_t = predict_tobit(tobit, X_train)
    pred_val_t = predict_tobit(tobit, X_val)
    pred_test_t = predict_tobit(tobit, X_test)
    pred_train_o = predict_ols(ols, X_train)
    pred_val_o = predict_ols(ols, X_val)
    pred_test_o = predict_ols(ols, X_test)

    # Evaluate
    evaluate_lgd(
        y_train.values, y_val.values, y_test.values,
        pred_train_t, pred_val_t, pred_test_t,
        out_dir,
    )
    rows_t = [{"model": "Tobit", "split": s, "MAE": mae(y, p), "R2": r2(y, p)}
              for s, y, p in [("train", y_train, pred_train_t), ("val", y_val, pred_val_t), ("test", y_test, pred_test_t)]]
    rows_o = [{"model": "OLS", "split": s, "MAE": mae(y, p), "R2": r2(y, p)}
              for s, y, p in [("train", y_train, pred_train_o), ("val", y_val, pred_val_o), ("test", y_test, pred_test_o)]]
    pd.DataFrame(rows_t + rows_o).to_csv(out_dir / "tables" / "lgd_model_comparison.csv", index=False)

    # Variable importance (Tobit: |beta|)
    imp = pd.DataFrame({
        "variable": ["const"] + feat_cols,
        "coef": tobit["beta"],
        "importance": np.abs(tobit["beta"]),
    }).sort_values("importance", ascending=False)
    imp.to_csv(out_dir / "tables" / "lgd_variable_importance.csv", index=False)

    return {"tobit": tobit, "ols": ols, "scaler": scaler, "feat_cols": feat_cols,
            "X_train": X_train, "X_val": X_val, "X_test": X_test,
            "y_train": y_train, "y_val": y_val, "y_test": y_test,
            "df_def": df_def}


def main():
    run_pipeline(pool_trainval=False)


if __name__ == "__main__":
    main()
