"""Main Phase C pipeline: prepare, tune, fit, evaluate, variable importance."""
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from joblib import Parallel, delayed

from .prepare import prepare_features, prepare_features_long, prepare_discrete_long_for_baselines, get_at_risk_subset
from .models import (
    fit_cox,
    fit_cox_tv,
    fit_cox_tv_prepay,
    fit_logistic,
    fit_rf,
    fit_xgb_model,
    predict_pd_at_horizon,
    predict_pd_at_horizon_tv,
    predict_pd_from_discrete_hazard,
    tune_cox,
    tune_cox_tv,
    tune_logistic,
    tune_rf,
    tune_xgb,
    HORIZON_5YR,
    HAS_XGB,
)


def _fit_cox_default_and_prepay_parallel(df_trainval_long, feat_cols_tv, pen_best):
    """Fit default and prepayment Cox TV in parallel (2 cores)."""
    def _fit_default():
        return fit_cox_tv(df_trainval_long, feat_cols_tv, penalizer=pen_best)

    def _fit_prepay():
        try:
            return fit_cox_tv_prepay(df_trainval_long, feat_cols_tv, penalizer=pen_best)
        except Exception:
            return None

    results = Parallel(n_jobs=2)([delayed(_fit_default)(), delayed(_fit_prepay)()])
    return results[0], results[1]
from .evaluate import evaluate_all, compute_ece
from ..config import ROOT, OUTPUT_DIR, PHASE_C_OUT

BASE = ROOT
OUT_DIR = PHASE_C_OUT


def run_pipeline(
    horizon: float = HORIZON_5YR,
    out_dir: Path = None,
    robustness: bool = True,
    use_cox_tv: bool = True,
    use_discrete_long: bool = False,
    use_approval_only: bool = False,
    max_loans: int = None,
    use_interactions: bool = False,
    use_fast: bool = True,
) -> Dict:
    """Full Phase C pipeline. Cox uses long format with TV; Logistic/RF/XGB use approval-time covariates only (default)."""
    if use_approval_only:
        use_cox_tv = False
        use_discrete_long = False
    out_dir = out_dir or (
        OUTPUT_DIR / "phase_c_output_interactions" if use_interactions
        else OUTPUT_DIR / "phase_c_output_approval_only" if use_approval_only
        else OUTPUT_DIR / "phase_c_output_discrete_long" if use_discrete_long
        else OUT_DIR
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)
    (out_dir / "tables").mkdir(exist_ok=True)

    # 1. Prepare
    t_prep = time.perf_counter()
    base_data = None
    if use_discrete_long:
        print("Preparing discrete long format for Logistic/RF/XGB (interval-level, no future info)...")
        (X_train_at, y_train_at, X_val_at, y_val_at, X_test_at, y_test_at,
         feat_cols, scaler, id_train, id_val, id_test,
         df_train_long_disc, df_val_long_disc, df_test_long_disc) = prepare_discrete_long_for_baselines(
            horizon_months=horizon, max_loans=max_loans, use_interactions=use_interactions
        )
        X_tr_trees, X_v_trees, X_te_trees = X_train_at, X_val_at, X_test_at
        y_tr_t, y_v_t, y_te_t = y_train_at, y_val_at, y_test_at
        feat_cols_base = feat_cols
        df_full = None
        d_train = d_val = d_test = None
    else:
        prep = prepare_features(use_interactions=use_interactions)
        if len(prep) == 13:
            (X_train, X_val, X_test, y_train, y_val, y_test,
             feat_cols, scaler, d_train, d_val, d_test, df_full, base_data) = prep
        else:
            (X_train, X_val, X_test, y_train, y_val, y_test,
             feat_cols, scaler, d_train, d_val, d_test, df_full) = prep
        X_train_at, y_train_at = get_at_risk_subset(X_train, y_train, d_train, horizon)
        X_val_at, y_val_at = get_at_risk_subset(X_val, y_val, d_val, horizon)
        X_test_at, y_test_at = get_at_risk_subset(X_test, y_test, d_test, horizon)
        if base_data is not None:
            X_base_train, X_base_val, X_base_test, feat_cols_base, scaler_base = base_data
            X_train_at_base, y_train_at_base = get_at_risk_subset(X_base_train, y_train, d_train, horizon)
            X_val_at_base, y_val_at_base = get_at_risk_subset(X_base_val, y_val, d_val, horizon)
            X_test_at_base, y_test_at_base = get_at_risk_subset(X_base_test, y_test, d_test, horizon)
            X_tr_trees, X_v_trees, X_te_trees = X_train_at_base, X_val_at_base, X_test_at_base
            y_tr_t, y_v_t, y_te_t = y_train_at_base, y_val_at_base, y_test_at_base
        else:
            X_tr_trees, X_v_trees, X_te_trees = X_train_at, X_val_at, X_test_at
            y_tr_t, y_v_t, y_te_t = y_train_at, y_val_at, y_test_at
            feat_cols_base = feat_cols
    print(f"  Prepare: {time.perf_counter() - t_prep:.1f}s")

    # 2. Cox: time-varying (primary) or frozen; competing risks = default + prepayment
    cph_prepay = None
    if use_cox_tv:
        if use_discrete_long:
            df_train_long = df_train_long_disc
            df_val_long = df_val_long_disc
            df_test_long = df_test_long_disc
            feat_cols_tv = feat_cols
            scaler_tv = scaler
        else:
            print("Preparing long format for Cox TV (competing risks: default + prepayment)...")
            t_long = time.perf_counter()
            df_train_long, df_val_long, df_test_long, feat_cols_tv, scaler_tv, _ = prepare_features_long(max_loans=max_loans, use_interactions=use_interactions)
            print(f"  Long format ready: {time.perf_counter() - t_long:.1f}s")
        t_cox = time.perf_counter()
        print("Tuning Cox TV default (cause-specific hazard ε)...")
        penalizers = [0.1, 0.5, 1.0] if use_fast else None  # 3 in parallel uses more cores
        ctv_best, pen_best, _ = tune_cox_tv(df_train_long, df_val_long, feat_cols_tv, horizon=horizon, penalizers=penalizers)
        print(f"  Best penalizer: {pen_best} ({time.perf_counter() - t_cox:.1f}s)")
        print("Retraining Cox TV default + prepayment (competing risks; Slides 77, 83–84)...")
        df_trainval_long = pd.concat([df_train_long, df_val_long])
        if "event_prepay" in df_trainval_long.columns:
            cph_final, cph_prepay = _fit_cox_default_and_prepay_parallel(df_trainval_long, feat_cols_tv, pen_best)
            if cph_prepay is not None:
                print("  Prepayment Cox (ϖ) fitted.")
        else:
            cph_final = fit_cox_tv(df_trainval_long, feat_cols_tv, penalizer=pen_best)
            cph_prepay = None
        feat_cols_cox = feat_cols_tv
        cph_is_tv = True
    else:
        print("Tuning Cox (frozen X)...")
        cph_best, pen_best, _ = tune_cox(X_train, d_train, y_train, X_val, d_val, y_val, horizon=horizon)
        print(f"  Best penalizer: {pen_best}")
        cph_final = fit_cox(pd.concat([X_train, X_val]), pd.concat([d_train, d_val]), pd.concat([y_train, y_val]), penalizer=pen_best)
        feat_cols_cox = feat_cols
        cph_is_tv = False

    # Logistic: use interaction features when use_interactions
    t_lr = time.perf_counter()
    print("Tuning Logistic...")
    lr_best, C_best, _ = tune_logistic(X_train_at, y_train_at, X_val_at, y_val_at)
    print(f"  Best C: {C_best} ({time.perf_counter() - t_lr:.1f}s)")

    # RF/XGB: always base features (learn interactions via splits; explicit terms add noise)
    X_tr_trees, X_v_trees, X_te_trees, y_tr_t, y_v_t, y_te_t = (X_train_at_base, X_val_at_base, X_test_at_base, y_train_at_base, y_val_at_base, y_test_at_base) if base_data is not None else (X_train_at, X_val_at, X_test_at, y_train_at, y_val_at, y_test_at)
    t_rf = time.perf_counter()
    print("Tuning RF...")
    rf_best, rf_params, _ = tune_rf(X_tr_trees, y_tr_t, X_v_trees, y_v_t)
    print(f"  Best params: {rf_params} ({time.perf_counter() - t_rf:.1f}s)")

    t_xgb = time.perf_counter()
    xgb_best, xgb_params, _ = tune_xgb(X_tr_trees, y_tr_t, X_v_trees, y_v_t)
    if xgb_best is not None:
        print(f"  XGB best params: {xgb_params} ({time.perf_counter() - t_xgb:.1f}s)")

    # 3. Retrain Logistic/RF/XGB on train+val
    if use_discrete_long:
        X_trainval_trees = pd.concat([X_tr_trees, X_v_trees], ignore_index=True)
        y_trainval_trees = pd.concat([y_tr_t, y_v_t], ignore_index=True)
    else:
        X_trainval = pd.concat([X_train, X_val])
        y_trainval = pd.concat([y_train, y_val])
        X_trainval_at = pd.concat([X_train_at, X_val_at], ignore_index=True)
        y_trainval_at = pd.concat([y_train_at, y_val_at], ignore_index=True)
        X_trainval_trees = pd.concat([X_tr_trees, X_v_trees], ignore_index=True)
        y_trainval_trees = pd.concat([y_tr_t, y_v_t], ignore_index=True)

    print("Retraining Logistic/RF/XGB on train+val...")
    if use_discrete_long:
        lr_final = fit_logistic(X_trainval_trees, y_trainval_trees, C=C_best)
        rf_final = fit_rf(X_trainval_trees, y_trainval_trees, **rf_params)
        xgb_final = fit_xgb_model(X_trainval_trees, y_trainval_trees, **xgb_params) if xgb_best else None
    else:
        lr_final = fit_logistic(X_trainval_at, y_trainval_at, C=C_best)
        rf_final = fit_rf(X_trainval_trees, y_trainval_trees, **rf_params)
        xgb_final = fit_xgb_model(X_trainval_trees, y_trainval_trees, **xgb_params) if xgb_best else None

    # 4. Eval on train, val, test (all models on at-risk subset for fair comparison)
    def get_cox_pred(cph, X_or_df, is_tv: bool) -> np.ndarray:
        if is_tv:
            return predict_pd_at_horizon_tv(cph, X_or_df, feat_cols_cox, horizon)
        return predict_pd_at_horizon(cph, X_or_df, horizon)

    def at_risk_from_long(df_long: pd.DataFrame) -> tuple:
        """(at_risk_mask, y_true) per loan from long format. sort=False preserves id order for alignment."""
        grp = df_long.groupby("id", sort=False)
        max_stop = grp["stop"].max()
        max_evt = grp["event"].max()
        at_risk = (max_stop >= horizon) | (max_evt == 1)
        y_true = max_evt
        return at_risk, y_true

    def get_disc_pred(model, df_l: pd.DataFrame) -> np.ndarray:
        """Loan-level PD from discrete hazard model."""
        return predict_pd_from_discrete_hazard(model, df_l, feat_cols_cox, horizon)

    results = {}
    if cph_is_tv:
        splits_long = [("train", df_train_long), ("val", df_val_long), ("test", df_test_long)]
        splits_wide = [
            ("train", X_train_at, y_train_at),
            ("val", X_val_at, y_val_at),
            ("test", X_test_at, y_test_at),
        ]
        splits_wide_trees = [
            ("train", X_tr_trees, y_tr_t),
            ("val", X_v_trees, y_v_t),
            ("test", X_te_trees, y_te_t),
        ] if (base_data is not None and not use_discrete_long) else splits_wide
        for (split_name, df_l), (_, X_at_s, y_at_s), (_, X_trees, y_trees) in zip(splits_long, splits_wide, splits_wide_trees):
            cox_pred_all = get_cox_pred(cph_final, df_l, True)
            at_risk, y_true = at_risk_from_long(df_l)
            cox_pred_at = cox_pred_all[at_risk.values]
            y_at_cox = y_true[at_risk].values
            if use_discrete_long:
                lr_pred = get_disc_pred(lr_final, df_l)[at_risk.values]
                rf_pred = get_disc_pred(rf_final, df_l)[at_risk.values]
                xgb_pred = get_disc_pred(xgb_final, df_l)[at_risk.values] if xgb_final is not None else None
            else:
                lr_pred = lr_final.predict_proba(X_at_s)[:, 1]
                rf_pred = rf_final.predict_proba(X_trees)[:, 1]
                xgb_pred = xgb_final.predict_proba(X_trees)[:, 1] if xgb_final is not None else None
            results[split_name] = {
                "Cox": {"y_true": y_at_cox, "y_pred": cox_pred_at},
                "Logistic": {"y_true": y_at_cox if use_discrete_long else y_at_s.values, "y_pred": lr_pred},
                "RF": {"y_true": y_at_cox if use_discrete_long else y_trees.values, "y_pred": rf_pred},
            }
            if xgb_final is not None:
                results[split_name]["XGB"] = {"y_true": y_at_cox if use_discrete_long else y_trees.values, "y_pred": xgb_pred}
    else:
        splits_data = [
            ("train", X_train, y_train, X_train_at, y_train_at, d_train),
            ("val", X_val, y_val, X_val_at, y_val_at, d_val),
            ("test", X_test, y_test, X_test_at, y_test_at, d_test),
        ]
        for i, (split_name, X, y, X_at, y_at, d) in enumerate(splits_data):
            cox_pred_full = get_cox_pred(cph_final, X, False)
            at_risk_mask = (d >= horizon) | (y == 1)
            cox_pred_at = cox_pred_full[at_risk_mask.values]
            y_at_cox = y[at_risk_mask].values
            X_trees_s = (X_tr_trees, X_v_trees, X_te_trees)[i] if base_data is not None else X_at
            y_trees_s = (y_tr_t, y_v_t, y_te_t)[i] if base_data is not None else y_at
            results[split_name] = {
                "Cox": {"y_true": y_at_cox, "y_pred": cox_pred_at},
                "Logistic": {"y_true": y_at.values, "y_pred": lr_final.predict_proba(X_at)[:, 1]},
                "RF": {"y_true": y_trees_s.values, "y_pred": rf_final.predict_proba(X_trees_s)[:, 1]},
            }
            if xgb_final is not None:
                results[split_name]["XGB"] = {"y_true": y_trees_s.values, "y_pred": xgb_final.predict_proba(X_trees_s)[:, 1]}

    evaluate_all(results, out_dir)

    # 5. Variable importance
    imp_rows = []
    cph_summary = cph_final.summary
    for c in cph_summary.index:
        p_val = cph_summary.loc[c, "p"] if "p" in cph_summary.columns else np.nan
        imp_rows.append({"model": "Cox", "variable": c, "importance": abs(cph_summary.loc[c, "coef"]),
                        "coef": cph_summary.loc[c, "coef"], "p": p_val})
    # Logistic: coefficients
    for i, c in enumerate(feat_cols):
        if c in lr_final.feature_names_in_:
            idx = list(lr_final.feature_names_in_).index(c)
            imp_rows.append({"model": "Logistic", "variable": c, "importance": abs(lr_final.coef_[0, idx]),
                            "coef": lr_final.coef_[0, idx], "p": np.nan})
    # RF: feature_importances_ (use feature_names_in_ for correct column mapping)
    for name, imp in zip(rf_final.feature_names_in_, rf_final.feature_importances_):
        imp_rows.append({"model": "RF", "variable": name, "importance": imp, "coef": np.nan, "p": np.nan})
    # XGB: feature_importances_ (when available)
    if xgb_final is not None:
        for name, imp in zip(xgb_final.feature_names_in_, xgb_final.feature_importances_):
            imp_rows.append({"model": "XGB", "variable": name, "importance": imp, "coef": np.nan, "p": np.nan})
    imp_df = pd.DataFrame(imp_rows)
    imp_df.to_csv(out_dir / "tables" / "variable_importance.csv", index=False)

    # Top 15 per model
    models_for_imp = ["Cox", "Logistic", "RF"] + (["XGB"] if xgb_final is not None else [])
    for m in models_for_imp:
        sub = imp_df[imp_df["model"] == m].nlargest(15, "importance")
        if len(sub) > 0:
            sub.to_csv(out_dir / "tables" / f"variable_importance_top15_{m}.csv", index=False)

    # 6. Robustness: exclude PIF from Cox training (frozen Cox only)
    if robustness and not cph_is_tv and not use_discrete_long and df_full is not None and "LoanStatus" in df_full.columns:
        print("Robustness: Cox excluding PIF...")
        trainval_mask = (df_full["ApprovalYear"] >= 1991) & (df_full["ApprovalYear"] <= 2014)
        exclude_pif = df_full["LoanStatus"] != "PIF"
        keep = trainval_mask & exclude_pif
        idx_keep = df_full.index[keep]
        idx_in_tv = idx_keep.intersection(X_trainval.index)
        if len(idx_in_tv) > 5000:
            from sklearn.metrics import roc_auc_score
            d_trainval = pd.concat([d_train, d_val])
            X_tr_ex = X_trainval.loc[idx_in_tv]
            y_tr_ex = y_trainval.loc[idx_in_tv]
            d_tr_ex = d_trainval.loc[idx_in_tv]
            cph_ex = fit_cox(X_tr_ex, d_tr_ex, y_tr_ex, penalizer=pen_best)
            pred_ex = predict_pd_at_horizon(cph_ex, X_test, horizon)
            pred_full = predict_pd_at_horizon(cph_final, X_test, horizon)
            at_risk_test = (d_test >= horizon) | (y_test == 1)
            # Full test set
            auc_full_full = roc_auc_score(y_test.values, pred_full)
            auc_ex_full = roc_auc_score(y_test.values, pred_ex)
            # At-risk subset (aligned with main eval §5)
            auc_full_at = roc_auc_score(y_test[at_risk_test].values, pred_full[at_risk_test.values])
            auc_ex_at = roc_auc_score(y_test[at_risk_test].values, pred_ex[at_risk_test.values])
            rob_df = pd.DataFrame([
                {"spec": "Full (PIF censored)", "eval_scope": "full_test", "test_AUC": auc_full_full},
                {"spec": "Exclude PIF", "eval_scope": "full_test", "test_AUC": auc_ex_full},
                {"spec": "Full (PIF censored)", "eval_scope": "at_risk", "test_AUC": auc_full_at},
                {"spec": "Exclude PIF", "eval_scope": "at_risk", "test_AUC": auc_ex_at},
            ])
            rob_df.to_csv(out_dir / "tables" / "robustness_exclude_pif.csv", index=False)

    # Save final model params
    params_rows = [
        {"model": "Cox", "param": "penalizer", "value": str(pen_best)},
        {"model": "Logistic", "param": "C", "value": str(C_best)},
        {"model": "RF", "param": "n_estimators", "value": str(rf_params.get("n_estimators", 200))},
        {"model": "RF", "param": "max_depth", "value": str(rf_params.get("max_depth", 10))},
    ]
    if xgb_final is not None:
        params_rows.extend([
            {"model": "XGB", "param": "n_estimators", "value": str(xgb_params.get("n_estimators", 200))},
            {"model": "XGB", "param": "max_depth", "value": str(xgb_params.get("max_depth", 6))},
            {"model": "XGB", "param": "learning_rate", "value": str(xgb_params.get("learning_rate", 0.1))},
        ])
    params_df = pd.DataFrame(params_rows)
    params_df.to_csv(out_dir / "tables" / "final_hyperparameters.csv", index=False)

    out = {"cph": cph_final, "lr": lr_final, "rf": rf_final, "xgb": xgb_final,
           "results": results, "imp_df": imp_df, "feat_cols": feat_cols}
    if cph_prepay is not None:
        out["cph_prepay"] = cph_prepay
    return out


def main():
    import sys
    use_inter = "--interactions" in sys.argv or "-i" in sys.argv
    use_fast = "--full-grid" not in sys.argv and "-g" not in sys.argv
    use_discrete_long = "--discrete-long" in sys.argv or "-d" in sys.argv
    use_approval_only = "--approval-only" in sys.argv or "-a" in sys.argv
    max_loans = None
    for i, a in enumerate(sys.argv):
        if a.startswith("--max-loans="):
            max_loans = int(a.split("=")[1])
            break
        if a == "--max-loans" and i + 1 < len(sys.argv):
            max_loans = int(sys.argv[i + 1])
            break
    t0 = time.perf_counter()
    run_pipeline(max_loans=max_loans, use_interactions=use_inter, use_fast=use_fast,
                 use_discrete_long=use_discrete_long, use_approval_only=use_approval_only)
    elapsed = time.perf_counter() - t0
    print(f"Phase C pipeline finished in {elapsed:.1f}s")
    if use_inter:
        print("Interaction-model outputs saved to phase_c_output_interactions/")
    if use_discrete_long:
        print("Discrete-long (interval-level) outputs saved to phase_c_output_discrete_long/")
    if use_approval_only:
        print("Approval-only outputs saved to phase_c_output_approval_only/")


if __name__ == "__main__":
    main()
