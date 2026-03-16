"""LGD evaluation: MAE, R²."""
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-10:
        return 0.0
    return float(1 - ss_res / ss_tot)


def evaluate_lgd(
    y_train: np.ndarray, y_val: np.ndarray, y_test: np.ndarray,
    pred_train: np.ndarray, pred_val: np.ndarray, pred_test: np.ndarray,
    out_dir,
) -> Dict:
    """Compute MAE and R² for train/val/test; save to CSV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(exist_ok=True)

    rows = []
    for split, y, pred in [("train", y_train, pred_train), ("val", y_val, pred_val), ("test", y_test, pred_test)]:
        rows.append({
            "split": split, "MAE": mae(y, pred), "R2": r2(y, pred),
            "n": len(y), "y_mean": float(np.mean(y)), "pred_mean": float(np.mean(pred)),
        })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(out_dir / "tables" / "lgd_evaluation.csv", index=False)
    return {"rows": rows, "table": tbl}
