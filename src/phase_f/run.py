"""Phase F pipeline: tranche loss distributions from Phase E losses."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .tranche import junior_tranche_loss, senior_tranche_loss

from ..config import ROOT, PHASE_E_OUT, PHASE_F_OUT
BASE = ROOT
OUT_DIR = PHASE_F_OUT
CACHE_DIRNAME = "cache"
META_NAME = "run_metadata.json"


def _save_phase_f_meta(out_dir: Path, meta: dict) -> None:
    """Persist Phase F run metadata for reuse/audit."""
    cache_dir = out_dir / CACHE_DIRNAME
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / META_NAME).write_text(json.dumps(meta, indent=2))


def run_pipeline(out_dir: Path = None, reuse_existing: bool = True, forecast_method: str = "ar1") -> dict:
    """Run Phase F using Phase E losses."""
    out_dir = out_dir or OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(exist_ok=True)

    print("Phase F: running Phase E first (3-8 min)...")
    from ..phase_e.run import run_pipeline as run_e
    e_out = run_e(out_dir=PHASE_E_OUT, forecast_method=forecast_method, reuse_existing=reuse_existing)
    print("Phase E done. Computing tranche losses...")
    losses_5 = e_out["losses_5yr"]
    losses_10 = e_out["losses_10yr"]
    losses_frozen_5 = e_out.get("losses_5yr_frozen")
    losses_frozen_10 = e_out.get("losses_10yr_frozen")
    total_exp = e_out["total_exp"]  # Same portfolio as Phase E (consistent sample)

    loss_pct_5 = losses_5 / total_exp
    loss_pct_10 = losses_10 / total_exp

    rows = []
    for formula in ("assignment", "standard"):
        jun_5 = junior_tranche_loss(loss_pct_5, formula=formula)
        jun_10 = junior_tranche_loss(loss_pct_10, formula=formula)
        sen_5 = senior_tranche_loss(loss_pct_5)
        sen_10 = senior_tranche_loss(loss_pct_10)
        for name, arr in [("junior_5yr", jun_5), ("junior_10yr", jun_10), ("senior_5yr", sen_5), ("senior_10yr", sen_10)]:
            rows.append({
                "formula": formula,
                "tranche": name,
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "median": float(np.median(arr)),
                "p95": float(np.percentile(arr, 95)),
                "p99": float(np.percentile(arr, 99)),
                "p50": float(np.percentile(arr, 50)),
            })
    pd.DataFrame(rows).to_csv(out_dir / "tables" / "tranche_loss_distribution.csv", index=False)

    if losses_frozen_5 is not None and losses_frozen_10 is not None:
        loss_pct_frozen_5 = losses_frozen_5 / total_exp
        loss_pct_frozen_10 = losses_frozen_10 / total_exp
        rows_frozen = []
        for formula in ("assignment", "standard"):
            jun_5 = junior_tranche_loss(loss_pct_frozen_5, formula=formula)
            jun_10 = junior_tranche_loss(loss_pct_frozen_10, formula=formula)
            sen_5 = senior_tranche_loss(loss_pct_frozen_5)
            sen_10 = senior_tranche_loss(loss_pct_frozen_10)
            for name, arr in [
                ("junior_5yr", jun_5),
                ("junior_10yr", jun_10),
                ("senior_5yr", sen_5),
                ("senior_10yr", sen_10),
            ]:
                rows_frozen.append({
                    "method": "freeze",
                    "formula": formula,
                    "tranche": name,
                    "mean": float(arr.mean()),
                    "std": float(arr.std()),
                    "median": float(np.median(arr)),
                    "p95": float(np.percentile(arr, 95)),
                    "p99": float(np.percentile(arr, 99)),
                    "p50": float(np.percentile(arr, 50)),
                })
        pd.DataFrame(rows_frozen).to_csv(out_dir / "tables" / "tranche_loss_distribution_frozen_baseline.csv", index=False)

    # Example: 10% portfolio loss -> junior tranche loss (both formulas)
    ex_assignment = junior_tranche_loss(np.array([0.10]), formula="assignment")[0]
    ex_standard = junior_tranche_loss(np.array([0.10]), formula="standard")[0]
    pd.DataFrame([
        {"formula": "assignment", "portfolio_loss_pct": 10, "junior_tranche_loss_pct": ex_assignment * 100},
        {"formula": "standard", "portfolio_loss_pct": 10, "junior_tranche_loss_pct": ex_standard * 100},
    ]).to_csv(out_dir / "tables" / "tranche_example_10pct.csv", index=False)

    _save_phase_f_meta(
        out_dir,
        {
            "forecast_method": forecast_method,
            "reuse_existing": bool(reuse_existing),
            "phase_e_reuse_mode": e_out.get("reuse_mode"),
            "total_exp": total_exp,
        },
    )

    print("Phase F done.")
    return {
        "junior_5": jun_5,
        "junior_10": jun_10,
        "senior_5": sen_5,
        "senior_10": sen_10,
    }


if __name__ == "__main__":
    run_pipeline()
