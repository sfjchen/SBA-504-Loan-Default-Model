"""Tranche loss mapping: [5%,15%] junior, [15%,100%] senior. Supports assignment and standard formulas."""
import numpy as np

# Assignment: (L-attach)/detach -> 10% portfolio -> 33% tranche loss
# Standard: (L-attach)/(detach-attach) -> 10% portfolio -> 50%, 15% -> 100% tranche loss


def junior_tranche_loss(
    loss_pct: np.ndarray,
    attach: float = 0.05,
    detach: float = 0.15,
    formula: str = "standard",
) -> np.ndarray:
    """
    [5%,15%] junior: first 5% absorbed before tranche.
    formula="assignment": (L-attach)/detach; 10% portfolio -> 33% tranche (per assignment).
    formula="standard": (L-attach)/(detach-attach); 10% -> 50%, 15% -> 100% tranche.
    """
    if formula == "assignment":
        denom = detach
    else:
        denom = detach - attach
    loss = np.clip((loss_pct - attach) / denom, 0, 1)
    return loss


def senior_tranche_loss(loss_pct: np.ndarray, attach: float = 0.15, detach: float = 1.0) -> np.ndarray:
    """
    [15%,100%] senior: absorbs losses beyond 15% of portfolio.
    Tranche loss = (L_pct - attach) / (detach - attach).
    """
    tranche_width = detach - attach
    loss = np.clip((loss_pct - attach) / tranche_width, 0, 1)
    return loss
