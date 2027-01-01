from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (
            (y_prob >= lo) & (y_prob < hi)
            if i < n_bins - 1
            else (y_prob >= lo) & (y_prob <= hi)
        )
        if not np.any(mask):
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def compute_research_metrics(
    y_true: pd.Series, y_prob: np.ndarray
) -> dict[str, float | int | None]:
    y = y_true.to_numpy(dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-15, 1.0 - 1e-15)
    has_both = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "base_rate": float(y.mean()) if len(y) else 0.0,
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece_10": expected_calibration_error(y, p, n_bins=10),
        "pr_auc": float(average_precision_score(y, p)) if has_both else None,
        "roc_auc": float(roc_auc_score(y, p)) if has_both else None,
    }
