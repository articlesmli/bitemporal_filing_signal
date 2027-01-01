from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss


@dataclass
class BootstrapCI:
    estimate: float
    ci_low: float
    ci_high: float
    n_boot: int
    n_entities: int
    total_positives: int
    low_power_warning: bool


def clustered_bootstrap_metric(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "log_loss",
    entity_col: str = "cik",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Entity-clustered bootstrap CI so repeated CIK filings do not understate variance."""
    rng = np.random.default_rng(seed)
    entities = df[entity_col].to_numpy()
    unique_entities = np.unique(entities)
    entity_to_idx = {e: np.flatnonzero(entities == e) for e in unique_entities}

    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-15, 1.0 - 1e-15)

    def _score(yt: np.ndarray, yp: np.ndarray) -> float:
        if metric == "log_loss":
            return float(log_loss(yt, yp, labels=[0, 1]))
        if metric == "brier":
            return float(brier_score_loss(yt, yp))
        if metric == "pr_auc":
            if len(np.unique(yt)) < 2:
                return float("nan")
            return float(average_precision_score(yt, yp))
        raise ValueError(f"Unsupported metric: {metric}")

    point = _score(y, p)
    draws: list[float] = []
    n_ent = len(unique_entities)
    for _ in range(n_boot):
        sampled = rng.choice(unique_entities, size=n_ent, replace=True)
        idx = np.concatenate([entity_to_idx[e] for e in sampled])
        val = _score(y[idx], p[idx])
        if np.isfinite(val):
            draws.append(val)

    arr = np.asarray(draws, dtype=float)
    lo = float(np.nanpercentile(arr, 100 * (alpha / 2))) if arr.size else float("nan")
    hi = (
        float(np.nanpercentile(arr, 100 * (1 - alpha / 2)))
        if arr.size
        else float("nan")
    )
    positives = int(y.sum())
    return BootstrapCI(
        estimate=point,
        ci_low=lo,
        ci_high=hi,
        n_boot=int(arr.size),
        n_entities=int(n_ent),
        total_positives=positives,
        low_power_warning=positives < 20,
    )


def expanding_origin_folds(
    df: pd.DataFrame,
    time_col: str = "acceptance_datetime",
    cutoffs: tuple[str, ...] = (
        "2022-12-31T23:59:59Z",
        "2023-12-31T23:59:59Z",
        "2024-12-31T23:59:59Z",
    ),
    embargo_days: int = 30,
) -> list[tuple[str, pd.Index, pd.Index]]:
    """Expanding-window folds with a purge/embargo gap; strictly excludes 2026+ test."""
    ts = pd.to_datetime(df[time_col], utc=True)
    test_floor = pd.Timestamp("2026-01-01T00:00:00Z")
    folds: list[tuple[str, pd.Index, pd.Index]] = []

    for i in range(len(cutoffs) - 1):
        train_end = pd.Timestamp(cutoffs[i])
        val_start = train_end + pd.Timedelta(days=embargo_days)
        val_end = min(pd.Timestamp(cutoffs[i + 1]), test_floor)
        if val_start >= val_end:
            continue
        tr_idx = df.index[ts <= train_end]
        va_idx = df.index[(ts >= val_start) & (ts <= val_end)]
        folds.append((f"fold_{i}_embargo_{embargo_days}d", tr_idx, va_idx))
    return folds
