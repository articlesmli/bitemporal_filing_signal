from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bfs.features import build_pit_features

logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "prior_total_count",
    "prior_365d_count",
    "prior_amendment_count",
    "prior_same_form_count",
    "amendment_ratio",
    "days_since_prev_filing",
    "is_amendment",
]


@dataclass
class AblationRow:
    history_slice: str
    lag_seconds: int
    train_rows: int
    val_rows: int
    val_pos_rate: float
    val_positives: int
    low_power_val: bool
    orphan_amendments_val: int
    dummy_logloss: float
    logreg_logloss: float
    hgb_logloss: float
    logreg_logloss_ci95: tuple[float | None, float | None]
    hgb_logloss_ci95: tuple[float | None, float | None]
    logreg_brier: float
    hgb_brier: float
    logreg_brier_ci95: tuple[float | None, float | None]
    hgb_brier_ci95: tuple[float | None, float | None]
    hgb_pr_auc: float | None
    hgb_roc_auc: float | None
    winner_by_logloss: str


def _truncate_history_per_cik(df: pd.DataFrame, keep_fraction: float) -> pd.DataFrame:
    """Keep the most recent `keep_fraction` of train history per CIK."""
    if keep_fraction >= 1.0:
        return df.copy()

    train_part = df[df["split"] == "train"].sort_values(
        ["cik", "acceptance_datetime", "accession_number"],
        kind="mergesort",
    )
    non_train = df[df["split"] != "train"]

    sizes = train_part.groupby("cik", sort=False)["cik"].transform("size").to_numpy()
    ranks = train_part.groupby("cik", sort=False).cumcount().to_numpy()
    drop_counts = np.floor(sizes * (1.0 - keep_fraction)).astype(int)
    kept_train = train_part.iloc[ranks >= drop_counts]

    return pd.concat([kept_train, non_train], ignore_index=True)


def _clustered_bootstrap_ci(
    df: pd.DataFrame,
    y_true: NDArray[np.int64],
    y_prob: NDArray[np.float64],
    metric: str,
    entity_col: str = "cik",
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    """Compute entity-clustered bootstrap 95% CI for proper scoring rules."""
    if entity_col not in df.columns or len(df) == 0:
        return None, None

    entities = df[entity_col].astype(str).to_numpy()
    unique_entities = np.unique(entities)
    if len(unique_entities) < 2:
        return None, None

    idx_by_entity = {e: np.flatnonzero(entities == e) for e in unique_entities}
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-15, 1.0 - 1e-15)
    rng = np.random.default_rng(seed)

    draws: list[float] = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_entities, size=len(unique_entities), replace=True)
        idx = np.concatenate([idx_by_entity[e] for e in sampled])
        y_b, p_b = y[idx], p[idx]
        if metric == "log_loss":
            draws.append(float(log_loss(y_b, p_b, labels=[0, 1])))
        elif metric == "brier":
            draws.append(float(brier_score_loss(y_b, p_b)))

    if not draws:
        return None, None
    lo, hi = np.percentile(np.asarray(draws, dtype=float), [2.5, 97.5])
    return float(lo), float(hi)


def _safe_metric(
    fn: Callable[[Any, Any], float],
    y_true: NDArray[np.int64],
    y_prob: NDArray[np.float64],
) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(fn(y_true, y_prob))


def _fmt_ci(ci: tuple[float | None, float | None]) -> str:
    lo, hi = ci
    if lo is None or hi is None:
        return "n/a"
    return f"[{lo:.4f}, {hi:.4f}]"


def _binary_proba_pos(
    estimator: Any,
    X: Any,
    classes: NDArray[Any] | None = None,
) -> NDArray[np.float64]:
    """Extract positive-class probabilities and fail loudly on single-class fits."""
    proba = np.asarray(estimator.predict_proba(X), dtype=np.float64)
    est_classes = estimator.classes_ if classes is None else classes
    if proba.ndim != 2 or proba.shape[1] < 2:
        raise ValueError(
            f"{type(estimator).__name__} produced single-class probabilities "
            f"(classes={list(est_classes)}, shape={proba.shape})."
        )
    pos_matches = np.flatnonzero(np.asarray(est_classes) == 1)
    if len(pos_matches) == 0:
        raise ValueError(
            f"{type(estimator).__name__} missing positive class 1 in classes={list(est_classes)}."
        )
    return proba[:, int(pos_matches[0])]


def _validate_binary_split_classes(
    y_tr: NDArray[np.int64],
    y_va: NDArray[np.int64],
    frac: float,
    lag: int,
    train_rows: int,
    val_rows: int,
) -> None:
    """Require both binary classes in train/val so estimators never hit IndexError."""
    train_classes = np.unique(y_tr)
    if len(train_classes) < 2:
        raise ValueError(
            f"Degenerate training labels for slice={frac} lag={lag} (train_rows={train_rows}): "
            f"only class(es) {train_classes.tolist()} present. "
            "Include /A amendment forms or widen the slice/date range."
        )
    val_classes = np.unique(y_va)
    if len(val_classes) < 2:
        raise ValueError(
            f"Degenerate validation labels for slice={frac} lag={lag} (val_rows={val_rows}): "
            f"only class(es) {val_classes.tolist()} present. "
            "Include /A amendment forms or widen the slice/date range."
        )


def run_ablation_matrix(
    data_path: Path,
    lags_seconds: tuple[int, ...] = (0, 60, 3600, 86400),
    history_fractions: tuple[float, ...] = (0.25, 0.5, 1.0),
    out_json: Path = Path("artifacts/ablations.json"),
    out_md: Path = Path("artifacts/ablations.md"),
    n_boot: int = 500,
) -> list[AblationRow]:
    base_df = (
        pd.read_parquet(data_path)
        if data_path.suffix.lower() == ".parquet"
        else pd.read_csv(data_path)
    )
    rows: list[AblationRow] = []

    for frac in history_fractions:
        sliced = _truncate_history_per_cik(base_df, frac)
        for lag in lags_seconds:
            feat = build_pit_features(sliced, dissemination_lag_seconds=lag)
            if "next_is_amendment" not in feat.columns:
                raise ValueError(
                    "Missing required target column 'next_is_amendment' from build_pit_features."
                )
            labeled = feat.dropna(subset=["next_is_amendment"]).copy()
            labeled["y"] = labeled["next_is_amendment"].astype(int)

            train_df = labeled[labeled["split"] == "train"]
            val_df = labeled[labeled["split"] == "val"]
            if train_df.empty or val_df.empty:
                logger.warning(
                    "Skipping slice=%s lag=%s: train_rows=%d val_rows=%d",
                    frac,
                    lag,
                    len(train_df),
                    len(val_df),
                )
                continue

            X_tr, y_tr = train_df[FEATURE_COLS], train_df["y"].to_numpy(dtype=np.int64)
            X_va, y_va = val_df[FEATURE_COLS], val_df["y"].to_numpy(dtype=np.int64)

            _validate_binary_split_classes(
                y_tr=y_tr,
                y_va=y_va,
                frac=frac,
                lag=lag,
                train_rows=len(train_df),
                val_rows=len(val_df),
            )

            dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
            p_dum = _binary_proba_pos(dummy, X_va)

            logreg = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(max_iter=1000),
            ).fit(X_tr, y_tr)
            lr_step = logreg.named_steps["logisticregression"]
            X_va_lr = logreg[:-1].transform(X_va)
            p_lr = _binary_proba_pos(lr_step, X_va_lr)

            hgb = HistGradientBoostingClassifier(max_iter=100, random_state=42).fit(
                X_tr, y_tr
            )
            p_hgb = _binary_proba_pos(hgb, X_va)

            ll_dum = float(log_loss(y_va, p_dum, labels=[0, 1]))
            ll_lr = float(log_loss(y_va, p_lr, labels=[0, 1]))
            ll_hgb = float(log_loss(y_va, p_hgb, labels=[0, 1]))

            br_lr = float(brier_score_loss(y_va, p_lr))
            br_hgb = float(brier_score_loss(y_va, p_hgb))

            val_pos = int(y_va.sum())
            lr_ll_ci = _clustered_bootstrap_ci(
                val_df, y_va, p_lr, "log_loss", n_boot=n_boot, seed=42 + lag
            )
            hgb_ll_ci = _clustered_bootstrap_ci(
                val_df, y_va, p_hgb, "log_loss", n_boot=n_boot, seed=142 + lag
            )
            lr_br_ci = _clustered_bootstrap_ci(
                val_df, y_va, p_lr, "brier", n_boot=n_boot, seed=242 + lag
            )
            hgb_br_ci = _clustered_bootstrap_ci(
                val_df, y_va, p_hgb, "brier", n_boot=n_boot, seed=342 + lag
            )

            scores: dict[str, float] = {"dummy": ll_dum, "logreg": ll_lr, "hgb": ll_hgb}
            winner = min(scores, key=lambda k: scores[k])

            orphan_val = int(
                (
                    (val_df["is_amendment"] == 1)
                    & (val_df["linked_base_accession"].isna())
                ).sum()
            )

            rows.append(
                AblationRow(
                    history_slice=f"train_keep_{int(frac * 100)}pct",
                    lag_seconds=lag,
                    train_rows=len(train_df),
                    val_rows=len(val_df),
                    val_pos_rate=float(np.mean(y_va)),
                    val_positives=val_pos,
                    low_power_val=val_pos < 20,
                    orphan_amendments_val=orphan_val,
                    dummy_logloss=ll_dum,
                    logreg_logloss=ll_lr,
                    hgb_logloss=ll_hgb,
                    logreg_logloss_ci95=lr_ll_ci,
                    hgb_logloss_ci95=hgb_ll_ci,
                    logreg_brier=br_lr,
                    hgb_brier=br_hgb,
                    logreg_brier_ci95=lr_br_ci,
                    hgb_brier_ci95=hgb_br_ci,
                    hgb_pr_auc=_safe_metric(average_precision_score, y_va, p_hgb),
                    hgb_roc_auc=_safe_metric(roc_auc_score, y_va, p_hgb),
                    winner_by_logloss=winner,
                )
            )

    if not rows:
        raise ValueError(
            "No ablation rows were produced (all slice/lag combinations were empty or skipped)."
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps([asdict(r) for r in rows], indent=2) + "\n", encoding="utf-8"
    )

    headers = [
        "| Slice | Lag (s) | Val Pos | Low Power | Orphan /A | Dummy LL | LogReg LL (95% CI) | HGB LL (95% CI) | LogReg Brier (95% CI) | HGB Brier (95% CI) | HGB PR-AUC | Winner |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    lines = [
        f"| {r.history_slice} | {r.lag_seconds} | {r.val_positives} ({r.val_pos_rate:.4f}) | "
        f"{'yes' if r.low_power_val else 'no'} | {r.orphan_amendments_val} | "
        f"{r.dummy_logloss:.4f} | {r.logreg_logloss:.4f} {_fmt_ci(r.logreg_logloss_ci95)} | "
        f"{r.hgb_logloss:.4f} {_fmt_ci(r.hgb_logloss_ci95)} | "
        f"{r.logreg_brier:.6f} {_fmt_ci(r.logreg_brier_ci95)} | "
        f"{r.hgb_brier:.6f} {_fmt_ci(r.hgb_brier_ci95)} | "
        f"{'n/a' if r.hgb_pr_auc is None else f'{r.hgb_pr_auc:.4f}'} | {r.winner_by_logloss} |"
        for r in rows
    ]
    out_md.write_text("\n".join(headers + lines) + "\n", encoding="utf-8")
    return rows