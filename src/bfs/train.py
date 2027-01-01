from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bfs.features import build_pit_features
from bfs.leakage import assert_bitemporal_integrity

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
class TrainResult:
    train_rows: int
    val_rows: int
    dummy_val_log_loss: float
    dummy_val_roc_auc: float | None
    logreg_val_log_loss: float
    logreg_val_roc_auc: float | None
    val_log_loss: float
    val_roc_auc: float | None
    test_rows: int = 0
    test_log_loss: float | None = None
    test_roc_auc: float | None = None
    metrics_path: str | None = None


def _safe_auc(y_true: pd.Series, y_prob: NDArray[np.floating] | pd.Series) -> float | None:
    if y_true.nunique() < 2:
        return None
    return float(roc_auc_score(y_true, y_prob))


def _load_filings(data_path: Path) -> pd.DataFrame:
    suffix = data_path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(data_path)
    if suffix == ".csv":
        return pd.read_csv(data_path)
    raise ValueError(f"Unsupported dataset format: {data_path}")


def train_baseline(
    data_path: Path,
    dissemination_lag_seconds: int = 0,
    eval_test: bool = False,
    metrics_out: Path | None = None,
) -> TrainResult:
    raw = _load_filings(data_path)
    feat = build_pit_features(raw, dissemination_lag_seconds=dissemination_lag_seconds)
    assert_bitemporal_integrity(feat)

    labeled = feat.dropna(subset=["next_is_amendment"]).copy()
    labeled["y"] = labeled["next_is_amendment"].astype(int)

    train_df = labeled[labeled["split"] == "train"]
    val_df = labeled[labeled["split"] == "val"]
    test_df = labeled[labeled["split"] == "test"]

    if train_df.empty or val_df.empty:
        raise ValueError("Both train and val splits must have labeled rows.")

    X_train, y_train = train_df[FEATURE_COLS], train_df["y"]
    X_val, y_val = val_df[FEATURE_COLS], val_df["y"]

    # 1. Majority-class baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_val_prob = dummy.predict_proba(X_val)[:, 1]

    # 2. Logistic regression baseline
    logreg = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    logreg.fit(X_train, y_train)
    lr_val_prob = logreg.predict_proba(X_val)[:, 1]

    # 3. Gradient-boosted baseline
    hgb = HistGradientBoostingClassifier(max_iter=100, random_state=42)
    hgb.fit(X_train, y_train)
    val_prob = hgb.predict_proba(X_val)[:, 1]

    result = TrainResult(
        train_rows=len(train_df),
        val_rows=len(val_df),
        dummy_val_log_loss=float(log_loss(y_val, dummy_val_prob, labels=[0, 1])),
        dummy_val_roc_auc=_safe_auc(y_val, dummy_val_prob),
        logreg_val_log_loss=float(log_loss(y_val, lr_val_prob, labels=[0, 1])),
        logreg_val_roc_auc=_safe_auc(y_val, lr_val_prob),
        val_log_loss=float(log_loss(y_val, val_prob, labels=[0, 1])),
        val_roc_auc=_safe_auc(y_val, val_prob),
        test_rows=len(test_df),
    )

    if eval_test and not test_df.empty:
        X_test, y_test = test_df[FEATURE_COLS], test_df["y"]
        test_prob = hgb.predict_proba(X_test)[:, 1]
        result.test_log_loss = float(log_loss(y_test, test_prob, labels=[0, 1]))
        result.test_roc_auc = _safe_auc(y_test, test_prob)

    if metrics_out is not None:
        metrics_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "data_path": str(data_path),
            "dissemination_lag_seconds": dissemination_lag_seconds,
            "eval_test": eval_test,
            "features": FEATURE_COLS,
            "metrics": asdict(result),
        }
        metrics_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        result.metrics_path = str(metrics_out)

    return result
