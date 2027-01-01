from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class CutoffAuditResult:
    as_of_cutoff: str
    lag_seconds: int
    horizon_days: int
    visible_filings: int
    dropped_by_lag: int
    censored_labels: int
    observable_labels: int


def evaluate_cutoff_lag_physics(
    df: pd.DataFrame,
    as_of_cutoff: str,
    lag_seconds: int,
    horizon_days: int = 365,
    label_event_col: str = "next_amendment_ts",
) -> CutoffAuditResult:
    cutoff = pd.Timestamp(as_of_cutoff)
    acc = pd.to_datetime(df["acceptance_datetime"], utc=True)
    avail_no_lag = acc
    avail_lagged = acc + pd.to_timedelta(lag_seconds, unit="s")

    visible_no_lag = avail_no_lag <= cutoff
    visible_lagged = avail_lagged <= cutoff

    dropped_by_lag = int((visible_no_lag & ~visible_lagged).sum())

    if label_event_col in df.columns:
        ev = pd.to_datetime(df[label_event_col], utc=True, errors="coerce")
        horizon_limit = avail_lagged + pd.Timedelta(days=horizon_days)
        censored = int((visible_lagged & (horizon_limit > cutoff) & ev.isna()).sum())
        observable = int((visible_lagged & (horizon_limit <= cutoff)).sum())
    else:
        censored = int(
            (
                visible_lagged
                & ((avail_lagged + pd.Timedelta(days=horizon_days)) > cutoff)
            ).sum()
        )
        observable = int(visible_lagged.sum()) - censored

    return CutoffAuditResult(
        as_of_cutoff=cutoff.isoformat(),
        lag_seconds=lag_seconds,
        horizon_days=horizon_days,
        visible_filings=int(visible_lagged.sum()),
        dropped_by_lag=dropped_by_lag,
        censored_labels=censored,
        observable_labels=max(observable, 0),
    )
