from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray


@dataclass
class PersistenceAmendmentBaseline:
    """Empirical-Bayes-style persistence baseline keyed by (CIK, form)."""

    smoothing: float = 1.0
    global_rate: float = 0.0
    cik_form_rates: dict[tuple[str, str], float] = field(default_factory=dict)

    def fit(
        self, df: pd.DataFrame, y: NDArray[np.floating] | NDArray[np.integer]
    ) -> PersistenceAmendmentBaseline:
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        self.global_rate = float(np.mean(y_arr)) if y_arr.size else 0.0
        self.cik_form_rates.clear()

        if df.empty or y_arr.size == 0:
            return self

        ciks = df["cik"].astype(str).str.zfill(10)
        forms = df["form"].astype(str).str.strip().str.upper()

        grouped = pd.DataFrame({"cik": ciks, "form": forms, "y": y_arr}).groupby(
            ["cik", "form"], sort=False
        )["y"]
        for key, values in grouped:
            key_tuple = (str(key[0]), str(key[1]))
            n_obs = float(len(values))
            pos_sum = float(values.sum())
            self.cik_form_rates[key_tuple] = (pos_sum + self.smoothing * self.global_rate) / (
                n_obs + self.smoothing
            )

        return self

    def predict_proba(self, df: pd.DataFrame) -> NDArray[np.float64]:
        n_rows = len(df)
        probs: NDArray[np.float64] = np.empty(n_rows, dtype=np.float64)
        if n_rows == 0:
            return probs

        ciks = df["cik"].astype(str).str.zfill(10).tolist()
        forms = df["form"].astype(str).str.strip().str.upper().tolist()

        for i, (cik, form) in enumerate(zip(ciks, forms, strict=True)):
            probs[i] = self.cik_form_rates.get((cik, form), self.global_rate)

        return probs


def add_prior_8k_event_counts(
    df: pd.DataFrame,
    events_8k: pd.DataFrame,
    horizon_days: int = 30,
) -> pd.DataFrame:
    """Attach point-in-time counts of prior 8-K filings within a lookback window."""
    out = df.copy()
    if out.empty:
        out["prior_8k_count"] = pd.Series(dtype="int64")
        return out

    avail = pd.to_datetime(out["available_at"], utc=True, errors="raise")
    horizon_start = avail - pd.Timedelta(days=horizon_days)

    if events_8k.empty:
        out["prior_8k_count"] = 0
        return out

    e8 = events_8k.copy()
    e8["cik_norm"] = e8["cik"].astype(str).str.zfill(10)
    e8["event_ts"] = pd.to_datetime(e8["available_at"], utc=True, errors="raise")

    events_by_cik: dict[str, NDArray[np.int64]] = {}
    for cik_val, grp in e8.groupby("cik_norm", sort=False):
        ts_ns = grp["event_ts"].astype("int64").to_numpy()
        ts_ns.sort()
        events_by_cik[str(cik_val)] = ts_ns

    ciks = out["cik"].astype(str).str.zfill(10).tolist()
    t0_ns = horizon_start.astype("int64").to_numpy()
    t1_ns = avail.astype("int64").to_numpy()

    linked_counts: list[int] = []
    for cik, start_ns, end_ns in zip(ciks, t0_ns, t1_ns, strict=True):
        arr = events_by_cik.get(cik)
        if arr is None or arr.size == 0:
            linked_counts.append(0)
            continue
        left = int(np.searchsorted(arr, start_ns, side="left"))
        right = int(np.searchsorted(arr, end_ns, side="right"))
        linked_counts.append(max(0, right - left))

    out["prior_8k_count"] = np.asarray(linked_counts, dtype=np.int64)
    return out
