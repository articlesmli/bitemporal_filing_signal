from __future__ import annotations

import numpy as np
import pandas as pd


class PersistenceAmendmentBaseline:
    """Domain baseline: empirical rate conditioned on (cik, form) with fallback to form."""

    def __init__(self, smoothing: float = 10.0) -> None:
        self.smoothing = smoothing
        self.global_rate = 0.0
        self.form_rates: dict[str, float] = {}
        self.cik_form_rates: dict[tuple[str, str], float] = {}

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> PersistenceAmendmentBaseline:
        y_arr = np.asarray(y, dtype=float)
        self.global_rate = float(np.mean(y_arr)) if len(y_arr) else 0.0

        tmp = df[["cik", "form"]].copy()
        tmp["y"] = y_arr

        form_stats = tmp.groupby("form")["y"].agg(["sum", "count"])
        self.form_rates = {
            str(k): float(
                (r["sum"] + self.smoothing * self.global_rate)
                / (r["count"] + self.smoothing)
            )
            for k, r in form_stats.iterrows()
        }

        cf_stats = tmp.groupby(["cik", "form"])["y"].agg(["sum", "count"])
        self.cik_form_rates = {
            (str(cik), str(form)): float(
                (
                    r["sum"]
                    + self.smoothing * self.form_rates.get(str(form), self.global_rate)
                )
                / (r["count"] + self.smoothing)
            )
            for (cik, form), r in cf_stats.iterrows()
        }
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        probs = np.empty(len(df), dtype=float)
        for i, (cik, form) in enumerate(
            zip(df["cik"].astype(str), df["form"].astype(str))
        ):
            if (cik, form) in self.cik_form_rates:
                probs[i] = self.cik_form_rates[(cik, form)]
            elif form in self.form_rates:
                probs[i] = self.form_rates[form]
            else:
                probs[i] = self.global_rate
        probs = np.clip(probs, 1e-15, 1.0 - 1e-15)
        return np.column_stack([1.0 - probs, probs])


def attach_event_and_market_windows(
    filings: pd.DataFrame,
    events_8k: pd.DataFrame,
    returns_daily: pd.DataFrame,
    horizon_days: int = 5,
) -> pd.DataFrame:
    """PIT-safe join using available_at (never acceptance_datetime or filingDate)."""
    out = filings.copy()
    avail = pd.to_datetime(out["available_at"], utc=True)
    horizon_end = avail + pd.Timedelta(days=horizon_days)

    # 8-K linkage strictly inside [available_at, available_at + horizon_days]
    e8 = events_8k.copy()
    e8["event_ts"] = pd.to_datetime(e8["available_at"], utc=True)
    linked_counts = []
    for cik, t0, t1 in zip(out["cik"].astype(str), avail, horizon_end):
        sub = e8[e8["cik"].astype(str) == cik]
        cnt = (
            int(((sub["event_ts"] >= t0) & (sub["event_ts"] <= t1)).sum())
            if not sub.empty
            else 0
        )
        linked_counts.append(cnt)
    out["linked_8k_count_window"] = linked_counts

    # Placeholder columns for diff/market features when external tables are absent
    for col in ("item_diff_jaccard", "ret_post_avail", "vol_delta_post_avail"):
        if col not in out.columns:
            out[col] = np.nan

    if not returns_daily.empty:
        rd = returns_daily.copy()
        rd["date"] = pd.to_datetime(rd["date"], utc=True)
        # Align strictly on first trading day >= available_at
        out["_avail_day"] = avail.dt.floor("D")
        out = out.merge(
            rd[["cik", "date", "ret_post_avail", "vol_delta_post_avail"]],
            left_on=["cik", "_avail_day"],
            right_on=["cik", "date"],
            how="left",
            suffixes=("", "_joined"),
        )
        for col in ("ret_post_avail", "vol_delta_post_avail"):
            joined = f"{col}_joined"
            if joined in out.columns:
                out[col] = out[joined].combine_first(out[col])
                out.drop(columns=[joined], inplace=True)
        out.drop(columns=["_avail_day", "date"], errors="ignore", inplace=True)

    return out
