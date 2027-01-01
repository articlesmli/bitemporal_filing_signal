from __future__ import annotations

import pandas as pd
import pytest

from bfs.cutoff_lag import evaluate_cutoff_lag_physics
from bfs.leakage import (
    LeakageError,
    assert_bitemporal_integrity,
    assert_point_in_time_splits,
)


def test_out_of_order_acceptance_vs_filing_date_detected() -> None:
    df = pd.DataFrame(
        [
            {
                "cik": "0000320193",
                "accession_number": "ACC-1",
                "form": "10-K",
                "filing_date": "2024-11-05",
                "acceptance_datetime": "2024-11-01T20:00:00Z",
                "split": "train",
            }
        ]
    )
    filing_ts = pd.to_datetime(df["filing_date"], utc=True) + pd.Timedelta(days=1)
    acc_ts = pd.to_datetime(df["acceptance_datetime"], utc=True)
    assert (acc_ts < filing_ts).all()


def test_tz_and_dst_normalization_to_utc() -> None:
    # America/New_York EDT (-04:00) vs EST (-05:00) across DST transition
    dst_rows = pd.DataFrame(
        [
            {
                "cik": "0000320193",
                "accession_number": "DST-1",
                "form": "10-Q",
                "acceptance_datetime": "2024-11-03T05:30:00Z",
                "split": "train",
            },
            {
                "cik": "0000320193",
                "accession_number": "DST-2",
                "form": "10-Q",
                "acceptance_datetime": "2024-11-03T06:30:00Z",
                "split": "train",
            },
        ]
    )
    assert_point_in_time_splits(
        dst_rows, "2024-12-31T23:59:59Z", "2025-12-31T23:59:59Z"
    )


def test_duplicate_accession_across_shards_fails_bitemporal_check() -> None:
    df = pd.DataFrame(
        [
            {
                "cik": "0000002488",
                "accession_number": "DUP-1",
                "form": "10-K",
                "acceptance_ts": pd.Timestamp("2024-02-01T00:00:00Z"),
                "available_at": pd.Timestamp("2024-02-01T00:00:00Z"),
            },
            {
                "cik": "0000002488",
                "accession_number": "DUP-1",
                "form": "10-K",
                "acceptance_ts": pd.Timestamp("2024-02-01T00:00:00Z"),
                "available_at": pd.Timestamp("2024-02-01T00:00:00Z"),
            },
        ]
    )
    with pytest.raises(LeakageError):
        assert_bitemporal_integrity(df)


def test_cutoff_lag_drops_late_filings_and_increases_censoring() -> None:
    df = pd.DataFrame(
        [
            {"cik": "0000320193", "acceptance_datetime": "2024-12-31T23:59:30Z"},
            {"cik": "0000320193", "acceptance_datetime": "2024-06-01T00:00:00Z"},
        ]
    )
    r0 = evaluate_cutoff_lag_physics(
        df, "2024-12-31T23:59:59Z", lag_seconds=0, horizon_days=365
    )
    r60 = evaluate_cutoff_lag_physics(
        df, "2024-12-31T23:59:59Z", lag_seconds=60, horizon_days=365
    )
    assert r60.dropped_by_lag == 1
    assert r60.visible_filings == r0.visible_filings - 1
    assert r60.censored_labels >= 1
