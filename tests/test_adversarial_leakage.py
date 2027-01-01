from __future__ import annotations

import pandas as pd
import pytest

from bfs.features import build_pit_features
from bfs.leakage import (
    LeakageError,
    assert_bitemporal_integrity,
    assert_point_in_time_splits,
)


def test_catches_one_second_future_train_leak() -> None:
    df = pd.DataFrame(
        [
            {
                "cik": "0000320193",
                "accession_number": "ACC-1",
                "form": "10-K",
                "acceptance_datetime": "2025-01-01T00:00:01Z",
                "split": "train",
            }
        ]
    )
    with pytest.raises(LeakageError):
        assert_point_in_time_splits(df, "2025-01-01T00:00:00Z", "2025-12-31T23:59:59Z")


def test_catches_backdated_amendment_before_base_filing() -> None:
    df = pd.DataFrame(
        [
            {
                "cik": "0000002488",
                "accession_number": "BASE-1",
                "form": "10-Q",
                "acceptance_ts": pd.Timestamp("2024-08-01T00:00:00Z"),
                "available_at": pd.Timestamp("2024-08-01T00:00:00Z"),
            },
            {
                "cik": "0000002488",
                "accession_number": "AMD-EARLY",
                "form": "10-Q/A",
                "acceptance_ts": pd.Timestamp("2024-07-01T00:00:00Z"),
                "available_at": pd.Timestamp("2024-07-01T00:00:00Z"),
            },
        ]
    )
    with pytest.raises(LeakageError, match="Amendment precedes base filing"):
        assert_bitemporal_integrity(df)


def test_as_of_cutoff_blocks_future_amendment_chain_contamination() -> None:
    df = pd.DataFrame(
        [
            {
                "cik": "0000320193",
                "accession_number": "F1",
                "form": "10-K",
                "acceptance_datetime": "2024-11-01T20:00:00Z",
                "split": "train",
            },
            {
                "cik": "0000320193",
                "accession_number": "F2",
                "form": "10-K/A",
                "acceptance_datetime": "2025-03-01T20:00:00Z",
                "split": "val",
            },
        ]
    )
    pit = build_pit_features(df, as_of_cutoff="2024-12-31T23:59:59Z")
    assert set(pit["accession_number"]) == {"F1"}
    assert pit["prior_amendment_count"].iloc[0] == 0
