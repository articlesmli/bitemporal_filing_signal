from __future__ import annotations

import pandas as pd
import pytest

from bfs.leakage import LeakageError, assert_point_in_time_splits


def test_split_check_triggers_bitemporal_integrity_on_duplicate_accession() -> None:
    df = pd.DataFrame(
        [
            {
                "cik": "0000320193",
                "accession_number": "DUP-1",
                "form": "10-K",
                "acceptance_datetime": "2024-11-01T20:00:00Z",
                "available_at": "2024-11-01T20:00:00Z",
                "split": "train",
            },
            {
                "cik": "0000320193",
                "accession_number": "DUP-1",
                "form": "10-K/A",
                "acceptance_datetime": "2024-12-01T20:00:00Z",
                "available_at": "2024-12-01T20:00:00Z",
                "split": "train",
            },
        ]
    )

    with pytest.raises(LeakageError, match="duplicate accession_number"):
        assert_point_in_time_splits(df, "2024-12-31T23:59:59Z", "2025-12-31T23:59:59Z")

    # Opt-out flag still allows split-only validation
    assert_point_in_time_splits(
        df,
        "2024-12-31T23:59:59Z",
        "2025-12-31T23:59:59Z",
        check_bitemporal=False,
    )
