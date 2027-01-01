import pandas as pd
import pytest

from bfs.leakage import LeakageError, assert_point_in_time_splits


def test_rejects_future_train_row() -> None:
    df = pd.DataFrame(
        [
            {"split": "train", "acceptance_datetime": "2025-02-01T00:00:00Z"},
            {"split": "val", "acceptance_datetime": "2025-06-01T00:00:00Z"},
            {"split": "test", "acceptance_datetime": "2026-02-01T00:00:00Z"},
        ]
    )
    with pytest.raises(LeakageError):
        assert_point_in_time_splits(df, "2024-12-31T23:59:59Z", "2025-12-31T23:59:59Z")
