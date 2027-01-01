from __future__ import annotations

from pathlib import Path
import pandas as pd

from bfs.features import build_pit_features
from bfs.leakage import assert_bitemporal_integrity
from bfs.train import train_baseline


def test_pit_features_no_future_leakage_and_train_runs(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "cik": "0000320193",
                "accession_number": "A1",
                "form": "10-K",
                "acceptance_datetime": "2023-11-01T20:00:00Z",
                "split": "train",
            },
            {
                "cik": "0000320193",
                "accession_number": "A2",
                "form": "10-K/A",
                "acceptance_datetime": "2024-02-01T20:00:00Z",
                "split": "train",
            },
            {
                "cik": "0000320193",
                "accession_number": "A3",
                "form": "10-Q",
                "acceptance_datetime": "2025-05-01T20:00:00Z",
                "split": "val",
            },
            {
                "cik": "0000320193",
                "accession_number": "A4",
                "form": "10-Q/A",
                "acceptance_datetime": "2025-08-01T20:00:00Z",
                "split": "val",
            },
        ]
    )
    path = tmp_path / "filings.parquet"
    df.to_parquet(path, index=False)

    feat = build_pit_features(df, dissemination_lag_seconds=60)
    assert_bitemporal_integrity(feat)
    assert feat.loc[0, "prior_total_count"] == 0
    assert feat.loc[1, "prior_amendment_count"] == 0
    assert feat.loc[2, "prior_amendment_count"] == 1

    res = train_baseline(path, dissemination_lag_seconds=60, eval_test=False)
    assert res.train_rows == 2  # A1 -> 1, A2 -> 0
    assert res.val_rows == 1    # A3 -> 1; A4 is NaN (last row)
    assert res.test_log_loss is None