from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd


def _write_splits(path: Path, train_ts: str, val_ts: str, test_ts: str) -> None:
    df = pd.DataFrame(
        [
            {"split": "train", "acceptance_datetime": train_ts},
            {"split": "val", "acceptance_datetime": val_ts},
            {"split": "test", "acceptance_datetime": test_ts},
        ]
    )
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def test_check_pit_passes_on_parquet(tmp_path: Path) -> None:
    data_path = tmp_path / "filings.parquet"
    _write_splits(
        data_path,
        "2024-11-01T20:00:00Z",
        "2025-06-01T20:00:00Z",
        "2026-03-01T20:00:00Z",
    )

    proc = subprocess.run(
        [
            "bfs",
            "check-pit",
            "--data",
            str(data_path),
            "--train-end",
            "2024-12-31T23:59:59Z",
            "--val-end",
            "2025-12-31T23:59:59Z",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "PIT check passed." in proc.stdout


def test_check_pit_fails_on_leaking_csv(tmp_path: Path) -> None:
    data_path = tmp_path / "filings.csv"
    _write_splits(
        data_path,
        "2025-02-01T00:00:00Z",
        "2025-06-01T20:00:00Z",
        "2026-03-01T20:00:00Z",
    )

    proc = subprocess.run(
        [
            "bfs",
            "check-pit",
            "--data",
            str(data_path),
            "--train-end",
            "2024-12-31T23:59:59Z",
            "--val-end",
            "2025-12-31T23:59:59Z",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "PIT check failed:" in proc.stderr


def test_cli_runs_from_subdirectory(tmp_path: Path) -> None:
    subdir = tmp_path / "nested"
    subdir.mkdir()
    data_path = tmp_path / "filings.parquet"
    _write_splits(
        data_path,
        "2024-11-01T20:00:00Z",
        "2025-06-01T20:00:00Z",
        "2026-03-01T20:00:00Z",
    )

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "bfs.cli",
            "check-pit",
            "--data",
            str(data_path),
            "--train-end",
            "2024-12-31T23:59:59Z",
            "--val-end",
            "2025-12-31T23:59:59Z",
        ],
        cwd=subdir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
