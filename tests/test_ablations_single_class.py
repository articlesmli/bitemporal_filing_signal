from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs import ablations


def test_run_ablation_matrix_raises_on_single_class_train_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "filings.parquet"
    pd.DataFrame(
        {
            "cik": ["0000000001", "0000000001", "0000000002", "0000000002"],
            "accession_number": ["a1", "a2", "b1", "b2"],
            "acceptance_datetime": pd.to_datetime(
                [
                    "2023-03-01T00:00:00Z",
                    "2024-03-01T00:00:00Z",
                    "2023-04-01T00:00:00Z",
                    "2024-04-01T00:00:00Z",
                ],
                utc=True,
            ),
            "split": ["train", "val", "train", "val"],
        }
    ).to_parquet(input_path, index=False)

    def _fake_build_pit_features(
        df: pd.DataFrame, dissemination_lag_seconds: int = 0
    ) -> pd.DataFrame:
        out = df.copy()
        for col in ablations.FEATURE_COLS:
            out[col] = 0.0
        out["linked_base_accession"] = "base-0"
        # Single-class train (all 0), mixed val so y_tr is the trigger.
        out["next_is_amendment"] = [0.0, 1.0, 0.0, 0.0][: len(out)]
        return out

    monkeypatch.setattr(ablations, "build_pit_features", _fake_build_pit_features)

    out_json = tmp_path / "ablations.json"
    out_md = tmp_path / "ablations.md"

    with pytest.raises(ValueError, match="Degenerate training labels"):
        ablations.run_ablation_matrix(
            data_path=input_path,
            lags_seconds=(0,),
            history_fractions=(1.0,),
            out_json=out_json,
            out_md=out_md,
            n_boot=10,
        )

    assert not out_json.exists()
    assert not out_md.exists()