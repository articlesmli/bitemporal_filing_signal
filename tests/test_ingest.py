from __future__ import annotations

from pathlib import Path

from bfs import ingest as ingest_mod


def test_ingest_formats_cik_paginates_shards_and_dedupes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    payloads = {
        "company_tickers.json": {
            "0": {"cik_str": 320193, "ticker": "AAPL"},
        },
        "CIK0000320193.json": {
            "filings": {
                "recent": {
                    "accessionNumber": ["0001", "0002"],
                    "form": ["10-K", "8-K"],
                    "filingDate": ["2024-11-01", "2025-02-01"],
                    "acceptanceDateTime": [
                        "2024-11-01T20:00:00.000Z",
                        "2025-02-01T20:00:00.000Z",
                    ],
                },
                "files": [{"name": "CIK0000320193-submissions-001.json"}],
            }
        },
        "CIK0000320193-submissions-001.json": {
            "accessionNumber": ["0001", "0003"],
            "form": ["10-K", "10-Q/A"],
            "filingDate": ["2024-11-01", "2026-03-01"],
            "acceptanceDateTime": [
                "2024-11-01T20:00:00.000Z",
                "2026-03-01T20:00:00.000Z",
            ],
        },
    }

    def fake_get_json(url: str, user_agent: str, cache_path: Path, **kwargs) -> dict:
        return payloads[cache_path.name]

    monkeypatch.setattr(ingest_mod, "_get_json", fake_get_json)

    out_path = tmp_path / "filings.parquet"
    df = ingest_mod.ingest_edgar_filings(
        out_path=out_path,
        raw_dir=tmp_path / "raw",
        limit_companies=1,
        include_history_shards=True,
        max_shards_per_company=1,
    )

    assert out_path.exists()
    assert list(df["cik"].unique()) == ["0000320193"]
    assert len(df) == 3  # 0001 deduplicated across recent + shard
    assert set(df["split"]) == {"train", "val", "test"}
