import pandas as pd

from bfs.features import build_pit_features


def test_amendment_chain_links_and_same_timestamp_ties() -> None:
    same_ts = "2024-03-01T18:00:00Z"
    df = pd.DataFrame(
        [
            {
                "cik": "0000320193",
                "accession_number": "0001-BASE",
                "form": "10-K",
                "acceptance_datetime": same_ts,
                "split": "train",
            },
            {
                "cik": "0000320193",
                "accession_number": "0002-AMD",
                "form": "10-K/A",
                "acceptance_datetime": same_ts,
                "split": "train",
            },
            {
                "cik": "0000320193",
                "accession_number": "0003-AMD2",
                "form": "10-K/A",
                "acceptance_datetime": "2024-03-11T18:00:00Z",
                "split": "train",
            },
        ]
    )

    feat = build_pit_features(df, dissemination_lag_seconds=0).set_index(
        "accession_number"
    )

    # Same-timestamp tie: base filing precedes /A deterministically by accession_number
    assert pd.isna(feat.loc["0001-BASE", "linked_base_accession"])
    assert feat.loc["0002-AMD", "linked_base_accession"] == "0001-BASE"
    assert feat.loc["0003-AMD2", "linked_base_accession"] == "0001-BASE"
