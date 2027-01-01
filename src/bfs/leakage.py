from __future__ import annotations

from pathlib import Path

import pandas as pd


class LeakageError(ValueError):
    """Raised when a dataset violates point-in-time split or bitemporal boundaries."""


PitLeakageError = LeakageError


def _parse_utc_cutoff(value: str, label: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _load_dataset(data: Path | str | pd.DataFrame) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    data_path = Path(data)
    suffix = data_path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(data_path)
    if suffix == ".csv":
        return pd.read_csv(data_path)
    raise LeakageError(f"Unsupported dataset format: {data_path}")


def assert_point_in_time_splits(
    data: Path | str | pd.DataFrame,
    train_end: str,
    val_end: str,
    split_col: str = "split",
    time_col: str = "acceptance_datetime",
    check_bitemporal: bool = True,
    allow_missing_base_history: bool = False,
) -> None:
    df = _load_dataset(data)

    for col in (split_col, time_col):
        if col not in df.columns:
            raise LeakageError(f"Missing required column: {col}")

    ts = pd.to_datetime(df[time_col], utc=True, errors="raise")
    if ts.isna().any():
        raise LeakageError(
            f"Column '{time_col}' contains null or unparseable timestamps."
        )

    train_cutoff = _parse_utc_cutoff(train_end, "train_end")
    val_cutoff = _parse_utc_cutoff(val_end, "val_end")
    if train_cutoff >= val_cutoff:
        raise LeakageError("train_end must be earlier than val_end.")

    splits = df[split_col].astype(str)

    train_mask = splits == "train"
    if train_mask.any() and (ts[train_mask] > train_cutoff).any():
        max_train = ts[train_mask].max()
        raise LeakageError(
            f"Train split contains rows after train_end ({max_train} > {train_cutoff})."
        )

    val_mask = splits == "val"
    if val_mask.any():
        val_ts = ts[val_mask]
        if (val_ts <= train_cutoff).any() or (val_ts > val_cutoff).any():
            raise LeakageError(
                f"Val split contains rows outside ({train_cutoff}, {val_cutoff}]."
            )

    test_mask = splits == "test"
    if test_mask.any() and (ts[test_mask] <= val_cutoff).any():
        min_test = ts[test_mask].min()
        raise LeakageError(
            f"Test split contains rows on or before val_end ({min_test} <= {val_cutoff})."
        )

    if check_bitemporal and _has_bitemporal_columns(df):
        assert_bitemporal_integrity(
            df,
            allow_missing_base_history=allow_missing_base_history,
        )


def _has_bitemporal_columns(df: pd.DataFrame) -> bool:
    cols = set(df.columns)
    return (
        "accession_number" in cols
        or {"acceptance_ts", "available_at"}.issubset(cols)
        or {"cik", "form", "available_at"}.issubset(cols)
    )


def assert_bitemporal_integrity(
    df: pd.DataFrame,
    allow_missing_base_history: bool = False,
) -> None:
    if "accession_number" in df.columns:
        dupes = int(df["accession_number"].duplicated().sum())
        if dupes > 0:
            raise LeakageError(f"Found {dupes} duplicate accession_number rows.")

    if {"acceptance_ts", "available_at"}.issubset(df.columns):
        acc = pd.to_datetime(df["acceptance_ts"], utc=True, errors="raise")
        avail = pd.to_datetime(df["available_at"], utc=True, errors="raise")
        if (avail < acc).any():
            raise LeakageError("Found rows where available_at precedes acceptance_ts.")

    if {"cik", "form", "available_at"}.issubset(df.columns):
        work = df.copy()
        work["avail_ts"] = pd.to_datetime(
            work["available_at"], utc=True, errors="raise"
        )
        work["base_form"] = work["form"].astype(str).str.replace("/A", "", regex=False)
        work["is_amendment"] = work["form"].astype(str).str.endswith("/A")

        base_df = work[~work["is_amendment"]]
        amend_df = work[work["is_amendment"]]
        if amend_df.empty or base_df.empty:
            return

        base_min = base_df.groupby(["cik", "base_form"])["avail_ts"].min()

        for _, row in amend_df.iterrows():
            key = (row["cik"], row["base_form"])
            if key not in base_min.index:
                continue
            min_base_ts = base_min.loc[key]
            if row["avail_ts"] < min_base_ts:
                if allow_missing_base_history:
                    continue
                acc = row.get("accession_number", "<unknown>")
                raise LeakageError(
                    f"Amendment precedes base filing for CIK {row['cik']} form {row['form']} "
                    f"(accession={acc}, avail={row['avail_ts']}, earliest_base={min_base_ts})."
                )
