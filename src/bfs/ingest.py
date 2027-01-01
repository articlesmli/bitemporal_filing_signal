from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"


def _as_str_any_dict(obj: Any, context: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object for {context}, got {type(obj).__name__}")
    return {str(k): v for k, v in obj.items()}


def _get_json(
    url: str,
    user_agent: str,
    cache_path: Path,
    sleep_s: float = 0.25,
    timeout_s: float = 15.0,
    retries: int = 3,
) -> dict[str, Any]:
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            return _as_str_any_dict(cached, f"cache {cache_path}")
        except (json.JSONDecodeError, ValueError):
            cache_path.unlink(missing_ok=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        time.sleep(sleep_s * attempt)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read()
            payload = json.loads(raw.decode("utf-8"))
            normalized = _as_str_any_dict(payload, url)
            tmp_path = cache_path.with_suffix(".tmp")
            tmp_path.write_bytes(raw)
            tmp_path.replace(cache_path)
            return normalized
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            last_err = exc

    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts") from last_err


def _rows_from_block(
    block: dict[str, Any], cik: str, ticker: str, forms: set[str]
) -> list[dict[str, Any]]:
    acc = block.get("accessionNumber", [])
    form = block.get("form", [])
    fdate = block.get("filingDate", [])
    adate = block.get("acceptanceDateTime", [])

    rows: list[dict[str, Any]] = []
    for a, f, fd, ad in zip(acc, form, fdate, adate, strict=True):
        if f in forms and ad:
            rows.append(
                {
                    "cik": cik,
                    "ticker": ticker,
                    "accession_number": a,
                    "form": f,
                    "filing_date": fd,
                    "acceptance_datetime": ad,
                }
            )
    return rows


def ingest_edgar_filings(
    out_path: Path = Path("data/processed/filings.parquet"),
    raw_dir: Path = Path("data/raw/edgar"),
    limit_companies: int = 25,
    include_history_shards: bool = True,
    max_shards_per_company: int = 1,
    forms: tuple[str, ...] = ("10-K", "10-Q", "8-K", "10-K/A", "10-Q/A"),
    train_end: str = "2024-12-31T23:59:59Z",
    val_end: str = "2025-12-31T23:59:59Z",
    user_agent: str = "bitemporal_filing_signal research@example.com",
    sleep_s: float = 0.25,
) -> pd.DataFrame:
    tickers_payload = _get_json(
        TICKERS_URL, user_agent, raw_dir / "company_tickers.json", sleep_s=sleep_s
    )
    companies = list(tickers_payload.values())[:limit_companies]

    form_set = set(forms)
    all_rows: list[dict[str, Any]] = []

    for idx, entry in enumerate(companies, start=1):
        entry_dict = _as_str_any_dict(entry, "company entry")
        cik = f"{int(entry_dict['cik_str']):010d}"
        ticker = str(entry_dict.get("ticker", ""))
        print(f"[{idx}/{len(companies)}] {ticker or cik}", flush=True)

        sub_name = f"CIK{cik}.json"
        sub = _get_json(
            SUBMISSIONS_URL.format(name=sub_name),
            user_agent,
            raw_dir / "submissions" / sub_name,
            sleep_s=sleep_s,
        )
        filings = _as_str_any_dict(sub.get("filings", {}), f"filings for {cik}")
        recent = _as_str_any_dict(filings.get("recent", {}), f"recent filings for {cik}")
        all_rows.extend(_rows_from_block(recent, cik, ticker, form_set))

        if include_history_shards:
            raw_shards = filings.get("files", [])
            shards = raw_shards[:max_shards_per_company] if isinstance(raw_shards, list) else []
            for shard in shards:
                shard_dict = _as_str_any_dict(shard, f"shard metadata for {cik}")
                shard_name = shard_dict.get("name")
                if not shard_name:
                    continue
                shard_data = _get_json(
                    SUBMISSIONS_URL.format(name=str(shard_name)),
                    user_agent,
                    raw_dir / "shards" / str(shard_name),
                    sleep_s=sleep_s,
                )
                all_rows.extend(_rows_from_block(shard_data, cik, ticker, form_set))

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["accession_number"])
    ts = pd.to_datetime(df["acceptance_datetime"], utc=True)

    t_cut = pd.Timestamp(train_end)
    v_cut = pd.Timestamp(val_end)
    t_cut = t_cut.tz_localize("UTC") if t_cut.tzinfo is None else t_cut.tz_convert("UTC")
    v_cut = v_cut.tz_localize("UTC") if v_cut.tzinfo is None else v_cut.tz_convert("UTC")

    df["split"] = "test"
    df.loc[ts <= t_cut, "split"] = "train"
    df.loc[(ts > t_cut) & (ts <= v_cut), "split"] = "val"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df
