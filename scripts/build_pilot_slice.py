import time
from pathlib import Path
import pandas as pd
import requests

TICKERS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "JPM", "BAC", "GS",
    "XOM", "CVX", "JNJ", "UNH", "PG", "KO", "HD", "COST", "AVGO", "CRM",
    "AMD", "INTC", "NFLX", "DIS", "V", "MA", "WMT", "ABBV", "MRK", "LLY",
]

ALLOWED_FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A", "8-K", "8-K/A"}
HEADERS = {"User-Agent": "ResearchPipelineContact research@example.com"}
OUT_PATH = Path("data/processed/filings.parquet")
CACHE_DIR = Path("data/raw/submissions")


def get_ticker_to_cik() -> dict[str, str]:
    resp = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers=HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return {
        row["ticker"].upper(): f"{int(row['cik_str']):010d}"
        for row in data.values()
    }


def fetch_submissions(cik: str) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"CIK{cik}.json"
    if cache_file.exists():
        return pd.read_json(cache_file, typ="series").to_dict() if False else __import__("json").loads(cache_file.read_text())

    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    cache_file.write_text(resp.text)
    time.sleep(0.2)  # polite pacing
    return resp.json()


def assign_split(ts: pd.Timestamp) -> str:
    if ts <= pd.Timestamp("2023-12-31T23:59:59Z"):
        return "train"
    if ts <= pd.Timestamp("2024-12-31T23:59:59Z"):
        return "val"
    return "test"


def main() -> None:
    ticker_map = get_ticker_to_cik()
    rows: list[dict] = []

    for ticker in TICKERS:
        cik = ticker_map.get(ticker)
        if not cik:
            continue
        payload = fetch_submissions(cik)
        recent = payload.get("filings", {}).get("recent", {})

        forms = recent.get("form", [])
        acc = recent.get("accessionNumber", [])
        filing_dates = recent.get("filingDate", [])
        report_dates = recent.get("reportDate", [])
        acceptance = recent.get("acceptanceDateTime", [])

        for i in range(len(forms)):
            form = forms[i]
            if form not in ALLOWED_FORMS:
                continue
            acc_dt = pd.to_datetime(acceptance[i], utc=True, errors="coerce")
            if pd.isna(acc_dt):
                continue
            if not (pd.Timestamp("2022-01-01T00:00:00Z") <= acc_dt <= pd.Timestamp("2025-12-31T23:59:59Z")):
                continue

            rows.append({
                "ticker": ticker,
                "cik": cik,
                "accession_number": acc[i],
                "form": form,
                "report_date": report_dates[i],
                "filing_date": filing_dates[i],
                "acceptance_datetime": acc_dt.isoformat(),
                "split": assign_split(acc_dt),
            })

    df = pd.DataFrame(rows).drop_duplicates(subset=["cik", "accession_number"])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)
    print(f"Wrote {len(df)} rows across {df['ticker'].nunique()} tickers to {OUT_PATH}")


if __name__ == "__main__":
    main()
