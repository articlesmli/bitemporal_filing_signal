from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bfs.ablations import run_ablation_matrix
from bfs.ingest import ingest_edgar_filings
from bfs.leakage import PitLeakageError, assert_point_in_time_splits
from bfs.train import train_baseline


def _parse_int_tuple(raw: str) -> tuple[int, ...]:
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Expected at least one integer value.")
    return tuple(int(item) for item in parts)


def _parse_float_tuple(raw: str) -> tuple[float, ...]:
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Expected at least one float value.")
    return tuple(float(item) for item in parts)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bfs",
        description="Bitemporal Filing Signal CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_pit_parser = subparsers.add_parser(
        "check-pit",
        help="Validate point-in-time train/val/test split boundaries.",
    )
    check_pit_parser.add_argument(
        "--data",
        required=True,
        help="Path to a Parquet or CSV filings dataset.",
    )
    check_pit_parser.add_argument(
        "--train-end",
        required=True,
        help="ISO-8601 UTC cutoff separating train and val.",
    )
    check_pit_parser.add_argument(
        "--val-end",
        required=True,
        help="ISO-8601 UTC cutoff separating val and test.",
    )
    check_pit_parser.add_argument(
        "--split-col",
        default="split",
        help="Name of the split column (default: split).",
    )
    check_pit_parser.add_argument(
        "--time-col",
        default="acceptance_datetime",
        help="Name of the timestamp column (default: acceptance_datetime).",
    )

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Fetch SEC EDGAR submissions into a PIT-split Parquet file.",
    )
    ingest_parser.add_argument(
        "--out",
        default="data/processed/filings.parquet",
        help="Output Parquet path (default: data/processed/filings.parquet).",
    )
    ingest_parser.add_argument(
        "--raw-dir",
        default="data/raw/edgar",
        help="Cache directory for raw EDGAR JSON (default: data/raw/edgar).",
    )
    ingest_parser.add_argument(
        "--limit-companies",
        type=int,
        default=25,
        help="Maximum companies to fetch from company_tickers.json (default: 25).",
    )
    ingest_parser.add_argument(
        "--max-shards",
        type=int,
        default=1,
        help="Maximum historical submission shards per company (default: 1).",
    )
    ingest_parser.add_argument(
        "--no-shards",
        action="store_true",
        help="Skip historical filings.files shards and read only recent filings.",
    )
    ingest_parser.add_argument(
        "--train-end",
        default="2024-12-31T23:59:59Z",
        help="ISO-8601 UTC cutoff separating train and val.",
    )
    ingest_parser.add_argument(
        "--val-end",
        default="2025-12-31T23:59:59Z",
        help="ISO-8601 UTC cutoff separating val and test.",
    )
    ingest_parser.add_argument(
        "--sleep-s",
        type=float,
        default=0.25,
        help="Base delay between SEC requests in seconds (default: 0.25).",
    )
    ingest_parser.add_argument(
        "--user-agent",
        default="bitemporal_filing_signal research@example.com",
        help="SEC EDGAR User-Agent header with contact email.",
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Train baseline models on PIT filing features.",
    )
    train_parser.add_argument(
        "--data",
        default="data/processed/filings.parquet",
        help="Input Parquet or CSV filings dataset (default: data/processed/filings.parquet).",
    )
    train_parser.add_argument(
        "--lag-seconds",
        type=int,
        default=0,
        help="Dissemination lag added to acceptance_datetime for available_at (default: 0).",
    )
    train_parser.add_argument(
        "--metrics-out",
        default="artifacts/train_metrics.json",
        help="Path to write JSON metrics artifact (default: artifacts/train_metrics.json).",
    )
    train_parser.add_argument(
        "--no-save-metrics",
        action="store_true",
        help="Skip writing the JSON metrics artifact.",
    )
    train_parser.add_argument(
        "--eval-test",
        action="store_true",
        help="Also compute metrics on the held-out test split.",
    )

    ablations_parser = subparsers.add_parser(
        "ablations",
        help="Run lag and history-truncation ablation matrix.",
    )
    ablations_parser.add_argument(
        "--data",
        default="data/processed/filings.parquet",
        help="Input Parquet or CSV filings dataset (default: data/processed/filings.parquet).",
    )
    ablations_parser.add_argument(
        "--lags-seconds",
        type=_parse_int_tuple,
        default=(0, 60, 3600, 86400),
        help="Comma-separated dissemination lags in seconds (default: 0,60,3600,86400).",
    )
    ablations_parser.add_argument(
        "--history-fractions",
        type=_parse_float_tuple,
        default=(0.25, 0.5, 1.0),
        help="Comma-separated train history fractions per CIK (default: 0.25,0.5,1.0).",
    )
    ablations_parser.add_argument(
        "--out-json",
        default="artifacts/ablations.json",
        help="Output JSON matrix path (default: artifacts/ablations.json).",
    )
    ablations_parser.add_argument(
        "--out-md",
        default="artifacts/ablations.md",
        help="Output Markdown table path (default: artifacts/ablations.md).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "check-pit":
        try:
            assert_point_in_time_splits(
                data=Path(args.data),
                train_end=args.train_end,
                val_end=args.val_end,
                split_col=args.split_col,
                time_col=args.time_col,
            )
        except PitLeakageError as exc:
            print(f"PIT check failed: {exc}", file=sys.stderr)
            return 1

        print("PIT check passed.")
        return 0

    if args.command == "ingest":
        df = ingest_edgar_filings(
            out_path=Path(args.out),
            raw_dir=Path(args.raw_dir),
            limit_companies=args.limit_companies,
            include_history_shards=not args.no_shards,
            max_shards_per_company=args.max_shards,
            train_end=args.train_end,
            val_end=args.val_end,
            user_agent=args.user_agent,
            sleep_s=args.sleep_s,
        )
        print(f"Ingested {len(df)} rows across {df['cik'].nunique()} CIKs.")
        return 0

    if args.command == "train":
        metrics_path = None if args.no_save_metrics else Path(args.metrics_out)
        res = train_baseline(
            data_path=Path(args.data),
            dissemination_lag_seconds=args.lag_seconds,
            eval_test=args.eval_test,
            metrics_out=metrics_path,
        )
        print(
            f"train={res.train_rows} val={res.val_rows} "
            f"dummy_val_logloss={res.dummy_val_log_loss:.4f} "
            f"logreg_val_logloss={res.logreg_val_log_loss:.4f} "
            f"hgb_val_logloss={res.val_log_loss:.4f} "
            f"hgb_val_auc={res.val_roc_auc}"
        )
        if res.test_log_loss is not None:
            print(f"test_logloss={res.test_log_loss:.4f} test_auc={res.test_roc_auc}")
        if res.metrics_path is not None:
            print(f"Saved metrics to {res.metrics_path}")
        return 0

    if args.command == "ablations":
        out_md = Path(args.out_md)
        rows = run_ablation_matrix(
            data_path=Path(args.data),
            lags_seconds=args.lags_seconds,
            history_fractions=args.history_fractions,
            out_json=Path(args.out_json),
            out_md=out_md,
        )
        print(f"Wrote {len(rows)} ablation rows. Markdown summary: {out_md}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
