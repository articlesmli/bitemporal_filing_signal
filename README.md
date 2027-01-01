# Bitemporal Filing Signal (`bfs`)

Point-in-time (PIT) SEC EDGAR ingestion, leakage-audit, and ablation harness focused on bitemporal data integrity and calibrated probability evaluation. Rather than treating `next_is_amendment` as a trading or alpha signal, the repository uses it as a rare-event stress-test label to verify bitemporal joins, dissemination-lag sensitivity, history-truncation behavior, and loud failure guards across two time axes: when an event occurred (`acceptance_datetime` and filing history) and when it became observable (`available_at` with dissemination lag).

## What Can Be Done With It

* **Build a local pilot slice without bloating Git:** Fetch 2022–2025 filing metadata—including `/A` amendments (`10-K/A`, `10-Q/A`, `8-K/A`)—via `scripts/build_pilot_slice.py` while keeping raw JSON caches and large Parquet exports untracked.
* **Ingest and normalize EDGAR filing histories:** Pull and deduplicate company filing shards by CIK via `bfs ingest` while keeping accession identifiers and timestamps intact.


* **Audit point-in-time and bitemporal boundaries:** Run `bfs check-pit` to catch duplicate accessions, split-boundary leaks, `available_at` inversions, and `/A` amendment ordering errors.


* **Train and benchmark amendment-risk models:** Run `bfs train` and `bfs ablations` across per-CIK history slices (`25%`, `50%`, `100%`) and dissemination lags (`0`, `60`, `3600`, `86400` seconds), comparing `DummyClassifier`, `LogisticRegression`, and `HistGradientBoostingClassifier` with explicit `ValueError` guards for degenerate single-class targets.


* **Quantify uncertainty on skewed slices:** Compute CIK-clustered 95% bootstrap confidence intervals for `log_loss` and `brier_score`, and automatically tag underpowered validation slices (`low_power_val`).


* **Gate changes in CI and containers:** Run `ruff`, `mypy`, `pytest`, synthetic PIT checks, and Docker smoke tests before packaging research bundles.



## What Has Been Achieved

* **Resolved shard-truncation failure:** Diagnosed and fixed the `CIK 0000002488` truncation issue under shallow shard limits, eliminating orphan `/A` amendment chains in validation.


* **Documented a real calibration divergence:** Across the 12-cell ablation matrix, `LogisticRegression` beat `HistGradientBoostingClassifier` on both log-loss and Brier score; at `100%` history, HGB log-loss improved (`0.0467` to `0.0254`) while Brier score degraded (`0.002941` to `0.003384`).


* **Added honest statistical and runtime guardrails:** Wired CIK-clustered bootstrap CIs, `low_power_val` flags, and explicit single-class `ValueError` checks into `src/bfs/ablations.py` (verifying `16 passed` in `pytest` and confirming a wide `LogReg` log-loss CI of `[0.00027, 0.04987]` on a `1`-positive validation slice).


* **Built CLI, test, and release plumbing:** Established the `bfs` CLI, `scripts/build_pilot_slice.py`, adversarial leakage tests, `RESEARCH_MEMO.md`, `Dockerfile`, and `.github/workflows/ci-cd.yml` while keeping the `2026` `test` split locked.



## File Tree

```text
bitemporal_filing_signal/
├── README.md                        # Top-level thesis, quickstart commands, and holdout rules.
├── LICENSE                          # MIT open-source license text.
├── RESEARCH_MEMO.md                 # Postmortem notes on 0000002488, calibration, and limits.
├── Dockerfile                       # Container image definition for reproducible CLI and tests.
├── .dockerignore                    # Excludes local caches, raw EDGAR dumps, and build outputs.
├── .gitignore                       # Excludes raw caches, untracked Parquet slices, and build artifacts.
├── pyproject.toml                   # Package metadata, dependencies, and tool configuration.
├── scripts/
│   └── build_pilot_slice.py         # Fetches a 2022–2025 EDGAR pilot slice (including /A forms) to Parquet.
├── .github/
│   └── workflows/
│       └── ci-cd.yml                # GitHub Actions CI (lint/type/PIT/pytest), Docker build, and CD bundle.
├── src/bfs/
│   ├── __init__.py                  # Package marker and exported version/metadata.
│   ├── cli.py                       # Entry point for ingest, check-pit, train, and ablations.
│   ├── ingest.py                    # EDGAR shard retrieval, normalization, and deduplication.
│   ├── leakage.py                   # PIT split assertions and bitemporal integrity checks.
│   ├── features.py                  # Causal historical counts, ratios, gaps, and amendment links.
│   └── ablations.py                 # History/lag sweep, single-class guards, scoring, and clustered CIs.
├── tests/
│   ├── test_adversarial_leakage.py  # Adversarial boundary and ordering failure tests.
│   ├── test_cli.py                  # Subprocess CLI checks for ingest, check-pit, and ablation guards.
│   ├── test_features_and_train.py   # Feature-builder and training pipeline tests.
│   ├── test_features_chain.py       # Base-filing to /A amendment linkage tests.
│   ├── test_ingest.py               # Shard parsing and deduplication tests.
│   ├── test_leakage.py              # Core PIT assertion unit tests.
│   └── test_leakage_bitemporal.py   # Timestamp, lag, and duplicate-accession checks.
├── data/
│   ├── raw/                         # Untracked local cache for EDGAR submission JSONs.
│   └── processed/
│       └── filings.parquet          # Untracked local pilot slice (kept out of Git via .gitignore).
└── artifacts/
    ├── ablations.json               # Machine-readable 12-row ablation and CI output.
    └── ablations.md                 # Markdown summary table of ablation results.

```

## File Tree Additions Explained

* **`scripts/build_pilot_slice.py`:** Builds the 2022–2025 pilot slice from SEC EDGAR submissions with `ALLOWED_FORMS` including `10-K/A`, `10-Q/A`, and `8-K/A` so `next_is_amendment` retains positive labels instead of collapsing to a single class.
* **`.gitignore`:** Keeps `data/raw/`, untracked `data/processed/*.parquet` files, `artifacts/`, and build outputs out of Git so large local extracts do not bloat commits or CI bundles.
* **`data/raw/` and `data/processed/filings.parquet`:** Local, untracked working directories for cached SEC submission payloads and the generated pilot Parquet used by `bfs check-pit` and `bfs ablations`.
* **Updated `src/bfs/ablations.py` and `tests/test_cli.py`:** Enforce loud `ValueError` failures on degenerate/single-class targets (replacing raw `IndexError` crashes) and lock that behavior down with regression coverage.



## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e . pytest ruff mypy

# 0. Build local 2022–2025 pilot slice (includes /A amendment forms)
python scripts/build_pilot_slice.py

# 1. Verify PIT boundaries & bitemporal integrity
bfs check-pit \
  --data data/processed/filings.parquet \
  --train-end 2024-12-31T23:59:59Z \
  --val-end 2025-12-31T23:59:59Z

# 2. Run ablation matrix with CIK-clustered bootstrap CIs
bfs ablations \
  --data data/processed/filings.parquet \
  --lags-seconds 0,60,3600,86400 \
  --history-fractions 0.25,0.5,1.0 \
  --out-json artifacts/ablations.json \
  --out-md artifacts/ablations.md

# 3. Static checks & adversarial test suite
ruff check src tests
mypy src/bfs
pytest -v

```

## Steps That Should Still Be Done

1. **Commit and tag the verified state:** Confirm `git status -s` excludes `data/raw/`, untracked `data/processed/*.parquet`, and any unapproved `2026` outputs, then commit the updated code, tests, docs, and ablation artifacts.


2. **Close the lag-censoring loop:** Add fixed `as_of_cutoff` evaluation with right-censored label horizons so dissemination lag drops late filings instead of acting uniformly.


3. **Strengthen statistical power and baselines:** Add expanding/rolling-origin folds, an empirical-Bayes `(CIK, form)` baseline, and PIT-safe `8-K` linkage or item-diff features.


4. **Keep `2026` locked until freeze:** Do not run final `test` evaluation until feature definitions, lag physics, and validation metrics are frozen.



## License

MIT - see [LICENSE](https://www.google.com/search?q=LICENSE).