# Research Memo: Bitemporal SEC Filing Signal

## 1. Hypothesis & Scope
Filing cadence and amendment-chain history carry weak, heavily skewed signal for next-filing amendment risk (`next_is_amendment`). Under severe class imbalance (`val` base rate `0.0029`, `n = 340`), regularized linear models should stay better calibrated than uncalibrated gradient-boosted trees, and incomplete shard history should distort model ranking before any model-capacity gain appears.

## 2. Temporal Contract & Data Integrity
- **Timestamps:** Enforce `acceptance_datetime` for PIT split boundaries (`train <= 2024-12-31T23:59:59Z`, `val <= 2025-12-31T23:59:59Z`, `test` locked).
- **Amendment audit:** `assert_bitemporal_integrity` blocks duplicate accessions, `available_at < acceptance_ts`, and `/A` amendments preceding their base filing.
- **Failure mode (`CIK 0000002488`):** Truncated EDGAR shard history (`--max-shards 1`) omitted earlier `10-Q` base filings, triggering a false amendment-precedes-base leakage error. Raising `--max-shards` to `8` resolved the orphan chain (`0` orphan `/A` rows in `val`).

## 3. Quantitative Finding: Log-Loss vs. Brier Divergence
Across all 12 cells in `artifacts/ablations.json` (`train_keep_25pct`, `train_keep_50pct`, `train_keep_100pct` × lags `0, 60, 3600, 86400`), `LogisticRegression` beats `HistGradientBoostingClassifier` on both proper scoring rules:

| Slice | Lag (s) | LogReg LL | HGB LL | LogReg Brier | HGB Brier | Brier Gap (`HGB - LR`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_keep_25pct` | 0–86400 | 0.0164 | 0.0467 | 0.002916 | 0.002941 | +0.000025 |
| `train_keep_50pct` | 0–86400 | 0.0158 | 0.0359 | 0.002904 | 0.002941 | +0.000037 |
| `train_keep_100pct` | 0.0200 | 0.0254 | 0.002989 | 0.003384 | +0.000395 |

- **Divergence:** `HGB` log-loss improves monotonically with history depth (`0.0467` → `0.0359` → `0.0254`), yet `HGB` Brier score stays flat at `0.002941` and worsens to `0.003384` at `100%`. Capacity gains on majority negatives do not imply better probability calibration.
- **Limitation:** Uniform `dissemination_lag_seconds` is invariant under split-keyed evaluation because shifting `available_at` identically preserves within-CIK order.

## 4. Next Experiments (Before Opening `test`)
1. Evaluate lag sensitivity against a fixed `as_of_cutoff` / market `decision_time` so late filings drop out of feature windows.
2. Add rolling-origin / entity-clustered validation to test whether `HGB PR-AUC` swings (`0.0625` at `50%` vs. `0.0128` at `100%`) are pure small-sample noise.
3. Compare post-hoc probability calibration (Platt / isotonic) and hierarchical CIK/form priors.

