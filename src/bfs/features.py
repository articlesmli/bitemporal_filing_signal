from __future__ import annotations

import numpy as np
import pandas as pd


def _normalize_optional_accession(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _base_form(form: object) -> str:
    text = str(form).strip().upper()
    return text[:-2] if text.endswith("/A") else text


def _is_amendment_form(form: object) -> bool:
    return str(form).strip().upper().endswith("/A")


def build_pit_features(
    df: pd.DataFrame,
    dissemination_lag_seconds: int = 0,
    as_of_cutoff: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build causal, point-in-time filing features and amendment-chain links."""
    empty_cols = (
        "acceptance_ts",
        "available_at",
        "is_amendment",
        "linked_base_accession",
        "prior_total_count",
        "prior_365d_count",
        "prior_amendment_count",
        "prior_same_form_count",
        "amendment_ratio",
        "days_since_prev_filing",
        "next_is_amendment",
    )
    if df.empty:
        out = df.copy()
        for col in empty_cols:
            if col not in out.columns:
                out[col] = pd.Series(dtype="object")
        return out

    work = df.copy()
    work["cik"] = work["cik"].astype(str).str.zfill(10)
    work["accession_number"] = work["accession_number"].astype(str)
    work["form"] = work["form"].astype(str).str.strip().str.upper()

    acceptance_ts = pd.to_datetime(work["acceptance_datetime"], utc=True, errors="raise")
    work["acceptance_ts"] = acceptance_ts
    work["available_at"] = acceptance_ts + pd.to_timedelta(
        int(dissemination_lag_seconds), unit="s"
    )

    if as_of_cutoff is not None:
        cutoff_ts = pd.to_datetime(as_of_cutoff, utc=True, errors="raise")
        work = work[work["acceptance_ts"] <= cutoff_ts].copy()
        if work.empty:
            out = work
            for col in empty_cols:
                if col not in out.columns:
                    out[col] = pd.Series(dtype="object")
            return out

    if "linked_base_accession" in work.columns:
        work["linked_base_accession"] = work["linked_base_accession"].map(
            _normalize_optional_accession
        )
    else:
        work["linked_base_accession"] = None

    work["is_amendment"] = work["form"].map(_is_amendment_form).astype(int)

    # Deterministic tie-breaking: timestamp, then accession_number within each CIK.
    work = work.sort_values(
        ["cik", "acceptance_ts", "accession_number"],
        kind="mergesort",
    ).reset_index(drop=True)

    prior_total = np.zeros(len(work), dtype=int)
    prior_365d = np.zeros(len(work), dtype=int)
    prior_amendment = np.zeros(len(work), dtype=int)
    prior_same_form = np.zeros(len(work), dtype=int)
    amendment_ratio = np.zeros(len(work), dtype=float)
    days_since_prev = np.full(len(work), np.nan, dtype=float)
    linked_base: list[str | None] = [
        _normalize_optional_accession(v) for v in work["linked_base_accession"].tolist()
    ]
    next_is_amendment = np.full(len(work), np.nan, dtype=float)

    window_365d = pd.Timedelta(days=365)

    for _, idxs in work.groupby("cik", sort=False).groups.items():
        idx_list = list(idxs)
        seen_ts: list[pd.Timestamp] = []
        seen_forms: list[str] = []
        seen_is_amd: list[int] = []
        last_base_by_form: dict[str, str] = {}

        for pos, row_idx in enumerate(idx_list):
            ts = work.at[row_idx, "acceptance_ts"]
            form = work.at[row_idx, "form"]
            base_form = _base_form(form)
            is_amd = int(work.at[row_idx, "is_amendment"])
            acc = str(work.at[row_idx, "accession_number"])

            n_prior = len(seen_ts)
            prior_total[row_idx] = n_prior
            if n_prior > 0:
                cutoff = ts - window_365d
                prior_365d[row_idx] = sum(1 for t in seen_ts if t >= cutoff)
                prior_amendment[row_idx] = sum(seen_is_amd)
                prior_same_form[row_idx] = sum(1 for f in seen_forms if f == form)
                amendment_ratio[row_idx] = prior_amendment[row_idx] / float(n_prior)
                delta = ts - seen_ts[-1]
                days_since_prev[row_idx] = delta.total_seconds() / 86400.0

            if is_amd == 1:
                if linked_base[row_idx] is None:
                    linked_base[row_idx] = last_base_by_form.get(base_form)
            else:
                last_base_by_form[base_form] = acc
                linked_base[row_idx] = None

            if pos + 1 < len(idx_list):
                next_idx = idx_list[pos + 1]
                next_is_amendment[row_idx] = float(work.at[next_idx, "is_amendment"])

            seen_ts.append(ts)
            seen_forms.append(form)
            seen_is_amd.append(is_amd)

    work["prior_total_count"] = prior_total
    work["prior_365d_count"] = prior_365d
    work["prior_amendment_count"] = prior_amendment
    work["prior_same_form_count"] = prior_same_form
    work["amendment_ratio"] = amendment_ratio
    work["days_since_prev_filing"] = days_since_prev
    work["linked_base_accession"] = pd.Series(linked_base, dtype="object")
    work["next_is_amendment"] = next_is_amendment

    return work