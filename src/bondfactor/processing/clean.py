"""Cross-sectional cleaning and standardization."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["winsorize_mad", "zscore", "rank_pct", "cross_sectional_transform"]


def winsorize_mad(series: pd.Series, n: float = 5.0) -> pd.Series:
    """Clip a series at ``median ± n × 1.4826 × MAD``.

    The 1.4826 factor makes the MAD a consistent estimator of the standard
    deviation under normality.
    """

    values = pd.to_numeric(series, errors="coerce")
    median = values.median()
    mad = (values - median).abs().median()
    if pd.isna(mad) or mad == 0:
        return values
    scale = 1.4826 * mad
    return values.clip(lower=median - n * scale, upper=median + n * scale)


def zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    std = values.std(ddof=0)
    if pd.isna(std) or std == 0:
        return values * 0.0
    return (values - values.mean()) / std


def rank_pct(series: pd.Series) -> pd.Series:
    """Cross-sectional percentile rank in ``[0, 1]``; NaNs remain NaN."""

    values = pd.to_numeric(series, errors="coerce")
    if values.notna().sum() == 0:
        return values
    return values.rank(pct=True, method="average")


def cross_sectional_transform(
    df: pd.DataFrame,
    factor_col: str,
    *,
    date_col: str = "date",
    method: str = "zscore",
    winsorize: bool = True,
    n_mad: float = 5.0,
) -> pd.Series:
    """Apply a per-date transform and return a series aligned to ``df``."""

    if factor_col not in df.columns:
        raise KeyError(factor_col)
    out = pd.Series(np.nan, index=df.index, name=f"{factor_col}_{method}")
    grouped = df.groupby(date_col, sort=False, observed=True)
    for _, idx in grouped.groups.items():
        values = df.loc[idx, factor_col]
        if winsorize:
            values = winsorize_mad(values, n_mad)
        if method == "zscore":
            out.loc[idx] = zscore(values)
        elif method == "rank":
            out.loc[idx] = rank_pct(values)
        else:
            raise ValueError(f"unknown method: {method}")
    return out
