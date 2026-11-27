"""Factor combination.

Weights must be estimated walk-forward in production research; these helpers
only implement the arithmetic and leave the estimation window to the caller.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

__all__ = ["combine_equal", "combine_weighted"]


def combine_equal(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    *,
    date_col: str = "date",
) -> pd.Series:
    """Equal-weight average of standardized factors."""

    missing = [column for column in factor_cols if column not in df.columns]
    if missing:
        raise KeyError(f"missing factor columns: {missing}")
    return df[factor_cols].mean(axis=1).rename("factor_composite")


def combine_weighted(
    df: pd.DataFrame,
    weights: Mapping[str, float],
    *,
    normalize: bool = True,
) -> pd.Series:
    """Weighted sum of factors, optionally rescaling weights to sum to one."""

    missing = [column for column in weights if column not in df.columns]
    if missing:
        raise KeyError(f"missing factor columns: {missing}")
    total = sum(abs(value) for value in weights.values())
    if normalize and total > 0:
        weights = {column: value / total for column, value in weights.items()}
    composite = sum(df[column] * weight for column, weight in weights.items())
    return composite.rename("factor_composite")
