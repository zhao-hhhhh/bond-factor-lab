"""Cross-sectional neutralization against risk exposures.

Typical bond exposures: modified duration (and its square), log outstanding
size, rating dummies, and bond-type dummies. Neutralizing duration is essential
for credit factors, otherwise a "credit spread" factor mostly sorts duration.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

__all__ = ["neutralize"]


def _design_matrix(
    frame: pd.DataFrame,
    exposures: Sequence[str],
    group_cols: Sequence[str] | None,
) -> np.ndarray:
    parts: list[np.ndarray] = [np.ones((len(frame), 1))]
    for column in exposures:
        values = pd.to_numeric(frame[column], errors="coerce")
        values = values.fillna(values.median())
        parts.append(values.to_numpy(dtype=float).reshape(-1, 1))
    if group_cols:
        for column in group_cols:
            dummies = pd.get_dummies(frame[column].astype("string"), drop_first=True, dtype=float)
            if not dummies.empty:
                parts.append(dummies.to_numpy(dtype=float))
    return np.hstack(parts)


def neutralize(
    df: pd.DataFrame,
    factor_col: str,
    exposures: Sequence[str],
    *,
    group_cols: Sequence[str] | None = None,
    date_col: str = "date",
    min_obs: int | None = None,
) -> pd.Series:
    """Return factor residuals after a per-date OLS projection on exposures.

    ``exposures`` must be numeric columns; ``group_cols`` are categorical and
    expanded to dummies. Rows with missing factor values are excluded from the
    regression and receive NaN.
    """

    if factor_col not in df.columns:
        raise KeyError(factor_col)
    missing = [column for column in exposures if column not in df.columns]
    if missing:
        raise KeyError(f"missing exposure columns: {missing}")

    result = pd.Series(np.nan, index=df.index, name=f"{factor_col}_neutral")
    for _, idx in df.groupby(date_col, sort=False, observed=True).groups.items():
        frame = df.loc[idx]
        y = pd.to_numeric(frame[factor_col], errors="coerce")
        valid = y.notna()
        frame = frame.loc[valid]
        y = y.loc[valid]
        if len(frame) < max(min_obs or (len(exposures) + 2), 3):
            continue
        X = _design_matrix(frame, exposures, group_cols)
        try:
            beta, *_ = np.linalg.lstsq(X, y.to_numpy(dtype=float), rcond=None)
        except np.linalg.LinAlgError:
            continue
        residuals = y.to_numpy(dtype=float) - X @ beta
        result.loc[y.index] = residuals
    return result
