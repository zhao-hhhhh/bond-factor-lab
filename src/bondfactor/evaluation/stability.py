"""Factor stability diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["subperiod_ic", "factor_correlation", "variance_inflation_factors"]


def subperiod_ic(ic_series: pd.Series, *, freq: str = "YE") -> pd.DataFrame:
    """Mean IC by calendar subperiod (default year)."""

    series = pd.to_numeric(ic_series, errors="coerce").dropna()
    if series.empty:
        return pd.DataFrame(columns=["period", "mean_ic", "n_obs"])
    grouped = series.groupby(series.index.to_period(freq))
    return pd.DataFrame(
        {
            "period": [str(period) for period in grouped.mean().index],
            "mean_ic": grouped.mean().to_numpy(),
            "n_obs": grouped.count().to_numpy(),
        }
    )


def factor_correlation(factors: pd.DataFrame, *, method: str = "spearman") -> pd.DataFrame:
    """Correlation matrix of factor columns (pairwise complete observations)."""

    return factors.corr(method=method)


def variance_inflation_factors(factors: pd.DataFrame) -> pd.Series:
    """Variance inflation factor for each factor column."""

    frame = factors.replace([np.inf, -np.inf], np.nan).dropna()
    output: dict[str, float] = {}
    for column in frame.columns:
        y = frame[column].to_numpy(dtype=float)
        others = frame.drop(columns=[column]).to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(others)), others])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ beta
        ss_res = float(residual @ residual)
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        output[column] = float("inf") if r2 >= 1.0 else 1.0 / (1.0 - r2)
    return pd.Series(output, name="vif")
