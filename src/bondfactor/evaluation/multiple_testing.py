"""Multiple-testing corrections.

Wraps ``ml4t-diagnostic`` for the Deflated Sharpe Ratio and adds a small
Benjamini-Hochberg FDR helper. Always keep the full list of trials; correcting
only the surviving trials defeats the purpose.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

__all__ = ["deflated_sharpe", "benjamini_hochberg", "benjamini_hochberg_qvalues"]


def deflated_sharpe(returns: np.ndarray | pd.DataFrame, **kwargs: Any) -> Any:
    """Deflated Sharpe Ratio via ``ml4t.diagnostic.evaluation.stats``."""

    from ml4t.diagnostic.evaluation.stats import deflated_sharpe_ratio

    values = np.asarray(returns, dtype=float)
    return deflated_sharpe_ratio(values, **kwargs)


def benjamini_hochberg(p_values: pd.Series, *, alpha: float = 0.05) -> pd.DataFrame:
    """Benjamini-Hochberg FDR control; returns sorted p-values and rejection flags."""

    values = pd.to_numeric(p_values, errors="coerce").dropna().sort_values()
    m = len(values)
    if m == 0:
        return pd.DataFrame(columns=["p_value", "threshold", "reject"])
    thresholds = alpha * np.arange(1, m + 1) / m
    passed = values.to_numpy() <= thresholds
    cutoff = int(np.max(np.where(passed)[0]) + 1) if passed.any() else 0
    return pd.DataFrame(
        {
            "p_value": values.to_numpy(),
            "threshold": thresholds,
            "reject": np.arange(1, m + 1) <= cutoff,
        },
        index=values.index,
    )


def benjamini_hochberg_qvalues(p_values: pd.Series, *, alpha: float = 0.05) -> pd.Series:
    """BH adjusted p-values (q-values), aligned to the input index.

    ``q_i = min_{j >= i} (p_j · m / j)`` on the sorted p-values. Reject when
    ``q <= alpha``; this is equivalent to :func:`benjamini_hochberg` but keeps
    the caller's row alignment.
    """

    values = pd.to_numeric(p_values, errors="coerce")
    valid = values.dropna().sort_values()
    m = len(valid)
    if m == 0:
        return pd.Series(dtype="float64", index=p_values.index)
    ranks = np.arange(1, m + 1)
    adjusted = valid.to_numpy() * m / ranks
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    return pd.Series(np.clip(adjusted, 0.0, 1.0), index=valid.index).reindex(p_values.index)
