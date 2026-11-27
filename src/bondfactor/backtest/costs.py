"""Transaction-cost helpers."""

from __future__ import annotations

import pandas as pd

__all__ = ["transaction_cost", "net_of_cost"]


def transaction_cost(turnover: pd.Series, *, cost_bp: float = 10.0) -> pd.Series:
    """Cost in return space from turnover and a one-way cost in basis points."""

    return turnover.abs() * cost_bp / 10_000.0


def net_of_cost(gross_returns: pd.Series, turnover: pd.Series, *, cost_bp: float = 10.0) -> pd.Series:
    return gross_returns - transaction_cost(turnover, cost_bp=cost_bp)
