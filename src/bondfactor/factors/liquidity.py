"""Liquidity factors for cash bonds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bondfactor.factors.momentum import _pivot, _to_long
from bondfactor.factors.registry import register
from bondfactor.utils.types import Panel

__all__ = ["amihud_factor", "average_amount"]

FACTOR_COLUMNS = ["date", "asset", "asset_type", "factor", "value"]


def amihud_factor(
    cash_daily: Panel,
    *,
    window: int = 20,
    field: str = "dirty_price",
    scale: float = 1e8,
) -> pd.DataFrame:
    """Rolling Amihud illiquidity: ``mean(|r| / amount) × scale``.

    Higher values mean less liquid; the factor is usually used with direction
    ``-1`` (more liquid bonds are preferred). Zero-amount days are treated as
    missing rather than infinite.
    """

    prices = _pivot(cash_daily, field)
    amount = _pivot(cash_daily, "amount")
    returns = prices.pct_change()
    ratio = returns.abs() / amount.replace(0.0, np.nan)
    illiquidity = ratio.rolling(window, min_periods=max(5, window // 2)).mean() * scale
    return _to_long(illiquidity, f"amihud_{window}d")


def average_amount(cash_daily: Panel, *, window: int = 20) -> pd.DataFrame:
    """Rolling average traded amount (a simple liquidity proxy)."""

    amount = _pivot(cash_daily, "amount")
    average = amount.rolling(window, min_periods=max(5, window // 2)).mean()
    return _to_long(average, f"avg_amount_{window}d")


def _amihud_ctx(ctx, **params: object) -> pd.DataFrame:
    return amihud_factor(ctx.cash_daily, **params)


def _avg_amount_ctx(ctx, **params: object) -> pd.DataFrame:
    return average_amount(ctx.cash_daily, **params)


register(
    name="amihud_20d",
    category="liquidity",
    description="20 日 Amihud 非流动性",
    direction=-1,
    priority="P0",
    required_fields=("cash_bond_daily", "dirty_price", "amount"),
)(_amihud_ctx)

register(
    name="avg_amount_20d",
    category="liquidity",
    description="20 日平均成交额",
    direction=1,
    priority="P0",
    required_fields=("cash_bond_daily", "amount"),
)(_avg_amount_ctx)
