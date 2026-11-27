"""Momentum and reversal factors for cash bonds."""

from __future__ import annotations

import pandas as pd

from bondfactor.factors.registry import register
from bondfactor.utils.types import Panel

__all__ = ["yield_momentum", "price_momentum", "short_term_reversal"]

FACTOR_COLUMNS = ["date", "asset", "asset_type", "factor", "value"]


def _pivot(panel: Panel, field: str) -> pd.DataFrame:
    if field not in panel.columns:
        raise KeyError(field)
    return panel.pivot_table(
        index="date",
        columns="bond_code",
        values=field,
        aggfunc="last",
    ).sort_index()


def _to_long(wide: pd.DataFrame, factor_name: str, *, asset_type: str = "bond") -> pd.DataFrame:
    if wide.empty:
        return pd.DataFrame(columns=FACTOR_COLUMNS)
    stacked = wide.stack(future_stack=True).rename("value").reset_index()
    stacked.columns = ["date", "asset", "value"]
    stacked["asset_type"] = asset_type
    stacked["factor"] = factor_name
    return stacked[FACTOR_COLUMNS].dropna(subset=["value"]).reset_index(drop=True)


def yield_momentum(
    cash_daily: Panel,
    *,
    window: int = 20,
    factor_name: str | None = None,
) -> pd.DataFrame:
    """``−Δy`` over ``window`` days, in basis points.

    Higher values mean yields fell, which is bullish for bond returns.
    """

    ytm = _pivot(cash_daily, "ytm")
    momentum = -ytm.diff(window) * 100.0
    return _to_long(momentum, factor_name or f"yield_mom_{window}d")


def price_momentum(
    cash_daily: Panel,
    *,
    window: int = 20,
    field: str = "dirty_price",
) -> pd.DataFrame:
    """Trailing total-price return over ``window`` days."""

    prices = _pivot(cash_daily, field)
    momentum = prices.pct_change(window)
    return _to_long(momentum, f"price_mom_{window}d")


def short_term_reversal(
    cash_daily: Panel,
    *,
    window: int = 5,
    field: str = "dirty_price",
) -> pd.DataFrame:
    """Negative short-horizon return (reversal)."""

    prices = _pivot(cash_daily, field)
    reversal = -prices.pct_change(window)
    return _to_long(reversal, f"reversal_{window}d")


def _yield_momentum_ctx(ctx, **params: object) -> pd.DataFrame:
    return yield_momentum(ctx.cash_daily, **params)


def _price_momentum_ctx(ctx, **params: object) -> pd.DataFrame:
    return price_momentum(ctx.cash_daily, **params)


def _reversal_ctx(ctx, **params: object) -> pd.DataFrame:
    return short_term_reversal(ctx.cash_daily, **params)


register(
    name="yield_mom_20d",
    category="momentum",
    description="现券收益率 20 日动量（bp，取负号）",
    direction=1,
    priority="P0",
    required_fields=("cash_bond_daily", "ytm"),
)(_yield_momentum_ctx)

register(
    name="price_mom_20d",
    category="momentum",
    description="现券全价 20 日动量",
    direction=1,
    priority="P1",
    required_fields=("cash_bond_daily", "dirty_price"),
)(_price_momentum_ctx)

register(
    name="reversal_5d",
    category="momentum",
    description="现券 5 日短期反转",
    direction=-1,
    priority="P1",
    required_fields=("cash_bond_daily", "dirty_price"),
)(_reversal_ctx)
