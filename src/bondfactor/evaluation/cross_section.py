"""Cross-sectional factor evaluation via ``ml4t-diagnostic``.

The evaluation target is a price index whose forward return is the return we
care about. For credit factors this should be an **excess-return index**
(return over a duration-matched government bond), not a raw price index; build
it with :func:`build_price_panel` and pass the resulting long frame.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

__all__ = ["build_price_panel", "evaluate_cross_section"]


def build_price_panel(
    returns: pd.DataFrame,
    *,
    date_col: str = "date",
    asset_col: str = "asset",
    price_col: str = "price",
    initial: float = 1.0,
) -> pd.DataFrame:
    """Convert a wide return matrix (date × asset) into a long price panel."""

    if returns.empty:
        return pd.DataFrame(columns=[date_col, asset_col, price_col])

    cumulative = (1.0 + returns.fillna(0.0)).cumprod() * initial
    stacked = cumulative.stack(future_stack=True).rename(price_col).reset_index()
    stacked.columns = [date_col, asset_col, price_col]
    return stacked[[date_col, asset_col, price_col]].reset_index(drop=True)


def evaluate_cross_section(
    factor: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    periods: tuple[int, ...] = (1, 5, 20, 60),
    quantiles: int = 5,
    min_assets: int = 10,
    direction: int = 1,
    factor_col: str = "factor",
    date_col: str = "date",
    asset_col: str = "asset",
    price_col: str = "price",
    **kwargs: Any,
) -> Any:
    """Run ``ml4t.diagnostic.analyze_signal`` on a long factor/price panel.

    ``direction=-1`` flips the factor so that "higher is better" is consistent
    across the library. Returns the upstream ``SignalResult`` object.
    """

    from ml4t.diagnostic import analyze_signal

    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")

    factor = factor.copy()
    if direction == -1:
        factor[factor_col] = -pd.to_numeric(factor[factor_col], errors="coerce")

    factor = factor.dropna(subset=[date_col, asset_col, factor_col])
    prices = prices.dropna(subset=[date_col, asset_col, price_col])
    if factor.empty or prices.empty:
        raise ValueError("factor and prices must both be non-empty")

    return analyze_signal(
        factor=factor[[date_col, asset_col, factor_col]],
        prices=prices[[date_col, asset_col, price_col]],
        periods=periods,
        quantiles=quantiles,
        min_assets=min_assets,
        factor_col=factor_col,
        date_col=date_col,
        asset_col=asset_col,
        price_col=price_col,
        **kwargs,
    )
