"""Futures relative-value factors: calendar spreads and cross-product spreads.

Outright timing on four highly correlated products gives at most four bets. The
relative-value layer instead trades *spreads*:

- **Calendar**: long the near contract / short the far one. The annualized
  spread ``(far / near − 1) × 365 / days`` is an implied financing rate; when it
  exceeds the actual repo rate the spread is cheap (this is the futures-only
  analogue of the IRR-vs-funding signal used in sell-side calendar research).
- **Cross-product**: ``T/TF``, ``T/TL`` and the ``2·TF − T − TS`` butterfly,
  traded on mean reversion of the ratio.

Ratios are used instead of duration-adjusted spreads because CTD duration is not
available without cash-bond data; the z-score of the ratio is still a usable
relative-value proxy, but it is *not* a proper DV01-neutral spread.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bondfactor.factors.futures_ts import months_to_expiry
from bondfactor.factors.panel import to_long
from bondfactor.factors.registry import register

__all__ = [
    "calendar_pairs",
    "calendar_spread",
    "calendar_carry",
    "calendar_mean_reversion",
    "pair_mean_reversion",
    "spread_panel",
]

PAIRS = {
    "T-TF": ("T", "TF"),
    "T-TL": ("T", "TL"),
}
BUTTERFLY = ("TF", "T", "TS")


def _expiry(contract: str) -> float:
    try:
        return months_to_expiry(contract)
    except ValueError:
        return float("nan")


def calendar_pairs(ctx, product: str) -> pd.DataFrame:
    """Near/far contract prices chosen by open interest, ordered by expiry.

    Returns ``date, near_contract, far_contract, near_px, far_px, near_expiry,
    far_expiry``.
    """

    product = product.upper()
    daily = ctx.futures_daily
    if daily is None or daily.empty:
        raise ValueError("futures_daily is not available in this context")

    frame = daily[daily["product"].eq(product)][["date", "contract", "close", "open_interest"]].copy()
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame["open_interest"] = pd.to_numeric(frame["open_interest"], errors="coerce")
    frame = frame.dropna(subset=["close", "open_interest"])
    frame = frame[(frame["close"] > 0) & (frame["open_interest"] > 0)]
    frame["expiry"] = frame["contract"].map(_expiry)
    frame = frame.dropna(subset=["expiry"])

    # Two most liquid contracts per day, then order them by expiry.
    frame = frame.sort_values(["date", "open_interest"], ascending=[True, False])
    frame = frame.groupby("date", group_keys=False).head(2)
    frame = frame.sort_values(["date", "expiry"])
    frame["leg"] = frame.groupby("date").cumcount()
    frame = frame[frame.groupby("date")["leg"].transform("max").eq(1)]

    near = frame[frame["leg"].eq(0)].set_index("date")
    far = frame[frame["leg"].eq(1)].set_index("date")
    return pd.DataFrame(
        {
            "near_contract": near["contract"],
            "far_contract": far["contract"],
            "near_px": near["close"],
            "far_px": far["close"],
            "near_expiry": near["expiry"],
            "far_expiry": far["expiry"],
        }
    ).dropna()


def calendar_spread(ctx, **_: object) -> pd.DataFrame:
    """Calendar spread in percent: ``(near − far) / far``."""

    columns = {}
    for product in ctx.products:
        pairs = calendar_pairs(ctx, product)
        if pairs.empty:
            continue
        columns[product] = (pairs["near_px"] - pairs["far_px"]) / pairs["far_px"] * 100.0
    return to_long(pd.DataFrame(columns), "fut_calendar_spread", asset_type="futures_spread")


def _funding_rate(ctx) -> pd.Series:
    if ctx.funding is None or ctx.funding.empty:
        raise ValueError("funding data is required for the calendar carry factor")
    for column in ("gc007", "fr007"):
        if column in ctx.funding.columns:
            series = ctx.funding[["date", column]].dropna().set_index("date")[column]
            if len(series) > 20:
                return series.astype(float)
    raise KeyError("no usable funding column (gc007 / fr007)")


def calendar_carry(ctx, **_: object) -> pd.DataFrame:
    """Implied calendar financing rate minus the repo rate, in percentage points.

    Long the near contract / short the far one earns
    ``(far / near − 1) × 365 / days``; when that implied rate is above the actual
    repo rate the spread is cheap and the position should be put on.
    """

    funding = _funding_rate(ctx)
    columns = {}
    for product in ctx.products:
        pairs = calendar_pairs(ctx, product)
        if pairs.empty:
            continue
        days = (pairs["far_expiry"] - pairs["near_expiry"]) * 365.25
        implied = (pairs["far_px"] / pairs["near_px"] - 1.0) * 365.25 / days * 100.0
        repo = funding.reindex(pairs.index, method="ffill")
        columns[product] = implied - repo
    return to_long(pd.DataFrame(columns), "fut_calendar_carry", asset_type="futures_spread")


def _ratio_zscore(level: pd.Series, window: int = 60) -> pd.Series:
    log_level = np.log(level.astype(float).where(level > 0))
    mean = log_level.rolling(window, min_periods=window // 2).mean()
    std = log_level.rolling(window, min_periods=window // 2).std()
    return -((log_level - mean) / std.replace(0.0, np.nan))


def calendar_mean_reversion(ctx, **_: object) -> pd.DataFrame:
    """Negated 60-day z-score of the calendar spread (reversion signal)."""

    columns = {}
    for product in ctx.products:
        pairs = calendar_pairs(ctx, product)
        if pairs.empty:
            continue
        columns[product] = _ratio_zscore(pairs["far_px"] / pairs["near_px"])
    return to_long(pd.DataFrame(columns), "fut_calendar_mr", asset_type="futures_spread")


def pair_mean_reversion(ctx, **_: object) -> pd.DataFrame:
    """Negated 60-day z-score of cross-product price ratios and the 2s5s10s butterfly."""

    prices = ctx.continuous_panel("adj_price")
    if prices.empty:
        raise ValueError("futures_daily is not available in this context")

    columns: dict[str, pd.Series] = {}
    for name, (long_leg, short_leg) in PAIRS.items():
        if {long_leg, short_leg} <= set(prices.columns):
            columns[name] = _ratio_zscore(prices[long_leg] / prices[short_leg])
    butterfly_long, middle, short_leg = BUTTERFLY
    if {butterfly_long, middle, short_leg} <= set(prices.columns):
        level = prices[butterfly_long] ** 2 / (prices[middle] * prices[short_leg])
        columns["2TF-T-TS"] = _ratio_zscore(level)
    return to_long(pd.DataFrame(columns), "rv_pair_mr", asset_type="futures_spread")


def spread_panel(ctx, **_: object) -> pd.DataFrame:
    """Positive spread levels whose percentage change is the spread return.

    - calendar columns are ``far / near`` per product;
    - pair columns are ``P_long / P_short``;
    - the butterfly column is ``TF² / (T · TS)``.
    """

    columns: dict[str, pd.Series] = {}
    for product in ctx.products:
        pairs = calendar_pairs(ctx, product)
        if not pairs.empty:
            columns[product] = pairs["far_px"] / pairs["near_px"]

    prices = ctx.continuous_panel("adj_price")
    for name, (long_leg, short_leg) in PAIRS.items():
        if {long_leg, short_leg} <= set(prices.columns):
            columns[name] = prices[long_leg] / prices[short_leg]
    if set(BUTTERFLY) <= set(prices.columns):
        butterfly_long, middle, short_leg = BUTTERFLY
        columns["2TF-T-TS"] = prices[butterfly_long] ** 2 / (prices[middle] * prices[short_leg])
    return pd.DataFrame(columns).sort_index()


register(
    name="fut_calendar_spread",
    category="relative_value",
    description="近远月价差（(近−远)/远，%）",
    direction=0,
    priority="P1",
    required_fields=("futures_daily",),
)(calendar_spread)

register(
    name="fut_calendar_carry",
    category="relative_value",
    description="日历价差隐含融资利率减实际回购利率（正 = 做多近月/做空远月便宜）",
    direction=1,
    priority="P0",
    required_fields=("futures_daily", "funding_daily"),
)(calendar_carry)

register(
    name="fut_calendar_mr",
    category="relative_value",
    description="日历价差 60 日 z 值取负（均值回归）",
    direction=1,
    priority="P1",
    required_fields=("futures_daily",),
)(calendar_mean_reversion)

register(
    name="rv_pair_mr",
    category="relative_value",
    description="T-TF、T-TL、2TF-T-TS 比价 60 日 z 值取负（均值回归）",
    direction=1,
    priority="P1",
    required_fields=("futures_daily",),
)(pair_mean_reversion)
