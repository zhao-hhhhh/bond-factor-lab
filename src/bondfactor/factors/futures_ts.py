"""Time-series factors computed purely from treasury-futures data.

These are *asset-level* signals: each product (``TS``/``TF``/``T``/``TL``) gets
its own value, unlike the macro factors which are broadcast market-wide.

Price factors use the roll-adjusted continuous series from
:func:`bondfactor.data.futures.build_continuous`, so momentum is not polluted by
contract switches. Carry factors use the raw near/far contract prices, because
the roll yield itself is the signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bondfactor.factors.panel import to_long
from bondfactor.factors.registry import register

__all__ = [
    "months_to_expiry",
    "near_far_roll_yield",
    "momentum_20",
    "momentum_60",
    "reversal_5",
    "trend_strength",
    "low_volatility",
    "roll_yield",
    "roll_yield_momentum",
    "open_interest_momentum",
    "volume_ratio",
    "amihud_illiquidity",
]

TRADING_DAYS = 252


def _to_long(wide: pd.DataFrame, factor_name: str) -> pd.DataFrame:
    return to_long(wide, factor_name, asset_type="futures")


def _continuous(ctx) -> pd.DataFrame:
    panel = ctx.continuous_panel("adj_price")
    if panel.empty:
        raise ValueError("futures_daily is not available in this context")
    return panel


def _returns(ctx) -> pd.DataFrame:
    return _continuous(ctx).pct_change(fill_method=None)


def _main_contract_frame(ctx, product: str) -> pd.DataFrame:
    daily = ctx.futures_daily
    if daily is None or daily.empty:
        raise ValueError("futures_daily is not available in this context")
    frame = daily[daily["product"].eq(product.upper())].copy()
    for column in ("open_interest", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    frame["_key"] = frame["open_interest"] * 1e9 + frame["volume"]
    picked = frame.loc[frame.groupby("date")["_key"].idxmax()]
    return picked.sort_values("date").set_index("date")


def months_to_expiry(contract: str) -> float:
    """Expiry month as a float year (e.g. ``"T2512"`` → ``2025.9167``)."""

    digits = "".join(character for character in str(contract) if character.isdigit())
    if len(digits) < 4:
        raise ValueError(f"cannot parse contract code {contract!r}")
    year = 2000 + int(digits[:2])
    month = int(digits[2:4])
    if not 1 <= month <= 12:
        raise ValueError(f"invalid month in contract code {contract!r}")
    return year + (month - 1) / 12.0


def near_far_roll_yield(wide: pd.DataFrame) -> pd.Series:
    """Annualized near-vs-far spread, in percent.

    ``(near − far) / far × 12 / months_between``. Positive values mean the
    nearby contract trades rich to the deferred one — a positive roll yield for
    a long holder.
    """

    if wide.empty:
        return pd.Series(dtype=float)

    expiry = {contract: months_to_expiry(contract) for contract in wide.columns}
    ordered = sorted(wide.columns, key=lambda contract: (expiry[contract], contract))
    values: dict[pd.Timestamp, float] = {}

    for date, row in wide.iterrows():
        valid = [contract for contract in ordered if pd.notna(row[contract]) and row[contract] > 0]
        if len(valid) < 2:
            continue
        near, far = valid[0], valid[1]
        gap_years = expiry[far] - expiry[near]
        if gap_years <= 0:
            continue
        values[date] = float((row[near] - row[far]) / row[far] * (1.0 / gap_years) * 100.0)

    return pd.Series(values, dtype="float64").sort_index()


# ---------------------------------------------------------------------------
# price / momentum
# ---------------------------------------------------------------------------


def momentum_20(ctx, **_: object) -> pd.DataFrame:
    """20-day price momentum on the roll-adjusted continuous contract."""

    return _to_long(_continuous(ctx).pct_change(20, fill_method=None), "fut_mom_20")


def momentum_60(ctx, **_: object) -> pd.DataFrame:
    """60-day price momentum."""

    return _to_long(_continuous(ctx).pct_change(60, fill_method=None), "fut_mom_60")


def reversal_5(ctx, **_: object) -> pd.DataFrame:
    """Negative 5-day return (short-term reversal, signed so positive = bullish)."""

    return _to_long(-_continuous(ctx).pct_change(5, fill_method=None), "fut_reversal_5")


def trend_strength(ctx, **_: object) -> pd.DataFrame:
    """60-day return divided by 20-day realized volatility (risk-adjusted trend)."""

    prices = _continuous(ctx)
    returns = prices.pct_change(fill_method=None)
    vol = returns.rolling(20, min_periods=15).std() * np.sqrt(60)
    return _to_long(prices.pct_change(60, fill_method=None) / vol.replace(0.0, np.nan), "fut_trend_strength")


def low_volatility(ctx, **_: object) -> pd.DataFrame:
    """Negated 20-day realized volatility (higher = calmer market)."""

    vol = _returns(ctx).rolling(20, min_periods=15).std() * np.sqrt(TRADING_DAYS)
    return _to_long(-vol, "fut_low_vol_20")


# ---------------------------------------------------------------------------
# term structure
# ---------------------------------------------------------------------------


def roll_yield(ctx, **_: object) -> pd.DataFrame:
    """Annualized near/far roll yield per product (percent)."""

    columns = {
        product: near_far_roll_yield(ctx.futures_wide(product, "close"))
        for product in ctx.products
    }
    return _to_long(pd.DataFrame(columns), "fut_roll_yield")


def roll_yield_momentum(ctx, **_: object) -> pd.DataFrame:
    """Five-day change in the roll yield."""

    columns = {
        product: near_far_roll_yield(ctx.futures_wide(product, "close"))
        for product in ctx.products
    }
    return _to_long(pd.DataFrame(columns).diff(5), "fut_roll_mom_5")


# ---------------------------------------------------------------------------
# positioning / liquidity
# ---------------------------------------------------------------------------


def open_interest_momentum(ctx, **_: object) -> pd.DataFrame:
    """20-day percent change in the dominant contract's open interest."""

    columns = {}
    for product in ctx.products:
        frame = _main_contract_frame(ctx, product)
        oi = frame["open_interest"].astype(float).replace(0.0, np.nan)
        columns[product] = oi.pct_change(20, fill_method=None)
    return _to_long(pd.DataFrame(columns), "fut_oi_momentum_20")


def volume_ratio(ctx, **_: object) -> pd.DataFrame:
    """5-day average volume over its 60-day average."""

    columns = {}
    for product in ctx.products:
        volume = _main_contract_frame(ctx, product)["volume"].astype(float)
        short = volume.rolling(5, min_periods=3).mean()
        long = volume.rolling(60, min_periods=30).mean()
        columns[product] = short / long.replace(0.0, np.nan)
    return _to_long(pd.DataFrame(columns), "fut_volume_ratio")


def amihud_illiquidity(ctx, **_: object) -> pd.DataFrame:
    """Negated 20-day mean of |return| / turnover (higher = more liquid)."""

    columns = {}
    for product in ctx.products:
        frame = _main_contract_frame(ctx, product)
        turnover = pd.to_numeric(frame["turnover"], errors="coerce")
        if turnover.notna().sum() < 10:
            # The Sina contract archive has no turnover; volume x price is a
            # usable substitute for an illiquidity proxy.
            turnover = frame["volume"].astype(float) * frame["close"].astype(float)
        turnover = turnover.replace(0.0, np.nan)
        returns = _returns(ctx)[product].reindex(frame.index)
        illiquidity = (returns.abs() / turnover).rolling(20, min_periods=10).mean()
        columns[product] = -illiquidity
    return _to_long(pd.DataFrame(columns), "fut_amihud_20")


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

register(
    name="fut_mom_20",
    category="futures_ts",
    description="国债期货连续合约 20 日价格动量",
    direction=1,
    priority="P0",
    required_fields=("futures_daily",),
)(momentum_20)

register(
    name="fut_mom_60",
    category="futures_ts",
    description="国债期货连续合约 60 日价格动量",
    direction=1,
    priority="P0",
    required_fields=("futures_daily",),
)(momentum_60)

register(
    name="fut_reversal_5",
    category="futures_ts",
    description="5 日反转（取负的 5 日收益）",
    direction=1,
    priority="P1",
    required_fields=("futures_daily",),
)(reversal_5)

register(
    name="fut_trend_strength",
    category="futures_ts",
    description="60 日收益 / 20 日波动率（风险调整趋势）",
    direction=1,
    priority="P1",
    required_fields=("futures_daily",),
)(trend_strength)

register(
    name="fut_low_vol_20",
    category="futures_ts",
    description="20 日已实现波动率取负（低波动偏好）",
    direction=1,
    priority="P1",
    required_fields=("futures_daily",),
)(low_volatility)

register(
    name="fut_roll_yield",
    category="futures_ts",
    description="近远月合约年化展期收益率（正 = 近月贴水/远月升水）",
    direction=1,
    priority="P0",
    required_fields=("futures_daily",),
)(roll_yield)

register(
    name="fut_roll_mom_5",
    category="futures_ts",
    description="展期收益率 5 日变化",
    direction=1,
    priority="P1",
    required_fields=("futures_daily",),
)(roll_yield_momentum)

register(
    name="fut_oi_momentum_20",
    category="futures_ts",
    description="主力合约持仓量 20 日变化率",
    direction=1,
    priority="P1",
    required_fields=("futures_daily",),
)(open_interest_momentum)

register(
    name="fut_volume_ratio",
    category="futures_ts",
    description="5 日均量 / 60 日均量（成交活跃度）",
    direction=1,
    priority="P2",
    required_fields=("futures_daily",),
)(volume_ratio)

register(
    name="fut_amihud_20",
    category="futures_ts",
    description="Amihud 非流动性取负（越高越流动）",
    direction=1,
    priority="P2",
    required_fields=("futures_daily",),
)(amihud_illiquidity)
