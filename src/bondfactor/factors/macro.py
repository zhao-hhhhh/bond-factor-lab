"""Macro (fundamental) factors for treasury-futures timing.

All inputs come from the point-in-time wide macro panel built by
:func:`bondfactor.data.macro.macro_wide`, so a value is only visible after its
publication date. Factors are broadcast to every futures product (``TS``/``TF``/
``T``/``TL``): macro signals are market-level, not bond-level.

Sign convention
---------------
``direction`` in the registry is the sign of the expected relationship between
the factor and *forward bond-futures returns*: ``-1`` means a higher factor
implies lower future returns (e.g. stronger growth → higher yields → lower bond
prices). Factor values themselves are left in their natural economic units.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bondfactor.factors.panel import to_long
from bondfactor.factors.registry import register

__all__ = [
    "pmi_level",
    "pmi_momentum",
    "inflation_surprise",
    "ppi_cpi_scissors",
    "m1_m2_gap",
    "credit_impulse",
    "growth_composite",
    "real_yield_10y",
    "real_policy_rate",
    "funding_stress",
    "credit_state",
    "cpi_state",
    "funding_state",
    "three_pillar",
]

#: Trading days in three months, used for daily forward-filled macro series.
QUARTER_DAYS = 63


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _broadcast(series: pd.Series, ctx, factor_name: str) -> pd.DataFrame:
    """Copy one market-level series to every futures product."""

    series = series.dropna()
    if series.empty:
        return pd.DataFrame(columns=["date", "asset", "asset_type", "factor", "value"])
    wide = pd.DataFrame({product: series for product in ctx.products}, index=series.index)
    return to_long(wide, factor_name, asset_type="futures")


def _month_end(series: pd.Series) -> pd.Series:
    """Sample a daily PIT series at calendar month ends (last visible value)."""

    return series.resample("ME").agg(lambda values: values.iloc[-1] if len(values) else np.nan)


def _as_daily(monthly: pd.Series, ctx, indicator: str) -> pd.Series:
    """Project a monthly factor back onto trading days without look-ahead.

    The forward fill is masked by the availability of the underlying monthly
    indicator, so a stale series stops contributing instead of silently
    carrying an old value forever.
    """

    daily = monthly.reindex(ctx.macro.index, method="ffill")
    return daily.where(ctx.macro_series(indicator).notna())


def _rolling_z(series: pd.Series, *, window: int = 36, min_periods: int = 18) -> pd.Series:
    mean = series.rolling(window, min_periods=min_periods).mean()
    std = series.rolling(window, min_periods=min_periods).std()
    return (series - mean) / std.replace(0.0, np.nan)


def _credit_impulse_monthly(ctx) -> pd.Series:
    """3-month social-financing flow relative to its trailing 12-month total."""

    flow = _month_end(ctx.macro_series("tsf_increment"))
    short = flow.rolling(3, min_periods=3).sum()
    long = flow.rolling(12, min_periods=12).sum()
    ratio = short / long.replace(0.0, np.nan)
    return ratio - ratio.shift(3)


def _funding_series(ctx, column: str) -> pd.Series:
    if ctx.funding is None or ctx.funding.empty:
        raise ValueError("funding data is not available in this context")
    if column not in ctx.funding.columns:
        raise KeyError(f"funding column {column!r} missing; have {list(ctx.funding.columns)}")
    frame = ctx.funding[["date", column]].dropna().sort_values("date")
    return frame.set_index("date")[column].astype(float)


def _preferred_funding(ctx, columns: tuple[str, ...], *, min_obs: int = 20) -> pd.Series:
    """First funding column with a usable history.

    FR fixings only start in late 2023 upstream, so long samples fall back to
    the exchange repo rate (GC007).
    """

    for column in columns:
        try:
            series = _funding_series(ctx, column)
        except (KeyError, ValueError):
            continue
        if series.notna().sum() >= min_obs:
            return series
    raise ValueError(f"none of {columns} has usable funding history")


# ---------------------------------------------------------------------------
# growth
# ---------------------------------------------------------------------------


def pmi_level(ctx, **_: object) -> pd.DataFrame:
    """Manufacturing PMI centred on the 50 boom/bust line."""

    series = ctx.macro_series("pmi_mfg") - 50.0
    return _broadcast(series, ctx, "macro_pmi_level")


def pmi_momentum(ctx, **_: object) -> pd.DataFrame:
    """Three-month change in manufacturing PMI."""

    series = ctx.macro_series("pmi_mfg")
    return _broadcast(series.diff(QUARTER_DAYS), ctx, "macro_pmi_momentum")


def credit_impulse(ctx, **_: object) -> pd.DataFrame:
    """Change in the 3m/12m social-financing flow ratio (credit impulse)."""

    monthly = _credit_impulse_monthly(ctx)
    return _broadcast(_as_daily(monthly, ctx, "tsf_increment"), ctx, "macro_credit_impulse")


def growth_composite(ctx, **_: object) -> pd.DataFrame:
    """Average z-score of PMI, industrial output and the credit impulse."""

    pmi = _month_end(ctx.macro_series("pmi_mfg"))
    industrial = _month_end(ctx.macro_series("iva_yoy"))
    credit = _credit_impulse_monthly(ctx)

    composite = (
        _rolling_z(pmi) + _rolling_z(industrial) + _rolling_z(credit)
    ) / 3.0
    return _broadcast(_as_daily(composite, ctx, "pmi_mfg"), ctx, "macro_growth_composite")


# ---------------------------------------------------------------------------
# inflation
# ---------------------------------------------------------------------------


def inflation_surprise(ctx, **_: object) -> pd.DataFrame:
    """CPI YoY z-scored against its own trailing three years."""

    monthly = _rolling_z(_month_end(ctx.macro_series("cpi_yoy")))
    return _broadcast(_as_daily(monthly, ctx, "cpi_yoy"), ctx, "macro_inflation_surprise")


def ppi_cpi_scissors(ctx, **_: object) -> pd.DataFrame:
    """PPI YoY minus CPI YoY (industrial reflation pressure)."""

    series = ctx.macro_series("ppi_yoy") - ctx.macro_series("cpi_yoy")
    return _broadcast(series, ctx, "macro_ppi_cpi_scissors")


# ---------------------------------------------------------------------------
# liquidity / policy
# ---------------------------------------------------------------------------


def m1_m2_gap(ctx, **_: object) -> pd.DataFrame:
    """M1 YoY minus M2 YoY (corporate liquidity preference)."""

    series = ctx.macro_series("m1_yoy") - ctx.macro_series("m2_yoy")
    return _broadcast(series, ctx, "macro_m1_m2_gap")


def real_yield_10y(ctx, **_: object) -> pd.DataFrame:
    """10Y CGB yield minus CPI YoY (valuation anchor for duration)."""

    wide = ctx.curve_wide(ctx.params.get("curve_name", "国债"))
    if 10.0 not in wide.columns:
        raise KeyError("10Y tenor missing from the ChinaBond curve")
    cpi = ctx.macro_series("cpi_yoy")
    # No forward fill beyond a few days: a stale curve quote must never be
    # carried across months and masquerade as an observed yield.
    nominal = wide[10.0].reindex(cpi.index).ffill(limit=3)
    series = nominal - cpi
    return _broadcast(series, ctx, "macro_real_yield_10y")


def real_policy_rate(ctx, **_: object) -> pd.DataFrame:
    """Seven-day funding rate minus CPI YoY (ex-post real policy rate).

    Uses GC007 (exchange repo) by default because it has the full history;
    set ``ctx.params["funding_rate"] = "fr007"`` for the interbank fixing.
    DR007 is not available from the free endpoints this project relies on.
    """

    preferred = str(ctx.params.get("funding_rate", "gc007"))
    rate = _preferred_funding(ctx, (preferred, "gc007", "fr007"))
    cpi = ctx.macro_series("cpi_yoy")
    series = rate.reindex(cpi.index).ffill(limit=3) - cpi
    return _broadcast(series, ctx, "macro_real_policy_rate")


def funding_stress(ctx, **_: object) -> pd.DataFrame:
    """Shibor 3M minus overnight Shibor: money-market term premium."""

    long = _funding_series(ctx, "shibor_3m")
    short = _funding_series(ctx, "shibor_on")
    series = (long - short).dropna()
    return _broadcast(series, ctx, "macro_funding_stress")



# ---------------------------------------------------------------------------
# state scores (industry "three pillars": credit / inflation / funding)
# ---------------------------------------------------------------------------


def _stock_yoy(flow: pd.Series, *, window: int = 12) -> pd.Series:
    """Year-over-year growth of a trailing 12-month flow (stock proxy)."""

    rolling = flow.rolling(window, min_periods=window).sum()
    return rolling.pct_change(window, fill_method=None) * 100.0


def _z(series: pd.Series, *, window: int = 36, min_periods: int = 18) -> pd.Series:
    return _rolling_z(series, window=window, min_periods=min_periods).clip(-3.0, 3.0)


def credit_state(ctx, **_: object) -> pd.DataFrame:
    """Credit-expansion state, signed so positive = bullish bonds.

    Mirrors the sell-side "credit sets the direction" pillar: social-financing
    stock growth, M1 growth and medium/long-term loan growth, each z-scored over
    three years and sign-flipped (credit contraction is bullish duration).
    """

    tsf = _z(_stock_yoy(_month_end(ctx.macro_series("tsf_increment"))))
    m1 = _z(_month_end(ctx.macro_series("m1_yoy")))
    loans = _z(_stock_yoy(_month_end(ctx.macro_series("tsf_rmb_loan"))))

    score = -(tsf + m1 + loans) / 3.0
    availability = ctx.macro_series("m1_yoy").notna()
    daily = score.reindex(ctx.macro.index, method="ffill").where(availability)
    return _broadcast(daily, ctx, "macro_credit_state")


def cpi_state(ctx, **_: object) -> pd.DataFrame:
    """Inflation state, signed so positive = low inflation = bullish bonds."""

    score = -_z(_month_end(ctx.macro_series("cpi_yoy")))
    daily = _as_daily(score, ctx, "cpi_yoy")
    return _broadcast(daily, ctx, "macro_cpi_state")


def funding_state(ctx, **_: object) -> pd.DataFrame:
    """Funding state, signed so positive = loose funding = bullish bonds."""

    rate = _preferred_funding(ctx, ("gc007", "fr007"))
    score = -_rolling_z(rate, window=252, min_periods=126).clip(-3.0, 3.0)
    return _broadcast(score, ctx, "macro_funding_state")


def three_pillar(ctx, **_: object) -> pd.DataFrame:
    """Credit / inflation / funding composite (50 / 25 / 25).

    Follows the weighting used by sell-side China treasury-futures research:
    credit sets the direction, inflation sets the room, funding sets the pace.
    Positive = bullish bonds.
    """

    def score_of(function) -> pd.Series:
        frame = function(ctx)
        return frame[frame["asset"].eq(ctx.products[0])].set_index("date")["value"]

    composite = (
        0.50 * score_of(credit_state)
        + 0.25 * score_of(cpi_state)
        + 0.25 * score_of(funding_state)
    )
    return _broadcast(composite.dropna(), ctx, "macro_three_pillar")


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

register(
    name="macro_pmi_level",
    category="macro",
    description="制造业 PMI 减去 50（景气水平）",
    direction=-1,
    priority="P0",
    required_fields=("macro.pmi_mfg",),
)(pmi_level)

register(
    name="macro_pmi_momentum",
    category="macro",
    description="制造业 PMI 三个月变化",
    direction=-1,
    priority="P0",
    required_fields=("macro.pmi_mfg",),
)(pmi_momentum)

register(
    name="macro_credit_impulse",
    category="macro",
    description="社融 3M/12M 流量比的三个月变化（信用脉冲）",
    direction=-1,
    priority="P0",
    required_fields=("macro.tsf_increment",),
)(credit_impulse)

register(
    name="macro_growth_composite",
    category="macro",
    description="PMI、工业增加值、信用脉冲的三年滚动 z 值均值",
    direction=-1,
    priority="P1",
    required_fields=("macro.pmi_mfg", "macro.iva_yoy", "macro.tsf_increment"),
)(growth_composite)

register(
    name="macro_inflation_surprise",
    category="macro",
    description="CPI 同比相对自身三年均值的 z 值（通胀意外代理）",
    direction=-1,
    priority="P0",
    required_fields=("macro.cpi_yoy",),
)(inflation_surprise)

register(
    name="macro_ppi_cpi_scissors",
    category="macro",
    description="PPI 同比减 CPI 同比（工业再通胀压力）",
    direction=-1,
    priority="P1",
    required_fields=("macro.ppi_yoy", "macro.cpi_yoy"),
)(ppi_cpi_scissors)

register(
    name="macro_m1_m2_gap",
    category="macro",
    description="M1 同比减 M2 同比（企业流动性偏好）",
    direction=-1,
    priority="P1",
    required_fields=("macro.m1_yoy", "macro.m2_yoy"),
)(m1_m2_gap)

register(
    name="macro_real_yield_10y",
    category="macro",
    description="10Y 国债收益率减 CPI 同比（实际利率估值锚）",
    direction=1,
    priority="P0",
    required_fields=("curves_daily", "macro.cpi_yoy"),
)(real_yield_10y)

register(
    name="macro_real_policy_rate",
    category="macro",
    description="7 天资金利率（FR007，缺失时用 GC007）减 CPI 同比（事后实际政策利率）",
    direction=-1,
    priority="P1",
    required_fields=("funding_daily", "macro.cpi_yoy"),
)(real_policy_rate)

register(
    name="macro_credit_state",
    category="macro",
    description="信用扩张状态分（社融存量同比、M1、中长贷 z 值取负，越高越利多债券）",
    direction=1,
    priority="P0",
    required_fields=("macro.tsf_increment", "macro.m1_yoy", "macro.tsf_rmb_loan"),
)(credit_state)

register(
    name="macro_cpi_state",
    category="macro",
    description="通胀状态分（CPI 同比三年滚动 z 值取负，越高越利多债券）",
    direction=1,
    priority="P0",
    required_fields=("macro.cpi_yoy",),
)(cpi_state)

register(
    name="macro_funding_state",
    category="macro",
    description="资金面状态分（7 天资金利率一年滚动 z 值取负，越高越宽松）",
    direction=1,
    priority="P0",
    required_fields=("funding_daily",),
)(funding_state)

register(
    name="macro_three_pillar",
    category="macro",
    description="信用/通胀/资金三支柱合成（50/25/25），正值看多债券",
    direction=1,
    priority="P0",
    required_fields=("macro.tsf_increment", "macro.m1_yoy", "macro.cpi_yoy", "funding_daily"),
)(three_pillar)

register(
    name="macro_funding_stress",
    category="macro",
    description="Shibor 3M 减隔夜 Shibor（货币市场期限溢价，资金面压力代理）",
    direction=-1,
    priority="P1",
    required_fields=("funding_daily",),
)(funding_stress)
