"""Trading calendar helpers.

For the first version we derive the calendar from observed data (futures,
cash bonds, curves) and offer an A-share calendar as a cross-check. Interbank
cash-bond holidays broadly follow the same public-holiday schedule, so using
the union of observed dates is conservative: a date with any market data is
treated as tradable.
"""

from __future__ import annotations

import pandas as pd

from bondfactor.utils.compat import resolve_attr
from bondfactor.utils.dates import build_calendar

__all__ = [
    "build_calendar",
    "ashare_trade_calendar",
    "is_trading_day",
    "trading_day_count",
]


def ashare_trade_calendar(
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DatetimeIndex:
    """A-share trading dates from akshare (used as a cross-check)."""

    import akshare as ak

    # akshare renamed tool_trade_date_hist_sina -> calendar_trade_date_hist_sina.
    fetch = resolve_attr(ak, "calendar_trade_date_hist_sina", "tool_trade_date_hist_sina")
    raw = fetch()
    dates = pd.to_datetime(raw["trade_date"]).dt.normalize()
    if start is not None:
        dates = dates[dates >= pd.Timestamp(start).normalize()]
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end).normalize()]
    return pd.DatetimeIndex(dates, name="date")


def is_trading_day(dates: pd.DatetimeIndex, date: str | pd.Timestamp) -> bool:
    return pd.Timestamp(date).normalize() in dates


def trading_day_count(dates: pd.DatetimeIndex, start: str | pd.Timestamp, end: str | pd.Timestamp) -> int:
    return int(((dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))).sum())
