"""Trading-date helpers.

All dates are stored as timezone-naive ``datetime64[ns]`` representing the
Asia/Shanghai trading date. We deliberately avoid attaching a timezone so that
merges and comparisons across data sources remain simple.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
import pandas as pd


def to_date(series: pd.Series | Iterable) -> pd.Series:
    """Parse a date-like series to normalized, timezone-naive timestamps."""

    s = pd.to_datetime(series)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    return s.dt.normalize()


def date_range(start: str | pd.Timestamp, end: str | pd.Timestamp, freq: str = "MS") -> Iterator[tuple[pd.Timestamp, pd.Timestamp]]:
    """Yield inclusive ``(chunk_start, chunk_end)`` pairs.

    Useful for APIs that limit the query window (e.g. ChinaMoney repos).
    """

    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if start_ts > end_ts:
        raise ValueError("start must be <= end")
    if freq in {"YS", "Y"}:
        first_year = pd.Timestamp(year=start_ts.year, month=1, day=1)
        for period_start in pd.date_range(first_year, end_ts, freq="YS"):
            chunk_start = max(period_start, start_ts)
            chunk_end = min(period_start + pd.offsets.YearEnd(0), end_ts)
            if chunk_start <= chunk_end:
                yield chunk_start, chunk_end
        return
    if freq not in {"MS", "M"}:
        yield start_ts, end_ts
        return
    first_month = start_ts.to_period("M").to_timestamp()
    for period_start in pd.date_range(first_month, end_ts, freq=freq):
        chunk_start = max(period_start, start_ts)
        period_end = period_start + pd.offsets.MonthEnd(0)
        chunk_end = min(period_end, end_ts)
        if chunk_start <= chunk_end:
            yield chunk_start, chunk_end


def build_calendar(*frames: pd.DataFrame | None, date_col: str = "date") -> pd.DatetimeIndex:
    """Union the trading dates observed in one or more panels."""

    dates: set[pd.Timestamp] = set()
    for frame in frames:
        if frame is None or frame.empty:
            continue
        values = frame[date_col] if date_col in frame.columns else frame.index
        dates.update(pd.DatetimeIndex(pd.to_datetime(values)).normalize())
    return pd.DatetimeIndex(sorted(dates), name=date_col)


def asof_align(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    date_col: str = "date",
    max_lag_days: int | None = None,
) -> pd.DataFrame:
    """Align a lower-frequency frame to a daily calendar with a backward as-of join.

    ``max_lag_days`` limits how stale a value may be; older observations become NaN.
    """

    if frame.empty:
        return pd.DataFrame(index=calendar).rename_axis(date_col)

    left = pd.DataFrame({date_col: pd.DatetimeIndex(calendar)}).sort_values(date_col)
    right = frame.copy()
    right[date_col] = pd.to_datetime(right[date_col]).dt.normalize()
    right["_source_date"] = right[date_col]
    right = right.sort_values(date_col)

    merged = pd.merge_asof(left, right, on=date_col, direction="backward")
    if max_lag_days is not None:
        age = (merged[date_col] - merged["_source_date"]).dt.days
        data_cols = [c for c in right.columns if c not in (date_col, "_source_date")]
        merged.loc[age > max_lag_days, data_cols] = np.nan
    merged = merged.drop(columns=["_source_date"])
    return merged.set_index(date_col)


def next_trading_day(
    dates: pd.DatetimeIndex,
    date: str | pd.Timestamp,
    n: int = 1,
) -> pd.Timestamp:
    """Return the n-th trading day strictly after ``date``."""

    ts = pd.Timestamp(date).normalize()
    future = dates[dates > ts]
    if len(future) < n:
        raise IndexError("not enough future trading days")
    return future[n - 1]


def previous_trading_day(
    dates: pd.DatetimeIndex,
    date: str | pd.Timestamp,
    n: int = 1,
) -> pd.Timestamp:
    """Return the n-th trading day strictly before ``date``."""

    ts = pd.Timestamp(date).normalize()
    past = dates[dates < ts]
    if len(past) < n:
        raise IndexError("not enough past trading days")
    return past[-n]
