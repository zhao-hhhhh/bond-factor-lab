from __future__ import annotations

import pandas as pd

from bondfactor.utils.dates import (
    asof_align,
    build_calendar,
    date_range,
    next_trading_day,
    previous_trading_day,
)


def test_date_range_mid_month() -> None:
    chunks = list(date_range("2025-11-20", "2025-11-26", freq="MS"))
    assert chunks == [(pd.Timestamp("2025-11-20"), pd.Timestamp("2025-11-26"))]


def test_date_range_multiple_months() -> None:
    chunks = list(date_range("2025-01-15", "2025-03-10", freq="MS"))
    assert chunks == [
        (pd.Timestamp("2025-01-15"), pd.Timestamp("2025-01-31")),
        (pd.Timestamp("2025-02-01"), pd.Timestamp("2025-02-28")),
        (pd.Timestamp("2025-03-01"), pd.Timestamp("2025-03-10")),
    ]


def test_build_calendar_union() -> None:
    a = pd.DataFrame({"date": pd.to_datetime(["2025-01-02", "2025-01-03"])})
    b = pd.DataFrame({"date": pd.to_datetime(["2025-01-03", "2025-01-06"])})
    calendar = build_calendar(a, b)
    assert calendar.tolist() == [
        pd.Timestamp("2025-01-02"),
        pd.Timestamp("2025-01-03"),
        pd.Timestamp("2025-01-06"),
    ]


def test_asof_align_basic() -> None:
    calendar = pd.DatetimeIndex(pd.to_datetime(["2025-01-02", "2025-01-06"]))
    frame = pd.DataFrame({"date": pd.to_datetime(["2025-01-01"]), "value": [1.0]})
    aligned = asof_align(frame, calendar)
    assert aligned["value"].tolist() == [1.0, 1.0]


def test_next_previous_trading_day() -> None:
    calendar = pd.DatetimeIndex(pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"]))
    assert next_trading_day(calendar, "2025-01-02") == pd.Timestamp("2025-01-03")
    assert next_trading_day(calendar, "2025-01-02", n=2) == pd.Timestamp("2025-01-06")
    assert previous_trading_day(calendar, "2025-01-06") == pd.Timestamp("2025-01-03")
