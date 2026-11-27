from __future__ import annotations

import pandas as pd

from bondfactor.data.macro import (
    MACRO_COLUMNS,
    RELEASE_LAG_DAYS,
    _period_from_cn_month,
    _period_from_cn_quarter,
    _release_dates,
    macro_release_calendar,
)


def test_parse_chinese_month_formats() -> None:
    series = pd.Series(["2026年10月份", "201501", "2026.3", "2026-12"])
    periods = _period_from_cn_month(series)
    assert [str(value) for value in periods] == ["2026-10", "2015-01", "2026-03", "2026-12"]


def test_parse_chinese_quarter_formats() -> None:
    series = pd.Series(["2026年第1-3季度", "2026年第1季度", "2025年第1-4季度", "not a quarter"])
    periods = _period_from_cn_quarter(series)
    assert [str(value) for value in periods[:3]] == ["2026Q3", "2026Q1", "2025Q4"]
    assert pd.isna(periods.iloc[3])


def test_release_dates_use_period_end_plus_lag() -> None:
    periods = _period_from_cn_month(pd.Series(["2026年02月份"]))
    released = _release_dates(periods, RELEASE_LAG_DAYS["cpi_yoy"])
    expected = pd.Timestamp("2026-02-28") + pd.Timedelta(days=9)
    assert released.iloc[0] == expected


def test_release_calendar_schema() -> None:
    panel = pd.DataFrame(
        {
            "indicator": ["pmi_mfg"],
            "period": ["2026-10"],
            "release_date": pd.to_datetime(["2026-10-31"]),
            "value": [49.3],
            "unit": ["index"],
            "source": ["test"],
        }
    )
    assert list(panel.columns) == MACRO_COLUMNS
    calendar = macro_release_calendar(panel)
    assert list(calendar.columns) == ["release_date", "indicator", "period", "value"]
