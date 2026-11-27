"""Macro data with conservative release-date alignment.

Macro factors are P2 in the design. This module provides a minimal, explicit
adapter for PMI, CPI and M2 so that point-in-time alignment can be tested
without pretending we know the exact publication minute.

Schemas
-------
``indicator, period, release_date, value, forecast, previous, source``

- PMI: ``release_date`` is the date reported by akshare; ``period`` is that
  month (official PMI is usually released at month end).
- CPI: akshare reports the release date; ``period`` is the previous month.
- M2: only the reference month is available, so ``release_date`` is
  approximated as month-end + 15 calendar days.
"""

from __future__ import annotations

import pandas as pd

from bondfactor.data.cache import cached_frame
from bondfactor.utils.dates import to_date

__all__ = ["MACRO_COLUMNS", "fetch_pmi", "fetch_cpi", "fetch_money_supply"]

MACRO_COLUMNS = [
    "indicator",
    "period",
    "release_date",
    "value",
    "forecast",
    "previous",
    "source",
]


def _normalize_release_frame(raw: pd.DataFrame, indicator: str, *, lag_months: int) -> pd.DataFrame:
    df = raw.rename(
        columns={
            "商品": "indicator",
            "日期": "release_date",
            "今值": "value",
            "预测值": "forecast",
            "前值": "previous",
        }
    )
    df = df.copy()
    df["release_date"] = to_date(df["release_date"])
    df["period"] = (df["release_date"] - pd.offsets.MonthBegin(lag_months + 1)).dt.to_period("M")
    df["indicator"] = indicator
    for column in ("value", "forecast", "previous"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["source"] = "akshare"
    return df.dropna(subset=["release_date", "value"]).sort_values("release_date")


def fetch_pmi(*, force: bool = False) -> pd.DataFrame:
    """China official manufacturing PMI releases."""

    def loader() -> pd.DataFrame:
        import akshare as ak

        return _normalize_release_frame(ak.macro_china_pmi_yearly(), "PMI", lag_months=0)

    return cached_frame("macro_pmi", "all", loader, force=force)[MACRO_COLUMNS]


def fetch_cpi(*, force: bool = False) -> pd.DataFrame:
    """China CPI month-over-month releases (period = previous month)."""

    def loader() -> pd.DataFrame:
        import akshare as ak

        return _normalize_release_frame(ak.macro_china_cpi_monthly(), "CPI_MoM", lag_months=1)

    return cached_frame("macro_cpi", "all", loader, force=force)[MACRO_COLUMNS]


def fetch_money_supply(*, force: bool = False) -> pd.DataFrame:
    """China M2 year-over-year growth, aligned by approximate release date."""

    def loader() -> pd.DataFrame:
        import akshare as ak

        raw = ak.macro_china_money_supply()
        df = raw.rename(
            columns={
                "月份": "period_raw",
                "货币和准货币(M2)-同比增长": "value",
            }
        ).copy()
        period = (
            df["period_raw"]
            .astype(str)
            .str.replace("年", "-", regex=False)
            .str.replace("月份", "", regex=False)
            .str.replace("月", "", regex=False)
            .str.strip("-")
        )
        df["period"] = pd.to_datetime(period, format="%Y-%m", errors="coerce").dt.to_period("M")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["period", "value"]).sort_values("period").reset_index(drop=True)
        df["release_date"] = df["period"].dt.to_timestamp(how="end").dt.normalize() + pd.Timedelta(days=15)
        df["indicator"] = "M2_YoY"
        df["forecast"] = pd.NA
        df["previous"] = df["value"].shift(1)
        df["source"] = "akshare"
        return df[MACRO_COLUMNS]

    return cached_frame("macro_money_supply", "all", loader, force=force)
