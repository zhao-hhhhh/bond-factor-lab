"""China macro ("fundamental") data with point-in-time release alignment.

The macro layer is intentionally conservative: every indicator carries both the
reference ``period`` and a ``release_date``. Factors may only see a value once
``release_date <= as-of date``. Publication-day precision is approximate (we
use the last day of the reference period plus a per-indicator lag), which is
the right side to err on for backtests.

Vintage caveat
--------------
akshare serves the *latest* vintage of each series: values revised after the
original release replace the original print. True vintage data is not freely
available, so any "macro surprise" factor built here is a revision-aware
approximation, not a true real-time surprise. This is stated in the notebook
and in ``docs/DESIGN.md``.

Panel schema
------------
``indicator, period, release_date, value, unit, source``

- ``indicator``: stable identifier, e.g. ``pmi_mfg``, ``cpi_yoy``.
- ``period``: reference period as a string, ``"YYYY-MM"`` for monthly data and
  ``"YYYY-Qn"`` for quarterly data.
- ``release_date``: first date the value is assumed to be public.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from bondfactor.data.cache import cached_frame
from bondfactor.utils.dates import to_date

__all__ = [
    "MACRO_COLUMNS",
    "RELEASE_LAG_DAYS",
    "INDICATORS",
    "fetch_pmi",
    "fetch_cpi",
    "fetch_ppi",
    "fetch_money_supply",
    "fetch_social_financing",
    "fetch_industrial_output",
    "fetch_gdp",
    "fetch_macro_panel",
    "macro_wide",
    "macro_release_calendar",
]

MACRO_COLUMNS = ["indicator", "period", "release_date", "value", "unit", "source"]

#: Conservative publication lag in calendar days after the reference period end.
RELEASE_LAG_DAYS: dict[str, int] = {
    "pmi_mfg": 0,  # NBS releases manufacturing PMI on the last day of the month
    "pmi_nonmfg": 0,
    "cpi_yoy": 9,
    "ppi_yoy": 9,
    "m2_yoy": 15,
    "m1_yoy": 15,
    "tsf_increment": 15,
    "tsf_rmb_loan": 15,
    "iva_yoy": 16,
    "gdp_yoy": 18,
}

INDICATORS: dict[str, str] = {
    "pmi_mfg": "制造业 PMI（% ，50 为荣枯线）",
    "pmi_nonmfg": "非制造业 PMI（%）",
    "cpi_yoy": "CPI 当月同比（%）",
    "ppi_yoy": "PPI 当月同比（%）",
    "m2_yoy": "M2 同比（%）",
    "m1_yoy": "M1 同比（%）",
    "tsf_increment": "社会融资规模增量（亿元）",
    "tsf_rmb_loan": "社融口径人民币贷款增量（亿元）",
    "iva_yoy": "规模以上工业增加值当月同比（%）",
    "gdp_yoy": "GDP 当季同比（%）",
}


def _period_from_cn_month(series: pd.Series) -> pd.Series:
    """Parse ``"2026年10月份"`` / ``"202610"`` / ``"2026.10"`` into month periods."""

    text = (
        series.astype(str)
        .str.replace("年", "-", regex=False)
        .str.replace("月份", "", regex=False)
        .str.replace("月", "", regex=False)
        .str.replace(".", "-", regex=False)
        .str.strip("-")
    )
    two_part = text.str.match(r"^\d{4}-\d{1,2}$")
    compact = text.str.match(r"^\d{6}$")
    parsed = pd.to_datetime(text.where(two_part), format="%Y-%m", errors="coerce")
    parsed = parsed.where(~compact, pd.to_datetime(text.where(compact), format="%Y%m", errors="coerce"))
    return parsed.dt.to_period("M")


def _period_from_cn_quarter(series: pd.Series) -> pd.Series:
    """Parse ``"2026年第1-3季度"`` / ``"2026年第1季度"`` into quarter periods."""

    text = series.astype(str)
    year = text.str.extract(r"(\d{4})")[0]
    last = text.str.extract(r"(?:第)?(?:1-)?(\d)季度")[0]

    def to_period(label: str | float) -> pd.Period:
        try:
            return pd.Period(str(label), freq="Q")
        except ValueError:
            return pd.NaT

    return year.str.cat(last, sep="Q").map(to_period)


def _release_dates(periods: pd.Series, lag_days: int) -> pd.Series:
    """Period end + lag days, normalized. Works for monthly and quarterly periods."""

    ends = periods.dt.to_timestamp(how="end").dt.normalize()
    return ends + pd.Timedelta(days=lag_days)


def _long_frame(
    *,
    indicator: str,
    periods: pd.Series,
    values: pd.Series,
    lag_days: int,
    unit: str,
    source: str = "akshare",
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "indicator": indicator,
            "period": periods.astype(str),
            "release_date": _release_dates(periods, lag_days),
            "value": pd.to_numeric(values, errors="coerce"),
            "unit": unit,
            "source": source,
        }
    )
    frame = frame.dropna(subset=["value", "release_date"])
    return frame.sort_values("release_date").reset_index(drop=True)[MACRO_COLUMNS]


def _fetch_cached(namespace: str, loader, *, force: bool) -> pd.DataFrame:
    return cached_frame(f"macro_{namespace}", "all", loader, force=force, ttl_days=7)


def fetch_pmi(*, force: bool = False) -> pd.DataFrame:
    """Manufacturing and non-manufacturing PMI (monthly, released month-end)."""

    def loader() -> pd.DataFrame:
        import akshare as ak

        raw = ak.macro_china_pmi()
        periods = _period_from_cn_month(raw["月份"])
        return pd.concat(
            [
                _long_frame(
                    indicator="pmi_mfg",
                    periods=periods,
                    values=raw["制造业-指数"],
                    lag_days=RELEASE_LAG_DAYS["pmi_mfg"],
                    unit="index",
                ),
                _long_frame(
                    indicator="pmi_nonmfg",
                    periods=periods,
                    values=raw["非制造业-指数"],
                    lag_days=RELEASE_LAG_DAYS["pmi_nonmfg"],
                    unit="index",
                ),
            ],
            ignore_index=True,
        )

    return _fetch_cached("pmi", loader, force=force)


def fetch_cpi(*, force: bool = False) -> pd.DataFrame:
    """CPI year-over-year, released around the 9th of the following month."""

    def loader() -> pd.DataFrame:
        import akshare as ak

        raw = ak.macro_china_cpi()
        return _long_frame(
            indicator="cpi_yoy",
            periods=_period_from_cn_month(raw["月份"]),
            values=raw["全国-同比增长"],
            lag_days=RELEASE_LAG_DAYS["cpi_yoy"],
            unit="%",
        )

    return _fetch_cached("cpi", loader, force=force)


def fetch_ppi(*, force: bool = False) -> pd.DataFrame:
    """PPI year-over-year."""

    def loader() -> pd.DataFrame:
        import akshare as ak

        raw = ak.macro_china_ppi()
        return _long_frame(
            indicator="ppi_yoy",
            periods=_period_from_cn_month(raw["月份"]),
            values=raw["当月同比增长"],
            lag_days=RELEASE_LAG_DAYS["ppi_yoy"],
            unit="%",
        )

    return _fetch_cached("ppi", loader, force=force)


def fetch_money_supply(*, force: bool = False) -> pd.DataFrame:
    """M1 and M2 year-over-year growth (PBoC, released mid-month)."""

    def loader() -> pd.DataFrame:
        import akshare as ak

        raw = ak.macro_china_money_supply_sina()
        raw = raw.rename(columns={"货币和准货币（广义货币M2）同比增长": "m2_yoy", "货币(狭义货币M1)同比增长": "m1_yoy"})
        periods = _period_from_cn_month(raw["统计时间"])
        frames = []
        for column, indicator in (("m2_yoy", "m2_yoy"), ("m1_yoy", "m1_yoy")):
            frames.append(
                _long_frame(
                    indicator=indicator,
                    periods=periods,
                    values=raw[column],
                    lag_days=RELEASE_LAG_DAYS[indicator],
                    unit="%",
                )
            )
        return pd.concat(frames, ignore_index=True)

    return _fetch_cached("money_supply", loader, force=force)


def fetch_social_financing(*, force: bool = False) -> pd.DataFrame:
    """Total social financing increments (monthly flow, CNY 100mn)."""

    def loader() -> pd.DataFrame:
        import akshare as ak

        raw = ak.macro_china_social_financing()
        periods = _period_from_cn_month(raw["月份"])
        frames = [
            _long_frame(
                indicator="tsf_increment",
                periods=periods,
                values=raw["社会融资规模增量"],
                lag_days=RELEASE_LAG_DAYS["tsf_increment"],
                unit="亿元",
            ),
            _long_frame(
                indicator="tsf_rmb_loan",
                periods=periods,
                values=raw["其中-人民币贷款"],
                lag_days=RELEASE_LAG_DAYS["tsf_rmb_loan"],
                unit="亿元",
            ),
        ]
        return pd.concat(frames, ignore_index=True)

    return _fetch_cached("social_financing", loader, force=force)


def fetch_industrial_output(*, force: bool = False) -> pd.DataFrame:
    """Industrial value added, year-over-year (monthly)."""

    def loader() -> pd.DataFrame:
        import akshare as ak

        raw = ak.macro_china_industrial_value_added()
        return _long_frame(
            indicator="iva_yoy",
            periods=_period_from_cn_month(raw["月份"]),
            values=raw["同比增长"],
            lag_days=RELEASE_LAG_DAYS["iva_yoy"],
            unit="%",
        )

    return _fetch_cached("industrial_output", loader, force=force)


def fetch_gdp(*, force: bool = False) -> pd.DataFrame:
    """Quarterly GDP year-over-year growth."""

    def loader() -> pd.DataFrame:
        import akshare as ak

        raw = ak.macro_china_gdp()
        return _long_frame(
            indicator="gdp_yoy",
            periods=_period_from_cn_quarter(raw["季度"]),
            values=raw["国内生产总值-同比增长"],
            lag_days=RELEASE_LAG_DAYS["gdp_yoy"],
            unit="%",
        )

    return _fetch_cached("gdp", loader, force=force)


_FETCHERS = {
    "pmi_mfg": fetch_pmi,
    "pmi_nonmfg": fetch_pmi,
    "cpi_yoy": fetch_cpi,
    "ppi_yoy": fetch_ppi,
    "m2_yoy": fetch_money_supply,
    "m1_yoy": fetch_money_supply,
    "tsf_increment": fetch_social_financing,
    "tsf_rmb_loan": fetch_social_financing,
    "iva_yoy": fetch_industrial_output,
    "gdp_yoy": fetch_gdp,
}


def fetch_macro_panel(
    indicators: Iterable[str] | None = None,
    *,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch the long macro panel for the requested indicators.

    Each upstream fetcher is cached separately, so requesting a subset reuses
    any previously downloaded series.
    """

    wanted = list(indicators or INDICATORS)
    unknown = sorted(set(wanted) - set(INDICATORS))
    if unknown:
        raise ValueError(f"unknown indicators: {unknown}; known: {sorted(INDICATORS)}")

    sources = sorted({_FETCHERS[name].__name__ for name in wanted})
    frames = [globals()[name](force=force) for name in sources]
    panel = pd.concat(frames, ignore_index=True)
    panel = panel[panel["indicator"].isin(wanted)]
    return panel.sort_values(["indicator", "release_date"]).reset_index(drop=True)


def macro_wide(
    panel: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    max_lag_days: int | None = 120,
) -> pd.DataFrame:
    """Point-in-time wide panel: only values already released are visible.

    A backward as-of join on ``release_date`` guarantees no value appears before
    it is public. ``max_lag_days`` drops stale values (default 120 calendar
    days, i.e. four monthly prints without an update).
    """

    if panel is None or panel.empty:
        return pd.DataFrame(index=pd.DatetimeIndex(calendar, name="date"))

    left = pd.DataFrame({"date": pd.DatetimeIndex(calendar)}).sort_values("date")
    wide = pd.DataFrame(index=pd.DatetimeIndex(calendar, name="date"))
    for indicator, group in panel.groupby("indicator", sort=True):
        right = group.dropna(subset=["release_date", "value"]).copy()
        right = right.sort_values("release_date").drop_duplicates("release_date", keep="last")
        right = right[["release_date", "value"]]
        # Merge on a duplicated key so the matched release date survives the join
        # and staleness can be measured per row.
        right["_released"] = right["release_date"]
        right = right.rename(columns={"release_date": "date", "_released": "release_date"})
        merged = pd.merge_asof(left, right, on="date", direction="backward")
        if max_lag_days is not None:
            age = (merged["date"] - merged["release_date"]).dt.days
            merged.loc[age > max_lag_days, "value"] = float("nan")
        wide[indicator] = merged.set_index("date")["value"].astype("float64")
    return wide


def macro_release_calendar(panel: pd.DataFrame) -> pd.DataFrame:
    """Release calendar (``release_date``, ``indicator``) for event studies."""

    if panel is None or panel.empty:
        return pd.DataFrame(columns=["release_date", "indicator", "period", "value"])
    frame = panel[["release_date", "indicator", "period", "value"]].copy()
    frame["release_date"] = to_date(frame["release_date"])
    return frame.sort_values(["release_date", "indicator"]).reset_index(drop=True)
