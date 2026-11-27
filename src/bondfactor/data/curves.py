"""ChinaBond yield-curve data.

``akshare.bond_china_yield`` returns daily ChinaBond curves for 国债, AAA 中短票
and AAA 商业银行普通债, with fixed tenors. We normalize to a long panel:

``date, curve_name, tenor_years, yield_pct``

and expose a wide ``date × tenor`` view for curve factors.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from bondfactor.data.cache import cached_frame
from bondfactor.utils.compat import with_retries
from bondfactor.utils.dates import date_range, to_date

__all__ = [
    "TENOR_MAP",
    "CURVE_ALIASES",
    "fetch_china_yield",
    "pivot_curve",
    "resolve_curve_name",
    "curve_tenors",
]

TENOR_MAP: dict[str, float] = {
    "3月": 0.25,
    "6月": 0.5,
    "1年": 1.0,
    "2年": 2.0,
    "3年": 3.0,
    "4年": 4.0,
    "5年": 5.0,
    "6年": 6.0,
    "7年": 7.0,
    "8年": 8.0,
    "9年": 9.0,
    "10年": 10.0,
    "15年": 15.0,
    "20年": 20.0,
    "30年": 30.0,
    "50年": 50.0,
}

CURVE_ALIASES: dict[str, str] = {
    "国债": "中债国债收益率曲线",
    "cgb": "中债国债收益率曲线",
    "aaa中短票": "中债中短期票据收益率曲线(AAA)",
    "mtn": "中债中短期票据收益率曲线(AAA)",
    "aaa商行": "中债商业银行普通债收益率曲线(AAA)",
    "bank": "中债商业银行普通债收益率曲线(AAA)",
}

CURVE_COLUMNS = ["date", "curve_name", "tenor_years", "yield_pct", "source"]


def _normalize(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=CURVE_COLUMNS)

    df = raw.copy()
    if "曲线名称" in df.columns:
        df = df.rename(columns={"曲线名称": "curve_name", "日期": "date"})
    tenor_columns = [column for column in df.columns if column in TENOR_MAP]
    if not tenor_columns:
        raise ValueError("no recognized tenor columns in ChinaBond frame")

    long = df.melt(
        id_vars=["curve_name", "date"],
        value_vars=tenor_columns,
        var_name="tenor",
        value_name="yield_pct",
    )
    long["tenor_years"] = long["tenor"].map(TENOR_MAP)
    long["date"] = to_date(long["date"])
    long["yield_pct"] = pd.to_numeric(long["yield_pct"], errors="coerce")
    long["curve_name"] = long["curve_name"].astype(str).str.strip()
    long["source"] = "akshare.bond_china_yield"

    long = long.dropna(subset=["date", "tenor_years", "yield_pct"])
    long = long.drop_duplicates(subset=["date", "curve_name", "tenor_years"], keep="last")
    long = long.sort_values(["curve_name", "date", "tenor_years"]).reset_index(drop=True)
    return long[CURVE_COLUMNS]


def fetch_china_yield(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    chunk: str = "MS",
    force: bool = False,
) -> pd.DataFrame:
    """Fetch daily ChinaBond curves over ``[start, end]``.

    The upstream endpoint caps each query (a decade-long window returns
    nothing, and year-long windows sometimes hang), so requests default to
    calendar months. Each chunk is cached separately, which keeps incremental
    refreshes cheap; pass ``chunk="YS"`` to try yearly requests.
    """

    frames: list[pd.DataFrame] = []
    for chunk_start, chunk_end in date_range(start, end, freq=chunk):
        key = {"start": chunk_start.strftime("%Y-%m-%d"), "end": chunk_end.strftime("%Y-%m-%d")}

        def loader(chunk_start=chunk_start, chunk_end=chunk_end) -> pd.DataFrame:
            import akshare as ak

            raw = with_retries(
                lambda: ak.bond_china_yield(
                    start_date=chunk_start.strftime("%Y%m%d"),
                    end_date=chunk_end.strftime("%Y%m%d"),
                ),
                attempts=4,
                base_delay=2.0,
            )
            return _normalize(raw)

        frames.append(cached_frame("chinabond_curves", key, loader, force=force))

    if not frames:
        return pd.DataFrame(columns=CURVE_COLUMNS)

    result = pd.concat(frames, ignore_index=True)
    result = result.drop_duplicates(subset=["date", "curve_name", "tenor_years"], keep="last")
    return result.sort_values(["curve_name", "date", "tenor_years"]).reset_index(drop=True)


def resolve_curve_name(name: str, available: Iterable[str] | None = None) -> str:
    """Resolve a short alias (e.g. ``"国债"``) to the full ChinaBond curve name."""

    key = name.strip().lower()
    resolved = CURVE_ALIASES.get(key, name)
    if available is None:
        return resolved
    available = list(available)
    if resolved in available:
        return resolved
    matches = [candidate for candidate in available if key in candidate.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise KeyError(f"curve {name!r} not found; available: {available}")
    raise KeyError(f"curve {name!r} is ambiguous; matched: {matches}")


def pivot_curve(curves: pd.DataFrame, curve_name: str = "国债") -> pd.DataFrame:
    """Return a wide ``date × tenor_years`` yield matrix (percent) for one curve."""

    if curves.empty:
        return pd.DataFrame()
    name = resolve_curve_name(curve_name, curves["curve_name"].unique())
    subset = curves[curves["curve_name"].eq(name)]
    wide = subset.pivot_table(
        index="date",
        columns="tenor_years",
        values="yield_pct",
        aggfunc="last",
    ).sort_index()
    wide.columns.name = "tenor_years"
    wide = wide.sort_index(axis=1)
    return wide


def curve_tenors(curves: pd.DataFrame, curve_name: str = "国债") -> list[float]:
    """Return the tenors available for a curve, sorted ascending."""

    wide = pivot_curve(curves, curve_name)
    return [float(column) for column in wide.columns]
