"""Funding data: exchange repo, interbank fixings and Shibor.

Available free sources (checked against akshare 1.20.70)
--------------------------------------------------------
- ``ak.bond_repo_hist_em(symbol="204007")``: exchange repo daily history
  (GC001/GC007/GC014) back to the mid-2000s. This is the only long history
  available without a paid feed.
- ``ak.interest_rate_repo_query_cm(symbol="回购定盘利率")``: FR001/FR007/FR014
  daily fixings, but only from late 2023 in the current upstream payload.
- ``ak.interest_rate_interbank_em``: Shibor, back to 2006.

DR007 / FDR007 (the interbank depository-institution repo rate) is **not**
available from these endpoints. ``interest_rate_repo_hist_cm`` still exists but
returns a single stale row regardless of the requested window, so it is not
used. Factors therefore use FR007 when present and fall back to GC007.

Schema
------
``date, gc001, gc007, gc014, fr001, fr007, fr014, shibor_on, shibor_3m``
"""

from __future__ import annotations

import pandas as pd

from bondfactor.data.cache import cached_frame
from bondfactor.utils.compat import resolve_attr, with_retries
from bondfactor.utils.dates import to_date

__all__ = [
    "FUNDING_COLUMNS",
    "EXCHANGE_REPO_SYMBOLS",
    "fetch_exchange_repo",
    "fetch_fr_fixings",
    "fetch_repo_rates",
    "fetch_shibor",
    "build_funding_panel",
]

FUNDING_COLUMNS = [
    "date",
    "gc001",
    "gc007",
    "gc014",
    "fr001",
    "fr007",
    "fr014",
    "shibor_on",
    "shibor_3m",
]

#: EastMoney exchange-repo codes -> canonical column names.
EXCHANGE_REPO_SYMBOLS = {"204001": "gc001", "204007": "gc007", "204014": "gc014"}

_FR_COLUMNS = ["fr001", "fr007", "fr014"]


def fetch_exchange_repo(*, force: bool = False) -> pd.DataFrame:
    """Exchange repo closing rates (GC001/GC007/GC014) from EastMoney."""

    frames = []
    for symbol, column in EXCHANGE_REPO_SYMBOLS.items():
        def loader(symbol=symbol, column=column) -> pd.DataFrame:
            import akshare as ak

            raw = with_retries(lambda: ak.bond_repo_hist_em(symbol=symbol), attempts=3, base_delay=2.0)
            if raw is None or raw.empty:
                return pd.DataFrame(columns=["date", column])
            frame = raw.rename(columns={"日期": "date", "收盘": column})
            if "date" not in frame.columns or column not in frame.columns:
                raise ValueError(f"unexpected bond_repo_hist_em schema for {symbol}")
            frame = frame[["date", column]].copy()
            frame["date"] = to_date(frame["date"])
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            return frame.dropna(subset=["date", column]).sort_values("date").reset_index(drop=True)

        frames.append(cached_frame("exchange_repo", {"symbol": symbol}, loader, force=force, ttl_days=1))

    panel = frames[0]
    for frame in frames[1:]:
        panel = panel.merge(frame, on="date", how="outer")
    return panel.sort_values("date").reset_index(drop=True)


def fetch_fr_fixings(*, force: bool = False) -> pd.DataFrame:
    """Interbank repo fixings FR001/FR007/FR014 (history starts late 2023)."""

    def loader() -> pd.DataFrame:
        import akshare as ak

        raw = with_retries(
            lambda: ak.interest_rate_repo_query_cm(symbol="回购定盘利率"),
            attempts=3,
            base_delay=2.0,
        )
        if raw is None or raw.empty:
            return pd.DataFrame(columns=["date", *_FR_COLUMNS])
        frame = raw.rename(columns={column: column.lower() for column in raw.columns}).copy()
        frame["date"] = to_date(frame["date"])
        for column in _FR_COLUMNS:
            frame[column] = pd.to_numeric(frame.get(column), errors="coerce")
        return frame[["date", *_FR_COLUMNS]].dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    return cached_frame("fr_fixings", "all", loader, force=force, ttl_days=1)


def fetch_repo_rates(
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    *,
    force: bool = False,
) -> pd.DataFrame:
    """Merge exchange repo and FR fixings, optionally filtered to a window.

    Kept as the previous public entry point so callers do not need to know which
    upstream endpoint happens to work.
    """

    exchange = fetch_exchange_repo(force=force)
    fixings = fetch_fr_fixings(force=force)
    panel = exchange.merge(fixings, on="date", how="outer").sort_values("date")

    if start is not None:
        panel = panel[panel["date"] >= pd.Timestamp(start)]
    if end is not None:
        panel = panel[panel["date"] <= pd.Timestamp(end)]
    keep = [column for column in ["date", *EXCHANGE_REPO_SYMBOLS.values(), *_FR_COLUMNS] if column in panel.columns]
    return panel[keep].reset_index(drop=True)


def fetch_shibor(
    indicator: str = "3月",
    *,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch the full daily history for one Shibor tenor."""

    def loader() -> pd.DataFrame:
        import akshare as ak

        # akshare renamed rate_interbank -> interest_rate_interbank_em.
        fetch = resolve_attr(ak, "interest_rate_interbank_em", "rate_interbank")
        raw = with_retries(
            lambda: fetch(
                market="上海银行同业拆借市场",
                symbol="Shibor人民币",
                indicator=indicator,
            ),
            attempts=3,
            base_delay=2.0,
        )
        df = raw.rename(columns={"报告日": "date", "利率": "value"})
        df["date"] = to_date(df["date"])
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["date", "value"]).sort_values("date")
        return df[["date", "value"]]

    return cached_frame("shibor", {"indicator": indicator}, loader, force=force)


def build_funding_panel(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    force: bool = False,
) -> pd.DataFrame:
    """Merge repo rates and Shibor into the canonical funding panel."""

    panel = fetch_repo_rates(force=force)

    for indicator, column in (("隔夜", "shibor_on"), ("3月", "shibor_3m")):
        shibor = fetch_shibor(indicator, force=force)
        if shibor.empty:
            panel[column] = pd.NA
            continue
        shibor = shibor.rename(columns={"value": column})
        panel = panel.merge(shibor, on="date", how="outer")

    if panel.empty:
        return pd.DataFrame(columns=FUNDING_COLUMNS)

    panel = panel.sort_values("date").reset_index(drop=True)
    panel = panel[(panel["date"] >= pd.Timestamp(start)) & (panel["date"] <= pd.Timestamp(end))]
    for column in FUNDING_COLUMNS:
        if column not in panel.columns:
            panel[column] = pd.NA
    return panel[FUNDING_COLUMNS]
