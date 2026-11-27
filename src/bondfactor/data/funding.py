"""Funding data: repo fixing rates (FR/FDR) and Shibor.

- ``ak.repo_rate_hist``: FR001/FR007/FR014 and FDR001/FDR007/FDR014, daily.
  The upstream endpoint limits each query to one month; we chunk monthly.
- ``ak.rate_interbank``: Shibor (overnight / 3M), daily since 2006.
"""

from __future__ import annotations

import pandas as pd

from bondfactor.data.cache import cached_frame
from bondfactor.utils.compat import resolve_attr
from bondfactor.utils.dates import date_range, to_date

__all__ = [
    "FUNDING_COLUMNS",
    "fetch_repo_rates",
    "fetch_shibor",
    "build_funding_panel",
]

FUNDING_COLUMNS = [
    "date",
    "fr001",
    "fr007",
    "fr014",
    "fdr001",
    "fdr007",
    "fdr014",
    "shibor_on",
    "shibor_3m",
]

_REPO_COLUMNS = ["fr001", "fr007", "fr014", "fdr001", "fdr007", "fdr014"]


def fetch_repo_rates(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch daily repo fixing rates over ``[start, end]``."""

    frames: list[pd.DataFrame] = []
    for chunk_start, chunk_end in date_range(start, end, freq="MS"):
        key = {"start": chunk_start.strftime("%Y-%m-%d"), "end": chunk_end.strftime("%Y-%m-%d")}

        def loader(chunk_start=chunk_start, chunk_end=chunk_end) -> pd.DataFrame:
            import akshare as ak

            # akshare renamed repo_rate_hist -> interest_rate_repo_hist_cm.
            fetch = resolve_attr(ak, "interest_rate_repo_hist_cm", "repo_rate_hist")
            raw = fetch(
                start_date=chunk_start.strftime("%Y-%m-%d"),
                end_date=chunk_end.strftime("%Y-%m-%d"),
            )
            df = raw.rename(columns={column: column.lower() for column in raw.columns})
            df["date"] = to_date(df["date"])
            for column in _REPO_COLUMNS:
                if column in df.columns:
                    df[column] = pd.to_numeric(df[column], errors="coerce")
            df = df.dropna(subset=["date"]).sort_values("date")
            return df

        frames.append(cached_frame("repo_rates", key, loader, force=force))

    if not frames:
        return pd.DataFrame(columns=["date", *_REPO_COLUMNS])

    result = pd.concat(frames, ignore_index=True)
    result = result.drop_duplicates(subset=["date"], keep="last")
    keep = ["date", *[column for column in _REPO_COLUMNS if column in result.columns]]
    return result[keep].sort_values("date").reset_index(drop=True)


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
        raw = fetch(
            market="上海银行同业拆借市场",
            symbol="Shibor人民币",
            indicator=indicator,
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
    """Merge repo fixings and Shibor into the canonical funding panel."""

    repo = fetch_repo_rates(start, end, force=force)
    panel = repo.copy()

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
