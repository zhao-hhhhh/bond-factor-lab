"""CFFEX treasury futures data: acquisition, normalization, main-contract mapping.

Sources
-------
- ``akshare.futures_daily(market="CFFEX")`` (formerly ``get_futures_daily``):
  all contracts, daily OHLC, volume, open interest, turnover, settlement.
- ``akshare.futures_main_sina(symbol="T0")``: Sina main continuous contract.

Only the four treasury products (TS, TF, T, TL) are kept.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from bondfactor.data.cache import cached_frame
from bondfactor.utils.compat import resolve_attr
from bondfactor.utils.dates import to_date
from bondfactor.utils.types import FUTURES_PRODUCTS

__all__ = [
    "FUTURES_COLUMNS",
    "CONTRACT_MONTHS",
    "contract_code",
    "enumerate_contracts",
    "fetch_contract_history",
    "fetch_futures_daily",
    "fetch_futures_history",
    "fetch_main_continuous",
    "main_contract_map",
    "build_continuous",
    "normalize_futures_daily",
]

#: CFFEX lists treasury-futures contracts for the quarterly delivery months.
CONTRACT_MONTHS = (3, 6, 9, 12)

FUTURES_COLUMNS = [
    "date",
    "product",
    "contract",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "open_interest",
    "turnover",
    "settle",
    "pre_settle",
    "source",
]

_NUMERIC_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "open_interest",
    "turnover",
    "settle",
    "pre_settle",
]


def _empty_daily() -> pd.DataFrame:
    return pd.DataFrame(columns=FUTURES_COLUMNS)


def normalize_futures_daily(raw: pd.DataFrame, *, products: Iterable[str] | None = None) -> pd.DataFrame:
    """Normalize a raw CFFEX daily frame to the project schema."""

    if raw is None or raw.empty:
        return _empty_daily()

    df = raw.copy()
    rename = {
        "symbol": "contract",
        "variety": "product",
        "date": "date",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
        "open_interest": "open_interest",
        "turnover": "turnover",
        "settle": "settle",
        "pre_settle": "pre_settle",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    missing = {"date", "contract", "product"} - set(df.columns)
    if missing:
        raise ValueError(f"futures daily is missing required columns: {sorted(missing)}")

    compact_dates = df["date"].astype(str).str.replace("-", "", regex=False).str[:8]
    df["date"] = pd.to_datetime(compact_dates, format="%Y%m%d", errors="coerce")
    df["contract"] = df["contract"].astype(str).str.upper().str.strip()
    df["product"] = df["product"].astype(str).str.upper().str.strip()

    for column in _NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
        else:
            df[column] = pd.NA

    df["source"] = "akshare.get_futures_daily"

    products = tuple(products or FUTURES_PRODUCTS)
    df = df[df["product"].isin(products) & df["date"].notna() & df["contract"].ne("")]
    df = df.drop_duplicates(subset=["date", "contract"], keep="last")
    df = df.sort_values(["product", "date", "contract"]).reset_index(drop=True)

    return df[FUTURES_COLUMNS]


def fetch_futures_daily(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    products: Iterable[str] | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch CFFEX daily data for TS/TF/T/TL and return the normalized schema."""

    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if start_ts > end_ts:
        raise ValueError("start must be <= end")

    key = {
        "start": start_ts.strftime("%Y-%m-%d"),
        "end": end_ts.strftime("%Y-%m-%d"),
        "market": "CFFEX",
    }

    def loader() -> pd.DataFrame:
        import akshare as ak

        # akshare renamed get_futures_daily -> futures_daily in 1.20.31.
        fetch = resolve_attr(ak, "futures_daily", "get_futures_daily")
        raw = fetch(
            start_date=start_ts.strftime("%Y%m%d"),
            end_date=end_ts.strftime("%Y%m%d"),
            market="CFFEX",
        )
        return normalize_futures_daily(raw)

    df = cached_frame("cffex_daily", key, loader, force=force)
    if products is not None:
        df = df[df["product"].isin(tuple(products))].reset_index(drop=True)
    return df


def fetch_main_continuous(product: str, *, force: bool = False) -> pd.DataFrame:
    """Fetch Sina's main continuous series for one product (e.g. ``"T0"``)."""

    product = product.upper()
    if product not in FUTURES_PRODUCTS:
        raise ValueError(f"unknown product {product!r}; expected one of {FUTURES_PRODUCTS}")

    def loader() -> pd.DataFrame:
        import akshare as ak

        raw = ak.futures_main_sina(symbol=f"{product}0")
        df = raw.rename(
            columns={
                "日期": "date",
                "开盘价": "open",
                "最高价": "high",
                "最低价": "low",
                "收盘价": "close",
                "成交量": "volume",
                "持仓量": "open_interest",
                "动态结算价": "settle",
            }
        )
        if "date" not in df.columns:
            raise ValueError("unexpected futures_main_sina schema")
        df["date"] = to_date(df["date"])
        df["product"] = product
        df["contract"] = f"{product}0"
        df["source"] = "akshare.futures_main_sina"
        numeric = ["open", "high", "low", "close", "volume", "open_interest", "settle"]
        for column in numeric:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")
        for column in ["pre_settle", "turnover"]:
            if column not in df.columns:
                df[column] = pd.NA
        return df[FUTURES_COLUMNS].sort_values("date").reset_index(drop=True)

    return cached_frame("main_continuous", {"product": product}, loader, force=force)


def main_contract_map(daily: pd.DataFrame) -> pd.DataFrame:
    """Pick the dominant contract per product/date by open interest, volume as tie-break."""

    if daily.empty:
        return pd.DataFrame(columns=["date", "product", "contract", "open_interest", "volume"])

    df = daily.copy()
    for column in ("open_interest", "volume"):
        df[column] = pd.to_numeric(df.get(column), errors="coerce").fillna(0.0)
    df["_rank_key"] = df["open_interest"] * 1e9 + df["volume"]
    idx = df.groupby(["product", "date"])["_rank_key"].idxmax()
    picked = df.loc[idx, ["date", "product", "contract", "open_interest", "volume"]]
    return picked.sort_values(["product", "date"]).reset_index(drop=True)


def build_continuous(daily: pd.DataFrame, product: str) -> pd.DataFrame:
    """Build a roll-adjusted continuous price series for one product.

    Returns ``date, contract, raw_price, adj_price, roll_flag``. When the
    dominant contract changes, the historical adjusted series is multiplied by
    ``old_price / new_price`` so the continuous series has no artificial jump.
    """

    product = product.upper()
    df = daily[daily["product"].eq(product)].copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "contract", "raw_price", "adj_price", "roll_flag"])

    main = main_contract_map(df)
    prices = df.set_index(["date", "contract"])["close"]
    rows: list[dict[str, object]] = []
    current_contract: str | None = None

    for row in main.itertuples(index=False):
        try:
            raw_price = float(prices.loc[(row.date, row.contract)])
        except (KeyError, TypeError, ValueError):
            continue
        if pd.isna(raw_price) or raw_price <= 0:
            continue

        if current_contract is None:
            current_contract = row.contract
            roll_flag = False
        elif row.contract != current_contract:
            # Back-adjust history so the adjusted series is continuous at the
            # roll: scale all prior adjusted prices by new_price / prior_adj.
            previous_adj = float(rows[-1]["adj_price"])
            ratio = raw_price / previous_adj
            for prior in rows:
                prior["adj_price"] = float(prior["adj_price"]) * ratio
            current_contract = row.contract
            roll_flag = True
        else:
            roll_flag = False

        rows.append(
            {
                "date": row.date,
                "contract": row.contract,
                "raw_price": raw_price,
                "adj_price": raw_price,
                "roll_flag": roll_flag,
            }
        )

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def contract_code(product: str, year: int, month: int) -> str:
    """CFFEX contract code, e.g. ``("T", 2025, 12) -> "T2512"``."""

    if month not in CONTRACT_MONTHS:
        raise ValueError(f"trading-futures delivery month must be one of {CONTRACT_MONTHS}")
    return f"{product.upper()}{year % 100:02d}{month:02d}"


def enumerate_contracts(
    start_year: int,
    end_year: int,
    products: Iterable[str] | None = None,
) -> list[str]:
    """All quarterly contract codes in ``[start_year, end_year]``."""

    codes: list[str] = []
    for product in tuple(products or FUTURES_PRODUCTS):
        for year in range(start_year, end_year + 1):
            for month in CONTRACT_MONTHS:
                codes.append(contract_code(product, year, month))
    return codes


def _empty_history() -> pd.DataFrame:
    return pd.DataFrame(columns=FUTURES_COLUMNS)


def fetch_contract_history(contract: str, *, force: bool = False) -> pd.DataFrame:
    """Daily history for a single contract from Sina.

    Missing contracts (not yet listed, or delisted before Sina's archive) return
    an empty frame, and the empty result is cached so repeated builds stay fast.
    """

    contract = contract.upper()

    def loader() -> pd.DataFrame:
        import akshare as ak

        try:
            raw = ak.futures_zh_daily_sina(symbol=contract)
        except (KeyError, ValueError, TypeError):
            return _empty_history()
        if raw is None or raw.empty:
            return _empty_history()

        df = raw.rename(
            columns={
                "date": "date",
                "open": "open",
                "high": "high",
                "low": "low",
                "close": "close",
                "volume": "volume",
                "hold": "open_interest",
                "settle": "settle",
            }
        ).copy()
        df["date"] = to_date(df["date"])
        for column in ("open", "high", "low", "close", "volume", "open_interest", "settle"):
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")
            else:
                df[column] = pd.NA
        df["contract"] = contract
        df["product"] = contract.rstrip("0123456789")
        df["turnover"] = pd.NA
        df["pre_settle"] = pd.NA
        df["source"] = "akshare.futures_zh_daily_sina"
        df = df.dropna(subset=["date", "close"])
        return df[FUTURES_COLUMNS].sort_values("date").reset_index(drop=True)

    return cached_frame("sina_contract", {"contract": contract}, loader, force=force, ttl_days=1)


def fetch_futures_history(
    start_year: int = 2016,
    end_year: int | None = None,
    *,
    products: Iterable[str] | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Assemble a contract-level daily panel for TS/TF/T/TL from Sina.

    ``akshare.futures_daily`` (CFFEX) is very slow for multi-year windows, so the
    historical build enumerates quarterly contracts and fetches each one. One
    request per contract (~0.3 s), all cached.
    """

    end_year = end_year or pd.Timestamp.today().year + 1
    frames = [
        fetch_contract_history(code, force=force)
        for code in enumerate_contracts(start_year, end_year, products)
    ]
    usable = [frame for frame in frames if not frame.empty]
    if not usable:
        return _empty_history()
    result = pd.concat(usable, ignore_index=True)
    result = result.drop_duplicates(subset=["date", "contract"], keep="last")
    return result.sort_values(["product", "date", "contract"]).reset_index(drop=True)
