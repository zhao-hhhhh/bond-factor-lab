"""Cash-bond data adapter for user-provided daily files.

The project never redistributes raw cash-bond data. This module maps a
user-provided CSV/Parquet/Excel file onto the canonical schema used by every
downstream factor:

``date, bond_code, ytm, clean_price, dirty_price, accrued_interest,
mod_duration, convexity, volume, amount, quality_flag``

Column mapping can be supplied explicitly, either as a dict or via YAML::

    cash_bond_columns:
      date: "估值日期"
      bond_code: "债券代码"
      ytm: "中债估值收益率"
      clean_price: "净价"
      dirty_price: "全价"
      mod_duration: "修正久期"
      amount: "成交额"

When no explicit mapping is given, a set of common Chinese/English aliases is
tried.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bondfactor.config import load_config
from bondfactor.utils.dates import to_date

__all__ = [
    "CANONICAL_DAILY_COLUMNS",
    "DEFAULT_COLUMN_ALIASES",
    "load_cash_bond_daily",
    "load_cash_bond_static",
    "resolve_columns",
    "normalize_cash_bond_daily",
]

CANONICAL_DAILY_COLUMNS = [
    "date",
    "bond_code",
    "ytm",
    "clean_price",
    "dirty_price",
    "accrued_interest",
    "mod_duration",
    "convexity",
    "volume",
    "amount",
    "quality_flag",
]

CANONICAL_STATIC_COLUMNS = [
    "bond_code",
    "bond_name",
    "bond_type",
    "issuer",
    "rating",
    "rating_agency",
    "coupon_rate",
    "coupon_frequency",
    "issue_date",
    "maturity_date",
    "issue_amount",
    "outstanding_amount",
    "market",
    "embedded_options",
    "tax_status",
]

DEFAULT_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "日期", "估值日期", "交易日期", "date_time", "trade_date"),
    "bond_code": ("bond_code", "债券代码", "代码", "证券代码", "wind_code", "bond_id"),
    "ytm": ("ytm", "收益率", "中债估值收益率", "到期收益率", "yield", "yield_to_maturity"),
    "clean_price": ("clean_price", "净价", "中债估值净价", "收盘净价"),
    "dirty_price": ("dirty_price", "全价", "中债估值全价", "收盘全价"),
    "accrued_interest": ("accrued_interest", "应计利息", "应计利息额"),
    "mod_duration": ("mod_duration", "修正久期", "久期", "modified_duration"),
    "convexity": ("convexity", "凸性"),
    "volume": ("volume", "成交量"),
    "amount": ("amount", "成交额", "成交金额", "turnover_value"),
    "quality_flag": ("quality_flag", "质量标记"),
    "bond_name": ("bond_name", "债券简称", "债券名称", "名称"),
    "bond_type": ("bond_type", "债券类型", "品种", "券种"),
    "issuer": ("issuer", "发行人"),
    "rating": ("rating", "评级", "信用评级", "外部评级"),
    "rating_agency": ("rating_agency", "评级机构"),
    "coupon_rate": ("coupon_rate", "票面利率", "票息"),
    "coupon_frequency": ("coupon_frequency", "付息频率"),
    "issue_date": ("issue_date", "发行日", "起息日"),
    "maturity_date": ("maturity_date", "到期日", "到期日期"),
    "issue_amount": ("issue_amount", "发行规模", "发行量"),
    "outstanding_amount": ("outstanding_amount", "存量规模", "债券余额", "余额"),
    "market": ("market", "市场", "交易市场"),
    "embedded_options": ("embedded_options", "含权条款"),
    "tax_status": ("tax_status", "税收属性"),
}

_REQUIRED_DAILY = ("date", "bond_code", "ytm")
_REQUIRED_STATIC = ("bond_code",)


def _clean_name(name: str) -> str:
    return str(name).strip().replace("（", "(").replace("）", ")").lower()


def resolve_columns(
    frame: pd.DataFrame,
    mapping: dict[str, str | list[str]] | None = None,
) -> dict[str, str]:
    """Return a ``canonical -> actual`` column mapping.

    Explicit mappings win; otherwise fall back to aliases. Raises if a canonical
    field has several candidate source columns and the choice is ambiguous.
    """

    available = {_clean_name(column): column for column in frame.columns}
    resolved: dict[str, str] = {}

    for canonical, source in (mapping or {}).items():
        candidates = [source] if isinstance(source, str) else source
        for candidate in candidates:
            key = _clean_name(candidate)
            if key in available:
                resolved[canonical] = available[key]
                break
        else:
            raise KeyError(f"mapped column {source!r} for {canonical!r} not found in file")

    for canonical, aliases in DEFAULT_COLUMN_ALIASES.items():
        if canonical in resolved:
            continue
        for alias in aliases:
            key = _clean_name(alias)
            if key in available:
                resolved[canonical] = available[key]
                break

    return resolved


def _read_table(path: str | Path, **read_kwargs: Any) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, **read_kwargs)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path, **read_kwargs)
    if suffix in {".xlsx", ".xls", ".xlsm"}:
        return pd.read_excel(path, **read_kwargs)
    raise ValueError(f"unsupported file type: {suffix}")


def _normalize_codes(values: pd.Series) -> pd.Series:
    codes = values.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    numeric = codes.str.fullmatch(r"\d{1,6}")
    codes = codes.where(~numeric, codes.str.zfill(6))
    return codes


def _coerce_numeric(df: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")


def normalize_cash_bond_daily(raw: pd.DataFrame, mapping: dict[str, Any] | None = None) -> pd.DataFrame:
    """Normalize a raw cash-bond daily frame to the canonical schema."""

    if raw is None or raw.empty:
        return pd.DataFrame(columns=CANONICAL_DAILY_COLUMNS)

    mapping = mapping or {}
    resolved = resolve_columns(raw, mapping)

    missing = [field for field in _REQUIRED_DAILY if field not in resolved]
    if missing:
        raise ValueError(
            "cash-bond daily is missing required fields: "
            f"{missing}. Provide a mapping with keys {list(_REQUIRED_DAILY)}."
        )

    df = raw.copy()
    inverted = {source: canonical for canonical, source in resolved.items()}
    df = df.rename(columns=inverted)

    df["date"] = to_date(df["date"])
    df["bond_code"] = _normalize_codes(df["bond_code"])
    _coerce_numeric(
        df,
        [
            "ytm",
            "clean_price",
            "dirty_price",
            "accrued_interest",
            "mod_duration",
            "convexity",
            "volume",
            "amount",
        ],
    )

    df = df.dropna(subset=["date", "bond_code"])
    df = df.drop_duplicates(subset=["date", "bond_code"], keep="last")
    df = df.sort_values(["bond_code", "date"]).reset_index(drop=True)

    has_price = df.get("clean_price", pd.Series(np.nan, index=df.index)).notna() | df.get(
        "dirty_price", pd.Series(np.nan, index=df.index)
    ).notna()
    traded = (
        df.get("amount", pd.Series(0.0, index=df.index)).fillna(0.0).gt(0)
        | df.get("volume", pd.Series(0.0, index=df.index)).fillna(0.0).gt(0)
    )
    no_ytm = df["ytm"].isna()

    flags: list[str] = []
    for price_ok, traded_ok, missing_ytm in zip(has_price, traded, no_ytm, strict=True):
        parts = []
        if missing_ytm:
            parts.append("no_ytm")
        if not price_ok:
            parts.append("no_price")
        if not traded_ok:
            parts.append("no_trade")
        flags.append(";".join(parts) if parts else "ok")
    df["quality_flag"] = flags

    for column in CANONICAL_DAILY_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA

    preferred = CANONICAL_DAILY_COLUMNS + [
        column for column in df.columns if column not in CANONICAL_DAILY_COLUMNS
    ]
    return df[preferred]


def load_cash_bond_daily(
    path: str | Path,
    *,
    mapping: dict[str, Any] | None = None,
    mapping_path: str | Path | None = None,
    **read_kwargs: Any,
) -> pd.DataFrame:
    """Load and normalize a user-provided cash-bond daily file.

    ``mapping`` may be a dict; ``mapping_path`` may point to a YAML file with a
    top-level ``cash_bond_columns`` key (see module docstring).
    """

    if mapping is None and mapping_path is not None:
        config = load_config(mapping_path)
        mapping = config.get("cash_bond_columns", config)

    raw = _read_table(path, **read_kwargs)
    return normalize_cash_bond_daily(raw, mapping)


def load_cash_bond_static(
    path: str | Path,
    *,
    mapping: dict[str, Any] | None = None,
    mapping_path: str | Path | None = None,
    **read_kwargs: Any,
) -> pd.DataFrame:
    """Load a bond static-information table."""

    if mapping is None and mapping_path is not None:
        config = load_config(mapping_path)
        mapping = config.get("cash_bond_static_columns", config)

    raw = _read_table(path, **read_kwargs)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=CANONICAL_STATIC_COLUMNS)

    resolved = resolve_columns(raw, mapping)
    missing = [field for field in _REQUIRED_STATIC if field not in resolved]
    if missing:
        raise ValueError(f"cash-bond static table is missing required fields: {missing}")

    df = raw.rename(columns={source: canonical for canonical, source in resolved.items()})
    df["bond_code"] = _normalize_codes(df["bond_code"])

    for column in ("issue_date", "maturity_date"):
        if column in df.columns:
            df[column] = to_date(df[column])

    _coerce_numeric(
        df,
        ["coupon_rate", "coupon_frequency", "issue_amount", "outstanding_amount"],
    )

    if "rating" in df.columns:
        df["rating"] = df["rating"].astype(str).str.strip().str.upper().replace({"NAN": pd.NA})

    df = df.drop_duplicates(subset=["bond_code"], keep="last")

    for column in CANONICAL_STATIC_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA

    preferred = CANONICAL_STATIC_COLUMNS + [
        column for column in df.columns if column not in CANONICAL_STATIC_COLUMNS
    ]
    return df[preferred].reset_index(drop=True)
