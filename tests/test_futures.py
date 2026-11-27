from __future__ import annotations

import pandas as pd
import pytest

from bondfactor.data.futures import (
    build_continuous,
    contract_code,
    enumerate_contracts,
    main_contract_map,
    normalize_futures_daily,
)


def _raw_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["T2512", "T2603", "T2512", "T2603", "IF2512"],
            "date": [20251117, 20251117, 20251118, 20251118, 20251118],
            "open": [108.0, 109.0, 108.1, 109.1, 4000.0],
            "high": [108.2, 109.2, 108.3, 109.3, 4010.0],
            "low": [107.9, 108.9, 108.0, 109.0, 3990.0],
            "close": [108.1, 109.1, 108.2, 109.2, 4005.0],
            "volume": [1000, 500, 900, 600, 10000],
            "open_interest": [10000, 2000, 9000, 4000, 50000],
            "turnover": [1.0, 0.5, 0.9, 0.6, 100.0],
            "settle": [108.05, 109.05, 108.15, 109.15, 4002.0],
            "pre_settle": [108.0, 109.0, 108.05, 109.05, 4000.0],
            "variety": ["T", "T", "T", "T", "IF"],
        }
    )


def test_normalize_filters_products_and_parses_dates() -> None:
    normalized = normalize_futures_daily(_raw_frame())
    assert set(normalized["product"]) == {"T"}
    assert normalized["date"].dtype.kind == "M"
    assert normalized["date"].iloc[0] == pd.Timestamp("2025-11-17")
    assert list(normalized.columns)[:4] == ["date", "product", "contract", "open"]


def test_main_contract_map_uses_open_interest() -> None:
    normalized = normalize_futures_daily(_raw_frame())
    mapping = main_contract_map(normalized)
    assert mapping.loc[mapping["date"].eq(pd.Timestamp("2025-11-17")), "contract"].item() == "T2512"
    assert mapping.loc[mapping["date"].eq(pd.Timestamp("2025-11-18")), "contract"].item() == "T2512"


def test_build_continuous_is_continuous_at_roll() -> None:
    rows = []
    specs = [
        ("2025-11-17", "T2512", 108.0, 10000, 2000),
        ("2025-11-18", "T2512", 108.1, 9000, 3000),
        ("2025-11-19", "T2512", 108.2, 8000, 4000),
        ("2025-11-20", "T2512", 108.3, 1000, 9000),
        ("2025-11-21", "T2603", 109.0, 1000, 10000),
        ("2025-11-24", "T2603", 109.1, 1000, 11000),
    ]
    for date, contract, close, near_oi, far_oi in specs:
        rows.append(
            {
                "date": pd.Timestamp(date),
                "product": "T",
                "contract": contract,
                "close": close,
                "volume": 100,
                "open_interest": near_oi if contract == "T2512" else far_oi,
            }
        )
    continuous = build_continuous(pd.DataFrame(rows), "T")
    assert continuous["roll_flag"].sum() == 1
    assert continuous.loc[continuous["roll_flag"], "contract"].item() == "T2603"
    # The adjusted series should be continuous across the roll.
    diffs = continuous["adj_price"].diff().abs().dropna()
    assert diffs.max() < 0.2


def test_build_continuous_on_sample(futures_daily: pd.DataFrame) -> None:
    continuous = build_continuous(futures_daily, "T")
    assert not continuous.empty
    assert continuous["roll_flag"].any()


def test_contract_code_and_enumeration() -> None:
    assert contract_code("T", 2025, 12) == "T2512"
    assert contract_code("TL", 2026, 3) == "TL2603"
    with pytest.raises(ValueError):
        contract_code("T", 2025, 4)

    codes = enumerate_contracts(2024, 2025, products=["T", "TL"])
    assert len(codes) == 16
    assert "T2403" in codes
    assert "TL2509" in codes
    assert len(set(codes)) == len(codes)
