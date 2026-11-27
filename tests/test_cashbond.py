from __future__ import annotations

import pandas as pd
import pytest

from bondfactor.data.cashbond import (
    CANONICAL_DAILY_COLUMNS,
    load_cash_bond_daily,
    load_cash_bond_static,
    normalize_cash_bond_daily,
)


def test_load_sample_cash_bond_daily(sample_dir) -> None:
    panel = load_cash_bond_daily(sample_dir / "cash_bond_daily.csv")
    assert set(CANONICAL_DAILY_COLUMNS).issubset(panel.columns)
    assert panel["bond_code"].nunique() == 8
    assert panel["date"].dtype.kind == "M"
    assert panel["date"].is_monotonic_increasing is False  # sorted by bond then date
    assert (panel["quality_flag"] == "ok").all()


def test_load_static(sample_dir) -> None:
    static = load_cash_bond_static(sample_dir / "cash_bond_static.csv")
    assert len(static) == 8
    assert "maturity_date" in static.columns
    assert static["maturity_date"].dtype.kind == "M"


def test_chinese_column_mapping(tmp_path) -> None:
    raw = pd.DataFrame(
        {
            "估值日期": ["2025-11-17", "2025-11-18"],
            "债券代码": ["250001", "250001"],
            "中债估值收益率": [2.1, 2.11],
            "净价": [100.1, 100.2],
            "全价": [101.0, 101.1],
            "成交额": [1e7, 2e7],
        }
    )
    path = tmp_path / "cash.csv"
    raw.to_csv(path, index=False)
    panel = load_cash_bond_daily(path)
    assert panel["bond_code"].iloc[0] == "250001"
    assert panel["ytm"].iloc[0] == pytest.approx(2.1)
    assert panel["amount"].iloc[1] == pytest.approx(2e7)
    assert set(panel["quality_flag"]) == {"ok"}


def test_missing_required_field_raises() -> None:
    raw = pd.DataFrame({"日期": ["2025-11-17"], "债券代码": ["250001"]})
    with pytest.raises(ValueError, match="missing required fields"):
        normalize_cash_bond_daily(raw)


def test_quality_flags_mark_missing_price_and_trade() -> None:
    raw = pd.DataFrame(
        {
            "date": ["2025-11-17", "2025-11-18"],
            "bond_code": ["250001", "250001"],
            "ytm": [2.1, 2.11],
            "amount": [0.0, 1e7],
        }
    )
    panel = normalize_cash_bond_daily(raw)
    assert "no_price" in panel["quality_flag"].iloc[0]
    assert "no_trade" in panel["quality_flag"].iloc[0]
    assert panel["quality_flag"].iloc[1] == "no_price"
