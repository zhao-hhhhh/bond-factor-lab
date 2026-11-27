from __future__ import annotations

import pandas as pd
import pytest

from bondfactor.instruments.conversion import (
    basis,
    carry,
    conversion_factor,
    coupon_dates,
    deliverable_bonds,
    invoice_price,
    irr,
    net_basis,
)


def test_conversion_factor_is_one_for_notional_coupon() -> None:
    # A 3% coupon bond should have a factor close to 1 for any delivery month.
    for delivery in ("2025-12-01", "2026-03-01", "2027-06-01"):
        assert conversion_factor(0.03, 1, "2035-06-15", delivery) == pytest.approx(1.0, abs=2e-3)


def test_conversion_factor_monotone_in_coupon() -> None:
    low = conversion_factor(0.01, 1, "2035-06-15", "2026-03-01")
    mid = conversion_factor(0.02, 1, "2035-06-15", "2026-03-01")
    high = conversion_factor(0.04, 1, "2035-06-15", "2026-03-01")
    assert low < mid < high


def test_coupon_dates_ascending() -> None:
    dates = coupon_dates("2030-06-15", 2, start_date="2025-01-01")
    assert dates == sorted(dates)
    assert dates[-1] == pd.Timestamp("2030-06-15")
    assert len(dates) == 11


def test_invoice_basis_carry_irr_identities() -> None:
    assert invoice_price(100.0, 1.0, 1.5) == pytest.approx(101.5)
    assert basis(101.0, 100.0, 1.0) == pytest.approx(1.0)
    carry_value = carry(1.0, 1.5, 101.0, 0.02, 30)
    assert carry_value == pytest.approx(0.5 - 101.0 * 0.02 * 30 / 365)
    assert net_basis(1.0, carry_value) == pytest.approx(1.0 - carry_value)
    assert irr(100.0, 1.0, 1.5, 101.0, 30) == pytest.approx(0.5 / 101.0 * 365 / 30)


def test_deliverable_bonds_filter() -> None:
    static = pd.DataFrame(
        {
            "bond_code": ["A", "B", "C", "D"],
            "bond_type": ["国债", "国债", "国债", "信用债"],
            "issue_date": pd.to_datetime(["2024-01-01", "2024-01-01", "2027-01-01", "2024-01-01"]),
            "maturity_date": pd.to_datetime(["2027-12-31", "2030-12-31", "2036-12-31", "2030-12-31"]),
        }
    )
    ts = deliverable_bonds(static, "TS", "2025-12-01")
    assert ts["bond_code"].tolist() == ["A"]
    tf = deliverable_bonds(static, "TF", "2025-12-01")
    assert tf["bond_code"].tolist() == ["B"]
    t = deliverable_bonds(static, "T", "2025-12-01")
    assert t["bond_code"].tolist() == ["C"]
