from __future__ import annotations

import pytest

from bondfactor.instruments.bond import (
    accrued_interest,
    convexity,
    current_yield,
    dv01,
    macaulay_duration,
    modified_duration,
    price_from_yield,
    total_return,
    yield_from_price,
)


def test_par_bond_prices_at_100() -> None:
    assert price_from_yield(0.03, 0.03, 10.0, frequency=1) == pytest.approx(100.0, rel=1e-12)


def test_zero_coupon_closed_form() -> None:
    ytm, maturity = 0.04, 5.0
    expected = 100.0 / (1.0 + ytm) ** maturity
    assert price_from_yield(ytm, 0.0, maturity) == pytest.approx(expected, rel=1e-12)
    assert macaulay_duration(ytm, 0.0, maturity) == pytest.approx(maturity, rel=1e-12)
    assert modified_duration(ytm, 0.0, maturity) == pytest.approx(maturity / (1.0 + ytm), rel=1e-12)
    assert convexity(ytm, 0.0, maturity) == pytest.approx(
        maturity * (maturity + 1.0) / (1.0 + ytm) ** 2, rel=1e-12
    )


def test_yield_roundtrip() -> None:
    price = price_from_yield(0.0275, 0.03, 7.0, frequency=2)
    assert yield_from_price(price, 0.03, 7.0, frequency=2) == pytest.approx(0.0275, rel=1e-9)


def test_short_maturity_keeps_final_cash_flow() -> None:
    ytm, maturity = 0.04, 0.3
    expected = 100.0 / (1.0 + ytm) ** maturity
    assert price_from_yield(ytm, 0.0, maturity) == pytest.approx(expected, rel=1e-12)


def test_duration_matches_finite_difference() -> None:
    ytm, coupon, maturity, frequency = 0.028, 0.03, 9.0, 1
    price = price_from_yield(ytm, coupon, maturity, frequency)
    eps = 1e-5
    up = price_from_yield(ytm + eps, coupon, maturity, frequency)
    down = price_from_yield(ytm - eps, coupon, maturity, frequency)
    finite_difference = -(up - down) / (2 * eps) / price
    assert modified_duration(ytm, coupon, maturity, frequency) == pytest.approx(finite_difference, rel=1e-7)


def test_convexity_matches_second_difference() -> None:
    ytm, coupon, maturity, frequency = 0.028, 0.03, 9.0, 1
    price = price_from_yield(ytm, coupon, maturity, frequency)
    eps = 1e-4
    up = price_from_yield(ytm + eps, coupon, maturity, frequency)
    down = price_from_yield(ytm - eps, coupon, maturity, frequency)
    second = (up - 2 * price + down) / eps**2 / price
    assert convexity(ytm, coupon, maturity, frequency) == pytest.approx(second, rel=1e-4)


def test_dv01_positive_and_scaled() -> None:
    value = dv01(0.03, 0.03, 10.0)
    assert value > 0
    assert value == pytest.approx(modified_duration(0.03, 0.03, 10.0) * 100.0 * 1e-4, rel=1e-12)


def test_accrued_interest_and_current_yield() -> None:
    assert accrued_interest(0.03, 1, 90, 365) == pytest.approx(3.0 * 90 / 365, rel=1e-12)
    assert current_yield(0.03, 101.0) == pytest.approx(3.0 / 101.0, rel=1e-12)
    with pytest.raises(ValueError):
        accrued_interest(0.03, 1, 400, 365)


def test_total_return() -> None:
    assert total_return(100.0, 101.0, 2.0) == pytest.approx(0.03, rel=1e-12)
    with pytest.raises(ValueError):
        total_return(0.0, 100.0)
