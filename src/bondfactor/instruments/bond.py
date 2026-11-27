"""Fixed-rate bond pricing and risk analytics.

Conventions
-----------
- Yields and coupon rates are decimals (``0.025`` = 2.5%).
- Prices are per 100 face value unless ``face`` says otherwise.
- Coupons are paid ``frequency`` times per year; the valuation date is assumed
  to be a coupon date. For accrued-interest and settlement-date calculations
  use the helpers below with explicit day counts.

Formulas (annual compounding with ``f`` payments per year)::

    P = Σ CF_i / (1 + y/f)^(f·t_i)
    D_mod = D_mac / (1 + y/f)
    Convexity = Σ t_i·(t_i + 1/f)·PV_i / (P·(1 + y/f)^2)
    DV01 = D_mod · P · 1e-4
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "coupon_times",
    "cash_flows",
    "price_from_yield",
    "yield_from_price",
    "macaulay_duration",
    "modified_duration",
    "convexity",
    "dv01",
    "accrued_interest",
    "current_yield",
    "total_return",
]


def coupon_times(maturity: float, frequency: int = 1) -> np.ndarray:
    """Coupon times in years, assuming settlement on a coupon date."""

    if maturity <= 0:
        return np.array([], dtype=float)
    if frequency <= 0:
        raise ValueError("frequency must be positive")
    periods = int(round(maturity * frequency))
    if periods <= 0:
        # Less than half a coupon period left: treat the final cash flow as a
        # single payment at maturity rather than dropping it.
        return np.array([maturity], dtype=float)
    return np.arange(1, periods + 1, dtype=float) / frequency


def cash_flows(
    coupon_rate: float,
    maturity: float,
    frequency: int = 1,
    face: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(times, amounts)`` for a fixed-rate bond."""

    times = coupon_times(maturity, frequency)
    if times.size == 0:
        return times, np.array([face], dtype=float)
    amounts = np.full(times.shape, coupon_rate * face / frequency, dtype=float)
    amounts[-1] += face
    return times, amounts


def price_from_yield(
    ytm: float,
    coupon_rate: float,
    maturity: float,
    frequency: int = 1,
    face: float = 100.0,
) -> float:
    """Full price from yield to maturity."""

    times, amounts = cash_flows(coupon_rate, maturity, frequency, face)
    if times.size == 0:
        return float(face)
    base = 1.0 + ytm / frequency
    if base <= 0:
        raise ValueError("yield is below the compounding floor")
    return float(np.sum(amounts / base ** (frequency * times)))


def yield_from_price(
    price: float,
    coupon_rate: float,
    maturity: float,
    frequency: int = 1,
    face: float = 100.0,
) -> float:
    """Solve for yield to maturity from a full price."""

    if price <= 0:
        raise ValueError("price must be positive")
    if maturity <= 0:
        raise ValueError("maturity must be positive")

    def objective(y: float) -> float:
        return price_from_yield(y, coupon_rate, maturity, frequency, face) - price

    low = -0.999 * frequency + 1e-9
    high = 1.0
    f_low, f_high = objective(low), objective(high)
    if f_low * f_high > 0:
        raise ValueError("price is outside the solvable yield range")
    return float(brentq(objective, low, high, maxiter=200, xtol=1e-12))


def macaulay_duration(
    ytm: float,
    coupon_rate: float,
    maturity: float,
    frequency: int = 1,
    face: float = 100.0,
) -> float:
    times, amounts = cash_flows(coupon_rate, maturity, frequency, face)
    if times.size == 0:
        return 0.0
    pv = amounts / (1.0 + ytm / frequency) ** (frequency * times)
    price = pv.sum()
    return float((times * pv).sum() / price)


def modified_duration(
    ytm: float,
    coupon_rate: float,
    maturity: float,
    frequency: int = 1,
    face: float = 100.0,
) -> float:
    return macaulay_duration(ytm, coupon_rate, maturity, frequency, face) / (1.0 + ytm / frequency)


def convexity(
    ytm: float,
    coupon_rate: float,
    maturity: float,
    frequency: int = 1,
    face: float = 100.0,
) -> float:
    times, amounts = cash_flows(coupon_rate, maturity, frequency, face)
    if times.size == 0:
        return 0.0
    base = 1.0 + ytm / frequency
    pv = amounts / base ** (frequency * times)
    price = pv.sum()
    return float((times * (times + 1.0 / frequency) * pv).sum() / (price * base**2))


def dv01(
    ytm: float,
    coupon_rate: float,
    maturity: float,
    frequency: int = 1,
    face: float = 100.0,
) -> float:
    """Price change for a one-basis-point yield increase."""

    price = price_from_yield(ytm, coupon_rate, maturity, frequency, face)
    return modified_duration(ytm, coupon_rate, maturity, frequency, face) * price * 1e-4


def accrued_interest(
    coupon_rate: float,
    frequency: int,
    days_since_coupon: float,
    days_in_period: float,
    face: float = 100.0,
) -> float:
    """Accrued interest using an explicit day-count fraction."""

    if days_in_period <= 0:
        raise ValueError("days_in_period must be positive")
    if not 0 <= days_since_coupon <= days_in_period:
        raise ValueError("days_since_coupon must be within the coupon period")
    return float(coupon_rate * face / frequency * days_since_coupon / days_in_period)


def current_yield(coupon_rate: float, clean_price: float, face: float = 100.0) -> float:
    if clean_price <= 0:
        raise ValueError("clean_price must be positive")
    return float(coupon_rate * face / clean_price)


def total_return(
    dirty_price_start: float,
    dirty_price_end: float,
    coupons_received: float = 0.0,
) -> float:
    """Holding-period total return from dirty prices plus coupon cash flows."""

    if dirty_price_start <= 0:
        raise ValueError("dirty_price_start must be positive")
    return float((dirty_price_end + coupons_received - dirty_price_start) / dirty_price_start)
