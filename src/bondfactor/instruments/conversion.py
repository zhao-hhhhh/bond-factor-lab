"""Treasury-futures conversion factors, invoice prices and basis analytics.

CFFEX conversion-factor formula (notional coupon ``r``, coupon frequency ``f``,
coupon rate ``c``, ``x`` years from the delivery-month first day to the next
coupon, ``n`` remaining coupons)::

    CF = 1/(1+r/f)^(x·f) · [c/f + c/r + (1 − c/r)/(1+r/f)^(n−1)]
         − c/f · (1 − x·f)

Definitions
-----------
- Basis = clean price − futures price × CF
- Carry = coupon accrual − repo funding cost
- Net basis = basis − carry
- IRR = annualized return from buying the bond and delivering it
"""

from __future__ import annotations

import pandas as pd
from dateutil.relativedelta import relativedelta

from bondfactor.instruments.specs import deliverable_maturity_ok

__all__ = [
    "coupon_dates",
    "conversion_factor",
    "invoice_price",
    "basis",
    "carry",
    "net_basis",
    "irr",
    "remaining_years",
    "deliverable_bonds",
]


def coupon_dates(
    maturity_date: str | pd.Timestamp,
    frequency: int = 1,
    *,
    start_date: str | pd.Timestamp | None = None,
    max_periods: int = 200,
) -> list[pd.Timestamp]:
    """Coupon dates from (approximately) issue to maturity, ascending."""

    if frequency <= 0:
        raise ValueError("frequency must be positive")
    maturity = pd.Timestamp(maturity_date).normalize()
    months = 12 // frequency
    floor = pd.Timestamp(start_date).normalize() if start_date is not None else maturity - pd.DateOffset(years=50)

    dates: list[pd.Timestamp] = []
    current = maturity
    for _ in range(max_periods):
        if current <= floor:
            break
        dates.append(current)
        current = current - relativedelta(months=months)
    dates.reverse()
    return dates


def conversion_factor(
    coupon_rate: float,
    frequency: int,
    maturity_date: str | pd.Timestamp,
    delivery_date: str | pd.Timestamp,
    *,
    notional_coupon: float = 0.03,
) -> float:
    """CFFEX conversion factor for one deliverable bond and one contract."""

    delivery = pd.Timestamp(delivery_date).normalize()
    first_day = delivery.replace(day=1)
    dates = coupon_dates(maturity_date, frequency, start_date=first_day)
    future_coupons = [date for date in dates if date > first_day]
    if not future_coupons:
        raise ValueError("bond matures on or before the delivery month")

    n = len(future_coupons)
    x = (future_coupons[0] - first_day).days / 365.0
    c = float(coupon_rate)
    r = float(notional_coupon)
    f = int(frequency)

    discount = 1.0 / (1.0 + r / f) ** (x * f)
    factor = discount * (c / f + c / r + (1.0 - c / r) / (1.0 + r / f) ** (n - 1))
    factor -= c / f * (1.0 - x * f)
    return float(factor)


def invoice_price(futures_price: float, conversion_factor: float, accrued_interest: float) -> float:
    """Delivery invoice price per 100 face value."""

    return float(futures_price * conversion_factor + accrued_interest)


def basis(clean_price: float, futures_price: float, conversion_factor: float) -> float:
    """Gross basis per 100 face value."""

    return float(clean_price - futures_price * conversion_factor)


def carry(
    accrued_interest_start: float,
    accrued_interest_end: float,
    dirty_price: float,
    repo_rate: float,
    days: float,
) -> float:
    """Carry over the holding period: coupon accrual minus repo funding cost.

    ``repo_rate`` is a decimal annual rate (e.g. ``0.018``).
    """

    if days < 0:
        raise ValueError("days must be non-negative")
    accrual = accrued_interest_end - accrued_interest_start
    funding = dirty_price * repo_rate * days / 365.0
    return float(accrual - funding)


def net_basis(gross_basis: float, carry_value: float) -> float:
    return float(gross_basis - carry_value)


def irr(
    futures_price: float,
    conversion_factor: float,
    accrued_interest_delivery: float,
    dirty_price: float,
    days: float,
) -> float:
    """Implied repo rate from buying the bond and delivering it."""

    if days <= 0:
        raise ValueError("days must be positive")
    if dirty_price <= 0:
        raise ValueError("dirty_price must be positive")
    invoice = invoice_price(futures_price, conversion_factor, accrued_interest_delivery)
    return float((invoice - dirty_price) / dirty_price * 365.0 / days)


def remaining_years(maturity_date: str | pd.Timestamp, asof: str | pd.Timestamp) -> float:
    """Remaining maturity in years (ACT/365.25)."""

    delta = pd.Timestamp(maturity_date).normalize() - pd.Timestamp(asof).normalize()
    return float(delta.days / 365.25)


def deliverable_bonds(
    static: pd.DataFrame,
    product: str,
    delivery_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Filter a static bond table to deliverable government bonds.

    Requires ``maturity_date``; optionally uses ``issue_date`` to enforce the
    issuance-term cap (TS ≤ 5y, TF ≤ 7y, T ≤ 10y, TL ≤ 30y). The result adds a
    ``remaining_years`` column measured at the delivery-month first day.
    """

    if static.empty or "maturity_date" not in static.columns:
        return static.iloc[0:0].copy()

    first_day = pd.Timestamp(delivery_date).normalize().replace(day=1)
    df = static.copy()
    if "bond_type" in df.columns:
        df = df[df["bond_type"].astype(str).str.contains("国债", na=False)]

    df["remaining_years"] = df["maturity_date"].apply(
        lambda value: remaining_years(value, first_day) if pd.notna(value) else float("nan")
    )
    df = df.dropna(subset=["remaining_years"])
    df = df[df["remaining_years"].apply(lambda years: deliverable_maturity_ok(product, years))]

    issue_cap = {"TS": 5.0, "TF": 7.0, "T": 10.0, "TL": 30.0}.get(product.upper())
    if issue_cap is not None and "issue_date" in df.columns:
        issue_term = (
            pd.to_datetime(df["maturity_date"]) - pd.to_datetime(df["issue_date"])
        ).dt.days / 365.25
        df = df[issue_term.isna() | (issue_term <= issue_cap)]

    return df.reset_index(drop=True)
