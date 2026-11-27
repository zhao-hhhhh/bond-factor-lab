"""CFFEX treasury-futures contract specifications.

Values follow CFFEX contract rules. The TS minimum tick is reported as 0.005
in the main rule tables, while some broker notes quote 0.002; this is flagged
for an official-rule check in M0 and therefore isolated here.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FuturesSpec", "SPECS", "get_spec", "all_specs", "deliverable_maturity_ok"]


@dataclass(frozen=True)
class FuturesSpec:
    product: str
    name: str
    face_value: float
    multiplier: float
    tick_size: float
    margin_rate: float
    deliverable_min_years: float | None
    deliverable_max_years: float | None
    notional_coupon: float
    listing_date: str
    notes: str = ""


SPECS: dict[str, FuturesSpec] = {
    "TS": FuturesSpec(
        product="TS",
        name="2年期国债期货",
        face_value=2_000_000.0,
        multiplier=20_000.0,
        tick_size=0.005,
        margin_rate=0.005,
        deliverable_min_years=1.5,
        deliverable_max_years=2.25,
        notional_coupon=0.03,
        listing_date="2018-08-17",
        notes="最小变动价位部分资料记为 0.002，待中金所细则确认",
    ),
    "TF": FuturesSpec(
        product="TF",
        name="5年期国债期货",
        face_value=1_000_000.0,
        multiplier=10_000.0,
        tick_size=0.005,
        margin_rate=0.01,
        deliverable_min_years=4.0,
        deliverable_max_years=5.25,
        notional_coupon=0.03,
        listing_date="2013-09-06",
    ),
    "T": FuturesSpec(
        product="T",
        name="10年期国债期货",
        face_value=1_000_000.0,
        multiplier=10_000.0,
        tick_size=0.005,
        margin_rate=0.02,
        deliverable_min_years=6.5,
        deliverable_max_years=None,
        notional_coupon=0.03,
        listing_date="2015-03-20",
    ),
    "TL": FuturesSpec(
        product="TL",
        name="30年期国债期货",
        face_value=1_000_000.0,
        multiplier=10_000.0,
        tick_size=0.01,
        margin_rate=0.035,
        deliverable_min_years=25.0,
        deliverable_max_years=None,
        notional_coupon=0.03,
        listing_date="2023-04-21",
    ),
}


def get_spec(product: str) -> FuturesSpec:
    try:
        return SPECS[product.upper()]
    except KeyError as exc:
        raise KeyError(f"unknown treasury futures product: {product!r}") from exc


def all_specs() -> list[FuturesSpec]:
    return list(SPECS.values())


def deliverable_maturity_ok(product: str, remaining_years: float) -> bool:
    """Check the remaining-maturity window at the delivery-month first day."""

    spec = get_spec(product)
    if remaining_years < spec.deliverable_min_years:
        return False
    return spec.deliverable_max_years is None or remaining_years <= spec.deliverable_max_years
