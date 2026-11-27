from __future__ import annotations

import pytest

from bondfactor.instruments.specs import SPECS, deliverable_maturity_ok, get_spec


def test_contract_multipliers() -> None:
    assert get_spec("TS").multiplier == 20_000
    assert get_spec("TF").multiplier == 10_000
    assert get_spec("T").multiplier == 10_000
    assert get_spec("TL").multiplier == 10_000


def test_face_value_and_notional_coupon() -> None:
    assert get_spec("TS").face_value == 2_000_000
    for product in ("TF", "T", "TL"):
        assert get_spec(product).face_value == 1_000_000
    assert all(spec.notional_coupon == 0.03 for spec in SPECS.values())


def test_deliverable_windows() -> None:
    assert deliverable_maturity_ok("TS", 1.6)
    assert not deliverable_maturity_ok("TS", 2.5)
    assert deliverable_maturity_ok("TF", 4.5)
    assert not deliverable_maturity_ok("TF", 3.9)
    assert deliverable_maturity_ok("T", 7.0)
    assert deliverable_maturity_ok("TL", 26.0)
    assert not deliverable_maturity_ok("TL", 24.0)


def test_unknown_product_raises() -> None:
    with pytest.raises(KeyError):
        get_spec("XX")
