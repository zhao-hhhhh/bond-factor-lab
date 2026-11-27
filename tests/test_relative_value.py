from __future__ import annotations

import numpy as np
import pandas as pd

from bondfactor.factors import relative_value as rv
from bondfactor.factors.context import FactorContext

PRODUCTS = {"TS": 101.0, "TF": 102.0, "T": 103.0, "TL": 104.0}
CONTRACTS = [(2024, 3), (2024, 6), (2024, 9)]


def _futures() -> pd.DataFrame:
    dates = pd.bdate_range("2023-12-01", periods=120)
    rows = []
    for product, base in PRODUCTS.items():
        for rank, (year, month) in enumerate(CONTRACTS):
            contract = f"{product}{year % 100:02d}{month:02d}"
            for index, date in enumerate(dates):
                rows.append(
                    {
                        "date": date,
                        "product": product,
                        "contract": contract,
                        "open": base - 0.3 * rank,
                        "high": base - 0.3 * rank + 0.1,
                        "low": base - 0.3 * rank - 0.1,
                        "close": base - 0.3 * rank + 0.01 * np.sin(index / 10.0),
                        "volume": 1000.0,
                        "open_interest": 5000.0 - 1000.0 * rank,
                        "turnover": np.nan,
                        "settle": np.nan,
                        "pre_settle": np.nan,
                        "source": "test",
                    }
                )
    return pd.DataFrame(rows)


def _context() -> FactorContext:
    funding = pd.DataFrame(
        {
            "date": pd.bdate_range("2023-12-01", periods=120),
            "gc007": 2.0,
            "shibor_on": 1.8,
            "shibor_3m": 2.4,
        }
    )
    return FactorContext(
        futures_daily=_futures(),
        funding=funding,
        params={"products": tuple(PRODUCTS)},
    )


def test_calendar_pairs_picks_two_most_liquid_ordered_by_expiry() -> None:
    ctx = _context()
    pairs = rv.calendar_pairs(ctx, "T")
    assert not pairs.empty
    assert (pairs["near_contract"] == "T2403").all()
    assert (pairs["far_contract"] == "T2406").all()
    assert (pairs["near_px"] > pairs["far_px"]).all()


def test_calendar_carry_is_implied_minus_funding() -> None:
    ctx = _context()
    frame = rv.calendar_carry(ctx).set_index("asset")
    pairs = rv.calendar_pairs(ctx, "T")
    days = (pairs["far_expiry"] - pairs["near_expiry"]) * 365.25
    implied = (pairs["far_px"] / pairs["near_px"] - 1.0) * 365.25 / days * 100.0
    expected = (implied - 2.0).iloc[-1]
    assert abs(frame.loc["T", "value"].iloc[-1] - expected) < 1e-9


def test_spread_panel_columns_and_positivity() -> None:
    ctx = _context()
    panel = rv.spread_panel(ctx)
    assert {"TS", "TF", "T", "TL", "T-TF", "T-TL", "2TF-T-TS"} <= set(panel.columns)
    assert (panel > 0).all().all()


def test_mean_reversion_factors_are_finite() -> None:
    ctx = _context()
    calendar = rv.calendar_mean_reversion(ctx)
    pairs = rv.pair_mean_reversion(ctx)
    assert calendar["value"].notna().any()
    assert set(pairs["asset"]) == {"T-TF", "T-TL", "2TF-T-TS"}
    assert pairs["value"].abs().max() < 10
