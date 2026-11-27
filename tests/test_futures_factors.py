from __future__ import annotations

import numpy as np
import pandas as pd

from bondfactor.evaluation.time_series import evaluate_factor_long
from bondfactor.factors.context import FactorContext
from bondfactor.factors.futures_ts import (
    amihud_illiquidity,
    momentum_20,
    months_to_expiry,
    near_far_roll_yield,
    open_interest_momentum,
    roll_yield,
    volume_ratio,
)

PRODUCTS = {"TS": 101.0, "TF": 102.0, "T": 103.0, "TL": 104.0}
CONTRACTS = {(2023, 3): 0, (2023, 6): 1, (2023, 9): 2, (2023, 12): 3}


def _synthetic_futures(days: int = 300) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-03", periods=days)
    rows = []
    for product, base in PRODUCTS.items():
        for (year, month), rank in CONTRACTS.items():
            contract = f"{product}{year % 100:02d}{month:02d}"
            # Near contracts trade above deferred ones (backwardation).
            path = base + 0.5 * np.sin(np.arange(days) / 30.0) - 0.3 * rank
            for index, date in enumerate(dates):
                rows.append(
                    {
                        "date": date,
                        "product": product,
                        "contract": contract,
                        "open": path[index] - 0.02,
                        "high": path[index] + 0.05,
                        "low": path[index] - 0.05,
                        "close": path[index],
                        "volume": 1000.0 + 10.0 * rank + index % 7,
                        "open_interest": 5000.0 - 500.0 * rank + index,
                        "turnover": np.nan,
                        "settle": path[index],
                        "pre_settle": np.nan,
                        "source": "test",
                    }
                )
    return pd.DataFrame(rows)


def _context() -> FactorContext:
    return FactorContext(futures_daily=_synthetic_futures(), params={"products": tuple(PRODUCTS)})


def test_months_to_expiry() -> None:
    assert months_to_expiry("T2512") == 2025 + 11 / 12
    assert months_to_expiry("TL2603") == 2026 + 2 / 12


def test_near_far_roll_yield_positive_in_backwardation() -> None:
    wide = pd.DataFrame(
        {
            "T2303": [101.0, 101.1],
            "T2306": [100.7, 100.8],
            "T2309": [100.4, 100.5],
        },
        index=pd.to_datetime(["2023-01-03", "2023-01-04"]),
    )
    roll = near_far_roll_yield(wide)
    assert len(roll) == 2
    assert (roll > 0).all()


def test_roll_yield_factor_shape() -> None:
    ctx = _context()
    frame = roll_yield(ctx)
    assert set(frame["asset"]) == set(PRODUCTS)
    assert frame["factor"].unique().tolist() == ["fut_roll_yield"]
    assert frame["value"].notna().all()


def test_momentum_matches_price_ratio() -> None:
    ctx = _context()
    frame = momentum_20(ctx)
    series = frame[frame["asset"].eq("T")].set_index("date")["value"]
    prices = ctx.continuous("T").set_index("date")["adj_price"]
    date = series.index[-1]
    expected = prices.loc[date] / prices.shift(20).loc[date] - 1.0
    assert abs(series.loc[date] - expected) < 1e-12


def test_positioning_and_liquidity_factors_are_finite() -> None:
    ctx = _context()
    for function in (open_interest_momentum, volume_ratio, amihud_illiquidity):
        frame = function(ctx)
        assert not frame.empty
        assert frame["value"].notna().sum() > 0


def test_continuous_is_memoized() -> None:
    ctx = _context()
    first = ctx.continuous("T")
    second = ctx.continuous("T")
    assert first is second


def test_evaluate_factor_long_on_futures_panel() -> None:
    ctx = _context()
    prices = ctx.continuous_panel()
    table = evaluate_factor_long(roll_yield(ctx), prices, horizons=(1, 5))
    assert not table.empty
    assert set(table["asset"]) == set(PRODUCTS)
    assert table["horizon"].unique().tolist() == [1, 5]
