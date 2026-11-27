from __future__ import annotations

import numpy as np
import pandas as pd

from bondfactor.factors.momentum import yield_momentum
from bondfactor.utils.dates import asof_align


def test_asof_align_uses_only_past_values() -> None:
    calendar = pd.DatetimeIndex(pd.to_datetime(["2025-01-15", "2025-02-15", "2025-03-15"]))
    macro = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-01", "2025-02-01", "2025-03-01"]),
            "value": [1.0, 2.0, 3.0],
        }
    )
    aligned = asof_align(macro, calendar)
    assert aligned.loc[pd.Timestamp("2025-01-15"), "value"] == 1.0
    assert aligned.loc[pd.Timestamp("2025-02-15"), "value"] == 2.0
    assert aligned.loc[pd.Timestamp("2025-03-15"), "value"] == 3.0


def test_asof_align_drops_stale_values() -> None:
    calendar = pd.DatetimeIndex(pd.to_datetime(["2025-01-15", "2025-02-15"]))
    macro = pd.DataFrame({"date": pd.to_datetime(["2025-01-01"]), "value": [1.0]})
    aligned = asof_align(macro, calendar, max_lag_days=10)
    assert aligned["value"].isna().all()


def test_momentum_does_not_change_when_future_is_appended() -> None:
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2025-01-02", periods=30)
    bonds = ["A", "B", "C"]
    rows = []
    level = {bond: 2.0 for bond in bonds}
    for date in dates:
        for bond in bonds:
            level[bond] += rng.normal(scale=0.01)
            rows.append({"date": date, "bond_code": bond, "ytm": level[bond], "amount": 1e7})
    panel = pd.DataFrame(rows)

    cutoff = dates[20]
    full = yield_momentum(panel, window=5)
    truncated = yield_momentum(panel[panel["date"] <= cutoff], window=5)

    full_hist = full[full["date"] <= cutoff].reset_index(drop=True)
    trunc_hist = truncated.reset_index(drop=True)
    pd.testing.assert_frame_equal(full_hist, trunc_hist)


def test_returns_are_shifted_by_execution_lag() -> None:
    from bondfactor.backtest.engine import BacktestConfig, run_weight_backtest

    dates = pd.bdate_range("2025-01-02", periods=4)
    returns = pd.DataFrame({"A": [0.05, 0.0, 0.0, 0.0]}, index=dates)
    weights = pd.DataFrame({"A": [1.0, 0.0, 0.0, 0.0]}, index=dates)
    result = run_weight_backtest(returns, weights, BacktestConfig(cost_bp=0.0, execution_lag=1))
    assert result.returns.iloc[0] == 0.0
    assert result.returns.iloc[1] == 0.0
