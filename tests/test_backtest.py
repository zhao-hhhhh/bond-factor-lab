from __future__ import annotations

import numpy as np
import pandas as pd

from bondfactor.backtest.engine import BacktestConfig, run_weight_backtest
from bondfactor.backtest.report import max_drawdown, performance_summary


def _panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range("2025-01-02", periods=20)
    rng = np.random.default_rng(3)
    returns = pd.DataFrame(rng.normal(0.0005, 0.005, size=(20, 3)), index=dates, columns=list("ABC"))
    weights = pd.DataFrame(1 / 3, index=dates, columns=list("ABC"))
    return returns, weights


def test_zero_weights_produce_flat_nav() -> None:
    returns, weights = _panel()
    result = run_weight_backtest(returns, weights * 0.0)
    assert result.nav.iloc[-1] == 1.0
    assert result.returns.abs().sum() == 0.0


def test_costs_reduce_returns() -> None:
    returns, weights = _panel()
    low = run_weight_backtest(returns, weights, BacktestConfig(cost_bp=1.0))
    high = run_weight_backtest(returns, weights, BacktestConfig(cost_bp=50.0))
    assert high.nav.iloc[-1] < low.nav.iloc[-1]
    assert high.stats["total_cost"] > low.stats["total_cost"]


def test_execution_lag_prevents_same_day_lookahead() -> None:
    dates = pd.bdate_range("2025-01-02", periods=3)
    returns = pd.DataFrame({"A": [0.10, 0.0, 0.0]}, index=dates)
    weights = pd.DataFrame({"A": [1.0, 0.0, 0.0]}, index=dates)
    result = run_weight_backtest(returns, weights, BacktestConfig(cost_bp=0.0, execution_lag=1))
    assert result.returns.iloc[0] == 0.0
    assert result.returns.iloc[1] == 0.0  # weight from day 0 earns day 1, which is zero


def test_performance_summary() -> None:
    returns = pd.Series([0.01, -0.005, 0.002, 0.0])
    stats = performance_summary(returns, periods_per_year=252)
    assert stats["n_periods"] == 4
    assert np.isfinite(stats["annualized_return"])
    assert max_drawdown(returns) <= 0
