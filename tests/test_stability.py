from __future__ import annotations

import numpy as np
import pandas as pd

from bondfactor.evaluation.stability import period_ic, signal_decay, walk_forward_timing


def _frame(n: int = 900, *, predictive: bool = True) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(7)
    index = pd.bdate_range("2020-01-01", periods=n)
    signal = pd.Series(rng.normal(size=n), index=index)
    noise = rng.normal(scale=0.5, size=n)
    forward = pd.Series(1.0 * signal if predictive else 0.0, index=index) + noise
    return signal, forward


def test_period_ic_splits_by_year() -> None:
    signal, forward = _frame()
    table = period_ic(signal, forward, freq="Y")
    assert list(table.columns) == ["period", "ic", "n_obs"]
    assert table["period"].tolist() == ["2020", "2021", "2022", "2023"]
    assert table["n_obs"].sum() == len(signal)


def test_walk_forward_recovers_predictive_signal() -> None:
    signal, forward = _frame(predictive=True)
    result = walk_forward_timing(signal, forward, train=252, step=21)
    assert result["blocks"] > 10
    assert result["oos_tstat"] > 3
    assert result["direction_agreement"] > 0.8


def test_walk_forward_is_flat_on_noise() -> None:
    signal, forward = _frame(predictive=False)
    result = walk_forward_timing(signal, forward, train=252, step=21)
    assert abs(result["oos_tstat"]) < 3


def test_signal_decay_monotone_for_persistent_signal() -> None:
    index = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(3)
    prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, size=400))), index=index)
    signal = prices.pct_change(20)
    table = signal_decay(signal, prices, horizons=(1, 5, 20))
    assert table["horizon"].tolist() == [1, 5, 20]
    assert table["n_obs"].is_monotonic_decreasing
