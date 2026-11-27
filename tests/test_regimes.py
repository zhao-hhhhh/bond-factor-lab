from __future__ import annotations

import numpy as np
import pandas as pd

from bondfactor.evaluation.regimes import REGIME_ORDER, bond_regime, ic_by_regime, regime_summary


def _yield_series() -> pd.Series:
    index = pd.bdate_range("2020-01-01", periods=300)
    values = np.concatenate(
        [
            3.0 - np.linspace(0, 0.3, 100),  # bull: yields fall
            2.7 + np.linspace(0, 0.3, 100),  # bear: yields rise
            np.full(100, 3.0),               # range
        ]
    )
    return pd.Series(values, index=index)


def test_bond_regime_labels() -> None:
    y10 = _yield_series()
    regimes = bond_regime(y10, window=60, threshold_bp=10)
    assert set(regimes.dropna().unique()) <= set(REGIME_ORDER)
    # After a 30bp fall over 60 days the label must be bull.
    assert regimes.iloc[99] == "bull"
    assert regimes.iloc[199] == "bear"


def test_ic_by_regime_has_all_rows() -> None:
    y10 = _yield_series()
    regimes = bond_regime(y10)
    rng = np.random.default_rng(0)
    signal = pd.Series(rng.normal(size=len(y10)), index=y10.index)
    forward = signal * 0.1 + rng.normal(scale=0.5, size=len(y10))

    table = ic_by_regime(signal, forward, regimes)
    assert list(table["regime"]) == list(REGIME_ORDER)
    assert table["n_obs"].sum() <= len(y10)
    assert table["ic"].notna().any()
    assert abs(table["share"].sum() - 1.0) < 0.5  # share is of non-NaN labels


def test_regime_summary_counts() -> None:
    regimes = bond_regime(_yield_series())
    summary = regime_summary(regimes)
    assert summary["days"].sum() == regimes.notna().sum()
    assert summary["share"].sum() <= 1.0
