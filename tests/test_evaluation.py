from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bondfactor.evaluation.cross_section import build_price_panel, evaluate_cross_section
from bondfactor.evaluation.multiple_testing import benjamini_hochberg, benjamini_hochberg_qvalues
from bondfactor.evaluation.time_series import (
    hit_rate,
    newey_west_tstat,
    summarize_time_series,
    ts_ic,
)


def test_build_price_panel() -> None:
    returns = pd.DataFrame(
        {"A": [0.1, 0.0], "B": [0.0, 0.2]},
        index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
    )
    panel = build_price_panel(returns)
    assert set(panel.columns) == {"date", "asset", "price"}
    a = panel[panel["asset"].eq("A")]["price"].tolist()
    b = panel[panel["asset"].eq("B")]["price"].tolist()
    np.testing.assert_allclose(a, [1.1, 1.1])
    np.testing.assert_allclose(b, [1.0, 1.2])


def test_ts_ic_and_hit_rate() -> None:
    rng = np.random.default_rng(5)
    forward = pd.Series(rng.normal(size=200))
    signal = forward * 2.0
    assert ts_ic(signal, forward) == pytest.approx(1.0, abs=1e-10)
    assert ts_ic(-signal, forward) == pytest.approx(-1.0, abs=1e-10)
    assert hit_rate(signal, forward) == pytest.approx(1.0)


def test_newey_west_tstat() -> None:
    rng = np.random.default_rng(7)
    positive = pd.Series(0.01 + rng.normal(scale=0.001, size=300))
    t_stat = newey_west_tstat(positive)
    assert t_stat > 5
    assert np.isnan(newey_west_tstat(pd.Series([0.0, 0.0])))


def test_summarize_time_series_keys() -> None:
    rng = np.random.default_rng(13)
    forward = pd.Series(rng.normal(size=300))
    summary = summarize_time_series(forward, forward, window=60)
    assert summary.ic == pytest.approx(1.0, abs=1e-10)
    assert set(summary.to_dict()) == {"ic", "ic_tstat", "hit_rate", "n_obs"}


def test_benjamini_hochberg() -> None:
    p_values = pd.Series([0.001, 0.01, 0.02, 0.5])
    result = benjamini_hochberg(p_values, alpha=0.05)
    assert result["reject"].sum() >= 1
    assert result["p_value"].is_monotonic_increasing


def test_evaluate_cross_section_detects_signal() -> None:
    rng = np.random.default_rng(21)
    dates = pd.bdate_range("2025-01-02", periods=60)
    assets = [f"CB{i:03d}" for i in range(30)]
    prices = pd.Series(100.0, index=assets)
    factor_rows, price_rows = [], []
    for date in dates:
        scores = rng.normal(size=len(assets))
        factor_rows.extend({"date": date, "asset": asset, "factor": score} for asset, score in zip(assets, scores, strict=True))
        price_rows.extend({"date": date, "asset": asset, "price": price} for asset, price in zip(assets, prices, strict=True))
        prices = prices * (1 + 0.002 * scores + rng.normal(scale=0.003, size=len(assets)))

    result = evaluate_cross_section(
        pd.DataFrame(factor_rows),
        pd.DataFrame(price_rows),
        periods=(1, 5),
        quantiles=5,
        min_assets=10,
    )
    assert result.ic["1D"] > 0.1
    assert result.ic_t_stat["1D"] > 2


def test_benjamini_hochberg_qvalues_are_monotone_and_aligned() -> None:
    p_values = pd.Series([0.01, 0.04, 0.03, 0.20], index=["a", "b", "c", "d"])
    q_values = benjamini_hochberg_qvalues(p_values)

    assert list(q_values.index) == list(p_values.index)
    assert (q_values >= p_values).all()
    assert (q_values <= 1.0).all()
    # The smallest p-value is the strongest signal and must survive at alpha=0.1.
    assert q_values.loc["a"] <= 0.10

    table = benjamini_hochberg(p_values, alpha=0.10)
    assert set(table.index[table["reject"]]) == set(q_values.index[q_values <= 0.10])
