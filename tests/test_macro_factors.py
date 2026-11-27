from __future__ import annotations

import numpy as np
import pandas as pd

from bondfactor.data.macro import RELEASE_LAG_DAYS, macro_wide
from bondfactor.evaluation.time_series import evaluate_factor_long
from bondfactor.factors.context import FactorContext
from bondfactor.factors.macro import (
    cpi_state,
    credit_impulse,
    credit_state,
    funding_state,
    growth_composite,
    inflation_surprise,
    m1_m2_gap,
    pmi_level,
    pmi_momentum,
    real_yield_10y,
    three_pillar,
)


def _monthly_panel(indicator: str, values: list[float], *, start: str = "2019-01-31") -> pd.DataFrame:
    periods = pd.date_range(start, periods=len(values), freq="ME")
    return pd.DataFrame(
        {
            "indicator": indicator,
            "period": periods.strftime("%Y-%m"),
            "release_date": periods + pd.Timedelta(days=RELEASE_LAG_DAYS.get(indicator, 9)),
            "value": values,
            "unit": "%",
            "source": "test",
        }
    )


def _panel() -> pd.DataFrame:
    months = 60
    pmi = [49.0 + 0.1 * i for i in range(months)]
    cpi = [1.5 + 0.02 * i for i in range(months)]
    ppi = [0.5 + 0.03 * i for i in range(months)]
    m2 = [9.0] * months
    m1 = [4.0 + 0.05 * i for i in range(months)]
    tsf = [15000.0 + 200.0 * i for i in range(months)]
    loans = [9000.0 + 120.0 * i for i in range(months)]
    iva = [5.0 + 0.05 * i for i in range(months)]
    return pd.concat(
        [
            _monthly_panel("pmi_mfg", pmi),
            _monthly_panel("cpi_yoy", cpi),
            _monthly_panel("ppi_yoy", ppi),
            _monthly_panel("m2_yoy", m2),
            _monthly_panel("m1_yoy", m1),
            _monthly_panel("tsf_increment", tsf),
            _monthly_panel("tsf_rmb_loan", loans),
            _monthly_panel("iva_yoy", iva),
        ],
        ignore_index=True,
    )


def _context() -> FactorContext:
    calendar = pd.bdate_range("2019-01-01", "2024-12-31")
    wide = macro_wide(_panel(), calendar)
    return FactorContext(macro=wide, params={"products": ("TS", "TF", "T", "TL")})


def test_macro_wide_is_point_in_time() -> None:
    panel = _monthly_panel("pmi_mfg", [49.0, 49.5, 50.0])
    calendar = pd.bdate_range("2019-01-01", "2019-04-30")
    wide = macro_wide(panel, calendar)

    first_release = panel["release_date"].iloc[0]
    assert wide.loc[wide.index < first_release, "pmi_mfg"].isna().all()

    release_day = first_release
    if release_day in wide.index:
        assert wide.loc[release_day, "pmi_mfg"] == 49.0


def test_macro_wide_respects_max_staleness() -> None:
    panel = _monthly_panel("pmi_mfg", [49.0])
    calendar = pd.bdate_range("2019-01-01", "2019-12-31")
    wide = macro_wide(panel, calendar, max_lag_days=60)
    stale = wide[wide.index > panel["release_date"].iloc[0] + pd.Timedelta(days=60)]
    assert stale["pmi_mfg"].isna().all()


def test_pmi_level_equals_centred_pmi() -> None:
    ctx = _context()
    signal = pmi_level(ctx)
    assert set(signal["asset"]) == {"TS", "TF", "T", "TL"}
    assert signal["value"].abs().max() <= 10.0  # values are PMI - 50

    date, value = signal.iloc[-1][["date", "value"]]
    assert value == ctx.macro.loc[date, "pmi_mfg"] - 50.0


def test_pmi_momentum_uses_three_months() -> None:
    ctx = _context()
    frame = pmi_momentum(ctx)
    signal = frame[frame["asset"].eq("T")].set_index("date")["value"]
    date = signal.index[-1]
    expected = ctx.macro.loc[date, "pmi_mfg"] - ctx.macro.shift(63).loc[date, "pmi_mfg"]
    assert signal.loc[date] == expected


def test_credit_impulse_and_composite_are_finite() -> None:
    ctx = _context()
    for function in (credit_impulse, growth_composite):
        frame = function(ctx)
        assert not frame.empty
        assert frame["value"].notna().any()
        assert set(frame.columns) == {"date", "asset", "asset_type", "factor", "value"}


def test_inflation_and_m1_m2_are_registered_shapes() -> None:
    ctx = _context()
    for function, name in ((inflation_surprise, "macro_inflation_surprise"), (m1_m2_gap, "macro_m1_m2_gap")):
        frame = function(ctx)
        assert not frame.empty
        assert frame["factor"].unique().tolist() == [name]


def test_evaluate_factor_long_recovers_direction() -> None:
    ctx = _context()
    factor = pmi_level(ctx)
    dates = pd.bdate_range("2019-01-01", "2024-12-31")
    # Construct prices that fall when the factor is high, so direction=-1 wins.
    level = factor[factor["asset"].eq("T")].set_index("date")["value"].reindex(dates).ffill().fillna(0.0)
    prices = pd.DataFrame({"T": 100.0 * np.exp(-0.01 * level.cumsum() / 100.0)}, index=dates)

    table = evaluate_factor_long(factor[factor["asset"].eq("T")], prices, horizons=(5,))
    assert not table.empty
    row = table.iloc[0]
    assert row["ic"] < 0  # raw factor is negatively related to forward returns
    assert row["timing_tstat"] > 0  # after applying direction=-1 the timing rule works


def test_real_yield_does_not_propagate_stale_curves() -> None:
    ctx = _context()
    curve_dates = ctx.macro.index[:30]
    ctx.curves = pd.DataFrame(
        {
            "date": curve_dates,
            "curve_name": "中债国债收益率曲线",
            "tenor_years": 10.0,
            "yield_pct": 2.5,
            "source": "test",
        }
    )

    frame = real_yield_10y(ctx)
    assert not frame.empty
    cutoff = curve_dates.max() + pd.Timedelta(days=7)
    assert frame["date"].max() <= cutoff
    # Values are yields in percent minus CPI in percent.
    last = frame["date"].max()
    expected = 2.5 - ctx.macro.loc[last, "cpi_yoy"]
    assert abs(frame[frame["date"].eq(last)]["value"].iloc[0] - expected) < 1e-9


def test_three_pillar_is_weighted_composite() -> None:
    ctx = _context()
    ctx.funding = pd.DataFrame(
        {
            "date": ctx.macro.index,
            "gc007": 2.0 + 0.3 * np.sin(np.arange(len(ctx.macro)) / 60.0),
            "shibor_on": 1.8,
            "shibor_3m": 2.4,
        }
    )

    credit = credit_state(ctx)
    inflation = cpi_state(ctx)
    funding = funding_state(ctx)
    pillar = three_pillar(ctx)

    def series(frame):
        return frame[frame["asset"].eq("TS")].set_index("date")["value"]

    expected = 0.5 * series(credit) + 0.25 * series(inflation) + 0.25 * series(funding)
    actual = series(pillar)
    joined = pd.DataFrame({"actual": actual, "expected": expected}).dropna()
    assert len(joined) > 100
    np.testing.assert_allclose(joined["actual"], joined["expected"], atol=1e-12)


def test_state_factors_are_bounded() -> None:
    ctx = _context()
    ctx.funding = pd.DataFrame(
        {
            "date": ctx.macro.index,
            "gc007": 2.0 + 0.3 * np.sin(np.arange(len(ctx.macro)) / 30.0),
            "shibor_on": 1.8,
            "shibor_3m": 2.4,
        }
    )
    for function in (credit_state, cpi_state, funding_state):
        frame = function(ctx)
        assert frame["value"].notna().any()
        assert frame["value"].abs().max() <= 3.0
