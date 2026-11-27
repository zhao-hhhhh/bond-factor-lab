from __future__ import annotations

import numpy as np
import pandas as pd

from bondfactor.data.curves import curve_tenors, pivot_curve, resolve_curve_name
from bondfactor.factors.curve import (
    carry_roll_factor,
    curve_curvature,
    curve_level,
    curve_slope,
    interpolate_curve,
)


def test_pivot_curve(curves_daily: pd.DataFrame) -> None:
    wide = pivot_curve(curves_daily, "国债")
    assert wide.shape[0] == curves_daily["date"].nunique()
    assert list(wide.columns) == sorted(wide.columns)
    assert curve_tenors(curves_daily, "国债") == list(wide.columns)


def test_resolve_curve_name(curves_daily: pd.DataFrame) -> None:
    available = curves_daily["curve_name"].unique()
    assert resolve_curve_name("国债", available) == "中债国债收益率曲线"
    assert resolve_curve_name("MTN", available) == "中债中短期票据收益率曲线(AAA)"


def test_interpolation_exact() -> None:
    tenors = np.array([1.0, 3.0, 5.0, 10.0])
    yields = np.array([1.5, 1.8, 2.0, 2.2])
    np.testing.assert_allclose(interpolate_curve(tenors, yields, tenors), yields)


def test_curve_factors_are_finite(curves_daily: pd.DataFrame) -> None:
    carry = carry_roll_factor(curves_daily, tenor=10.0)
    slope = curve_slope(curves_daily)
    curvature = curve_curvature(curves_daily)
    level = curve_level(curves_daily)
    for frame in (carry, slope, curvature, level):
        assert not frame.empty
        assert frame["value"].notna().all()
        assert set(frame.columns) == {"date", "asset", "asset_type", "factor", "value"}

    # 10Y-2Y slope should be positive in the synthetic upward-sloping sample.
    assert (slope["value"] > 0).all()
    # Carry/roll-down should be positive in an upward-sloping curve.
    assert (carry["value"] > 0).all()
