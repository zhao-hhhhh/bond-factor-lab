"""Curve factors: carry/roll-down, level, slope and curvature.

All factors are computed from the ChinaBond curve panel and returned in the
canonical long format ``date, asset, asset_type, factor, value``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from bondfactor.data.curves import pivot_curve
from bondfactor.factors.registry import register
from bondfactor.instruments.bond import modified_duration
from bondfactor.utils.types import Panel

__all__ = [
    "carry_roll_factor",
    "curve_level",
    "curve_slope",
    "curve_curvature",
    "interpolate_curve",
]

FACTOR_COLUMNS = ["date", "asset", "asset_type", "factor", "value"]


def interpolate_curve(tenors: np.ndarray, yields: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Shape-preserving (PCHIP) interpolation of a yield curve."""

    tenors = np.asarray(tenors, dtype=float)
    yields = np.asarray(yields, dtype=float)
    valid = np.isfinite(tenors) & np.isfinite(yields)
    tenors, yields = tenors[valid], yields[valid]
    if len(tenors) < 2:
        raise ValueError("need at least two curve points")
    order = np.argsort(tenors)
    return PchipInterpolator(tenors[order], yields[order], extrapolate=True)(targets)


def _wide_row(wide: pd.DataFrame, date: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    row = wide.loc[date]
    tenors = np.asarray([float(column) for column in wide.columns], dtype=float)
    yields = row.to_numpy(dtype=float)
    return tenors, yields


def carry_roll_factor(
    curves: Panel,
    *,
    tenor: float = 10.0,
    horizon_months: int = 3,
    curve_name: str = "国债",
    frequency: int = 1,
    annualize: bool = True,
) -> pd.DataFrame:
    """Expected annualized carry + roll-down return for one tenor.

    ``carry ≈ y(T)·h``; ``roll ≈ −D_mod·[y(T−h) − y(T)]``. Yields are decimals.
    """

    wide = pivot_curve(curves, curve_name)
    horizon = horizon_months / 12.0
    rows: list[dict[str, object]] = []

    for date in wide.index:
        tenors, yields = _wide_row(wide, date)
        valid = np.isfinite(yields)
        if valid.sum() < 2:
            continue
        tenors_valid, yields_valid = tenors[valid], yields[valid]
        if tenor > tenors_valid.max():
            continue
        target = np.array([tenor, tenor - horizon])
        interpolated = interpolate_curve(tenors_valid, yields_valid, target)
        # ChinaBond curves are stored in percent; convert to decimals.
        y_now, y_roll = interpolated[0] / 100.0, interpolated[1] / 100.0
        if not (np.isfinite(y_now) and np.isfinite(y_roll)):
            continue
        duration = modified_duration(
            ytm=y_now,
            coupon_rate=y_now,
            maturity=tenor,
            frequency=frequency,
        )
        carry = y_now * horizon
        roll = -duration * (y_roll - y_now)
        total = carry + roll
        value = total / horizon if annualize else total
        rows.append(
            {
                "date": date,
                "asset": f"{tenor:g}Y",
                "asset_type": "tenor",
                "factor": f"carry_roll_{tenor:g}y",
                "value": float(value),
            }
        )

    return pd.DataFrame(rows, columns=FACTOR_COLUMNS)


def curve_level(curves: Panel, *, curve_name: str = "国债", tenors: tuple[float, ...] = (1.0, 3.0, 5.0, 7.0, 10.0)) -> pd.DataFrame:
    """Average yield across key tenors (decimal), a simple level proxy."""

    wide = pivot_curve(curves, curve_name)
    available = [tenor for tenor in tenors if tenor in wide.columns]
    if not available:
        raise ValueError("none of the requested tenors are available")
    values = wide[available].mean(axis=1) / 100.0
    return pd.DataFrame(
        {
            "date": values.index,
            "asset": "level",
            "asset_type": "tenor",
            "factor": "curve_level",
            "value": values.to_numpy(),
        }
    )


def _spread_at(wide: pd.DataFrame, long_tenor: float, short_tenor: float) -> pd.Series:
    out = []
    for date in wide.index:
        tenors, yields = _wide_row(wide, date)
        valid = np.isfinite(yields)
        if valid.sum() < 2:
            out.append(np.nan)
            continue
        values = interpolate_curve(
            tenors[valid],
            yields[valid],
            np.array([long_tenor, short_tenor]),
        )
        out.append(values[0] - values[1])
    return pd.Series(out, index=wide.index)


def curve_slope(curves: Panel, *, long_tenor: float = 10.0, short_tenor: float = 2.0, curve_name: str = "国债") -> pd.DataFrame:
    wide = pivot_curve(curves, curve_name)
    spread = _spread_at(wide, long_tenor, short_tenor) / 100.0
    return pd.DataFrame(
        {
            "date": spread.index,
            "asset": f"{long_tenor:g}Y-{short_tenor:g}Y",
            "asset_type": "spread",
            "factor": "curve_slope",
            "value": spread.to_numpy(),
        }
    )


def curve_curvature(curves: Panel, *, curve_name: str = "国债") -> pd.DataFrame:
    """Butterfly ``2·y(5Y) − y(2Y) − y(10Y)`` (decimal)."""

    wide = pivot_curve(curves, curve_name)
    values = []
    for date in wide.index:
        tenors, yields = _wide_row(wide, date)
        valid = np.isfinite(yields)
        if valid.sum() < 2:
            values.append(np.nan)
            continue
        mid, short, long = interpolate_curve(
            tenors[valid],
            yields[valid],
            np.array([5.0, 2.0, 10.0]),
        )
        values.append((2.0 * mid - short - long) / 100.0)
    series = pd.Series(values, index=wide.index)
    return pd.DataFrame(
        {
            "date": series.index,
            "asset": "2s5s10s",
            "asset_type": "spread",
            "factor": "curve_curvature",
            "value": series.to_numpy(),
        }
    )


def _carry_roll_from_context(ctx, **params: object) -> pd.DataFrame:
    return carry_roll_factor(ctx.curves, **params)


def _curve_level_from_context(ctx, **params: object) -> pd.DataFrame:
    return curve_level(ctx.curves, **params)


def _curve_slope_from_context(ctx, **params: object) -> pd.DataFrame:
    return curve_slope(ctx.curves, **params)


def _curve_curvature_from_context(ctx, **params: object) -> pd.DataFrame:
    return curve_curvature(ctx.curves, **params)


register(
    name="carry_roll_10y",
    category="curve",
    description="10Y 国债 Carry + Roll-down 年化预期收益",
    direction=1,
    priority="P0",
    required_fields=("curves_daily",),
)(_carry_roll_from_context)

register(
    name="curve_level",
    category="curve",
    description="关键期限平均收益率（曲线水平）",
    direction=0,
    priority="P0",
    required_fields=("curves_daily",),
)(_curve_level_from_context)

register(
    name="curve_slope",
    category="curve",
    description="10Y-2Y 期限利差（曲线斜率）",
    direction=1,
    priority="P0",
    required_fields=("curves_daily",),
)(_curve_slope_from_context)

register(
    name="curve_curvature",
    category="curve",
    description="2×5Y−2Y−10Y 蝶式价差（曲线曲度）",
    direction=1,
    priority="P1",
    required_fields=("curves_daily",),
)(_curve_curvature_from_context)
