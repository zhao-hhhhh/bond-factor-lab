"""Canonical long-format helpers for factor panels.

Every factor in this package returns the same tidy frame::

    date, asset, asset_type, factor, value

``asset`` is a bond code, a futures product (``TS``/``TF``/``T``/``TL``) or a
synthetic tenor label. Keeping one layout means a single evaluation path can
consume curve, futures, macro and cash-bond factors.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["FACTOR_COLUMNS", "to_long", "from_long", "combine_factors"]

FACTOR_COLUMNS = ["date", "asset", "asset_type", "factor", "value"]


def to_long(wide: pd.DataFrame, factor_name: str, *, asset_type: str = "bond") -> pd.DataFrame:
    """Convert a ``date × asset`` wide frame into the canonical long layout."""

    if wide is None or wide.empty:
        return pd.DataFrame(columns=FACTOR_COLUMNS)
    stacked = wide.stack(future_stack=True).rename("value").reset_index()
    stacked.columns = ["date", "asset", "value"]
    stacked["asset_type"] = asset_type
    stacked["factor"] = factor_name
    return stacked[FACTOR_COLUMNS].dropna(subset=["value"]).reset_index(drop=True)


def from_long(long: pd.DataFrame, factor_name: str) -> pd.DataFrame:
    """Pivot one factor out of a long frame into ``date × asset``."""

    subset = long[long["factor"].eq(factor_name)]
    if subset.empty:
        return pd.DataFrame()
    return subset.pivot_table(index="date", columns="asset", values="value", aggfunc="last").sort_index()


def combine_factors(*frames: pd.DataFrame) -> pd.DataFrame:
    """Concatenate long frames, dropping empties."""

    usable = [frame for frame in frames if frame is not None and not frame.empty]
    if not usable:
        return pd.DataFrame(columns=FACTOR_COLUMNS)
    return pd.concat(usable, ignore_index=True)[FACTOR_COLUMNS]
