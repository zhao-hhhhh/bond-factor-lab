"""Factor computation context.

Factor functions receive a ``FactorContext`` and must not read files or hit the
network. This keeps every factor unit-testable and makes point-in-time slicing
the caller's explicit responsibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from bondfactor.data.curves import pivot_curve

__all__ = ["FactorContext"]


@dataclass
class FactorContext:
    cash_daily: pd.DataFrame | None = None
    cash_static: pd.DataFrame | None = None
    futures_daily: pd.DataFrame | None = None
    curves: pd.DataFrame | None = None
    funding: pd.DataFrame | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def curve_wide(self, curve_name: str = "国债") -> pd.DataFrame:
        if self.curves is None or self.curves.empty:
            raise ValueError("curves are not available in this context")
        return pivot_curve(self.curves, curve_name)

    def cash_pivot(self, field: str = "ytm") -> pd.DataFrame:
        if self.cash_daily is None or self.cash_daily.empty:
            raise ValueError("cash_daily is not available in this context")
        if field not in self.cash_daily.columns:
            raise KeyError(field)
        return self.cash_daily.pivot_table(
            index="date",
            columns="bond_code",
            values=field,
            aggfunc="last",
        ).sort_index()

    def futures_wide(self, product: str, field: str = "close") -> pd.DataFrame:
        if self.futures_daily is None or self.futures_daily.empty:
            raise ValueError("futures_daily is not available in this context")
        subset = self.futures_daily[self.futures_daily["product"].eq(product.upper())]
        return subset.pivot_table(
            index="date",
            columns="contract",
            values=field,
            aggfunc="last",
        ).sort_index()
