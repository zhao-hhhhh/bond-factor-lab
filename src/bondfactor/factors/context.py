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
from bondfactor.data.futures import build_continuous
from bondfactor.utils.types import FUTURES_PRODUCTS

__all__ = ["FactorContext"]


@dataclass
class FactorContext:
    cash_daily: pd.DataFrame | None = None
    cash_static: pd.DataFrame | None = None
    futures_daily: pd.DataFrame | None = None
    curves: pd.DataFrame | None = None
    funding: pd.DataFrame | None = None
    #: Point-in-time wide macro panel (daily index, one column per indicator).
    #: Built with :func:`bondfactor.data.macro.macro_wide`.
    macro: pd.DataFrame | None = None
    params: dict[str, Any] = field(default_factory=dict)
    _continuous: dict[str, pd.DataFrame] = field(default_factory=dict, init=False, repr=False)

    # -- cash / curve helpers -------------------------------------------------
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

    # -- futures helpers ------------------------------------------------------
    @property
    def products(self) -> tuple[str, ...]:
        return tuple(self.params.get("products", FUTURES_PRODUCTS))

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

    def continuous(self, product: str) -> pd.DataFrame:
        """Roll-adjusted continuous series for one product (memoized)."""

        product = product.upper()
        if product not in self._continuous:
            if self.futures_daily is None or self.futures_daily.empty:
                raise ValueError("futures_daily is not available in this context")
            self._continuous[product] = build_continuous(self.futures_daily, product)
        return self._continuous[product]

    def continuous_panel(self, field: str = "adj_price") -> pd.DataFrame:
        """Wide date x product panel of the continuous series."""

        columns: dict[str, pd.Series] = {}
        for product in self.products:
            series = self.continuous(product)
            if series.empty:
                continue
            columns[product] = series.set_index("date")[field].astype(float)
        if not columns:
            return pd.DataFrame()
        return pd.DataFrame(columns).sort_index()

    def main_contract_panel(self) -> pd.DataFrame:
        """Wide date x product panel of the dominant contract code."""

        columns: dict[str, pd.Series] = {}
        for product in self.products:
            series = self.continuous(product)
            if series.empty:
                continue
            columns[product] = series.set_index("date")["contract"]
        return pd.DataFrame(columns).sort_index() if columns else pd.DataFrame()

    # -- macro helpers --------------------------------------------------------
    def macro_series(self, indicator: str) -> pd.Series:
        if self.macro is None or self.macro.empty:
            raise ValueError("macro is not available in this context")
        if indicator not in self.macro.columns:
            raise KeyError(f"macro indicator {indicator!r} not in panel: {list(self.macro.columns)}")
        return self.macro[indicator].astype(float)
